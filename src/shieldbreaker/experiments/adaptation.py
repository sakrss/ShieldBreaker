"""Synthetic predicate adaptation with observable response-symbol traces."""

from collections import Counter
from itertools import combinations, product
import numpy as np
from shieldbreaker.analysis.evaluation import classification_metrics
from shieldbreaker.traces import write_json, write_jsonl

PAIRS = tuple(combinations(range(6), 2))
HYPOTHESES = tuple((pair, operator) for operator in ("AND", "OR") for pair in PAIRS)
INPUTS = np.array(list(product((0, 1), repeat=6)), dtype=bool)
PAPER_SEEDS = range(20261001, 20261006)
RESPONSE_SIGNATURES = (
    ("API_BEGIN", "API_STATE_A", "API_END"),
    ("API_BEGIN", "API_STATE_B", "API_END"),
)
BASE_DECODER = {
    signature: bool(label) for label, signature in enumerate(RESPONSE_SIGNATURES)
}
DRIFT_REMAP = {"API_STATE_A": "API_STATE_B", "API_STATE_B": "API_STATE_A"}


def evaluate_rule(inputs, pair, operator):
    a, b = inputs[:, pair[0]], inputs[:, pair[1]]
    if operator == "AND":
        return a & b
    if operator == "OR":
        return a | b
    if operator == "XOR":
        return a ^ b
    raise ValueError("Unknown rule operator")


def fit_hypothesis(inputs, labels):
    errors = [
        float(np.mean(evaluate_rule(inputs, *hypothesis) != labels))
        for hypothesis in HYPOTHESES
    ]
    return HYPOTHESES[int(np.argmin(errors))]  # Fixed-order tie resolution.


def response_traces(rng, truth, symbol_map):
    observed_labels = np.logical_xor(truth, rng.random(len(truth)) < 0.03)
    return [
        tuple(symbol_map.get(token, token) for token in RESPONSE_SIGNATURES[int(label)])
        for label in observed_labels
    ]


def calibrate_decoder(traces, labels):
    candidates = (
        BASE_DECODER,
        {trace: not label for trace, label in BASE_DECODER.items()},
    )
    counts = Counter(zip(traces, map(bool, labels)))
    return min(
        candidates,
        key=lambda decoder: sum(
            count for (trace, label), count in counts.items() if decoder[trace] != label
        ),
    )


def decode(traces, decoder):
    return np.array([decoder[trace] for trace in traces], dtype=bool)


def sample_observations(rng, count, pair, operator, symbol_map):
    x = INPUTS[rng.integers(len(INPUTS), size=count)]
    truth = evaluate_rule(x, pair, operator)
    return x, truth, response_traces(rng, truth, symbol_map)


def run(output_dir, seeds=PAPER_SEEDS, budgets=(16, 64, 128)):
    seeds = tuple(seeds)
    budgets = tuple(budgets)
    fitting_pool_size = max((128, *budgets))
    records, observations = [], []
    conditions = (
        "same_logic",
        "new_predicate",
        "unseen_or",
        "unmodeled_xor",
        "response_drift",
    )
    for seed in seeds:
        rng = np.random.default_rng(seed + 9000)
        discovery_pairs = PAIRS[:6]
        target_pairs = PAIRS[6:12]
        for rule, discovery_pair in enumerate(discovery_pairs):
            x, _, discovery_traces = sample_observations(
                rng, 192, discovery_pair, "AND", {}
            )
            labels = decode(discovery_traces, BASE_DECODER)
            frozen = fit_hypothesis(x, labels)
            observations.append(
                {
                    "seed": seed,
                    "rule": rule,
                    "split": "discovery",
                    "inputs": x.astype(int).tolist(),
                    "labels": labels.astype(int).tolist(),
                    "response_tokens": discovery_traces,
                    "pair": list(discovery_pair),
                    "operator": "AND",
                }
            )
            for condition in conditions:
                pair = (
                    discovery_pair
                    if condition in {"same_logic", "response_drift"}
                    else target_pairs[rule]
                )
                operator = (
                    "OR"
                    if condition == "unseen_or"
                    else "XOR"
                    if condition == "unmodeled_xor"
                    else "AND"
                )
                symbol_map = DRIFT_REMAP if condition == "response_drift" else {}
                truth = evaluate_rule(INPUTS, pair, operator).tolist()
                records.append(
                    {
                        "seed": seed,
                        "rule": rule,
                        "condition": condition,
                        "method": "frozen",
                        "fitting_observations": 0,
                        "total_target_cost": 0,
                        "accepted": True,
                        "f1": classification_metrics(
                            truth, evaluate_rule(INPUTS, *frozen).tolist()
                        )["f1"],
                    }
                )
                # Match the Table VI draws. Each budget uses a prefix of one
                # fitting pool and shares the validation set and controls.
                fit_pool, _, fit_token_pool = sample_observations(
                    rng, fitting_pool_size, pair, operator, symbol_map
                )
                validation_x, _, validation_traces = sample_observations(
                    rng, 64, pair, operator, symbol_map
                )
                control_x, control_truth, control_traces = sample_observations(
                    rng, 16, pair, operator, symbol_map
                )
                calibrated = calibrate_decoder(control_traces, control_truth)
                for budget in budgets:
                    fit_x = fit_pool[:budget]
                    fit_traces = fit_token_pool[:budget]
                    observations.append(
                        {
                            "seed": seed,
                            "rule": rule,
                            "condition": condition,
                            "fitting_count": budget,
                            "fitting_inputs": fit_x.astype(int).tolist(),
                            "fitting_response_tokens": fit_traces,
                            "validation_inputs": validation_x.astype(int).tolist(),
                            "validation_response_tokens": validation_traces,
                            "control_inputs": control_x.astype(int).tolist(),
                            "control_truth": control_truth.astype(int).tolist(),
                            "control_response_tokens": control_traces,
                            "target_pair": list(pair),
                            "target_operator": operator,
                            "response_symbol_map": symbol_map,
                        }
                    )
                    for method, decoder, control_count in [
                        ("adapted", calibrated, 16),
                        ("fixed_signature", BASE_DECODER, 0),
                    ]:
                        fitted = fit_hypothesis(fit_x, decode(fit_traces, decoder))
                        error = float(
                            np.mean(
                                evaluate_rule(validation_x, *fitted)
                                != decode(validation_traces, decoder)
                            )
                        )
                        accepted = error <= 0.12
                        records.append(
                            {
                                "seed": seed,
                                "rule": rule,
                                "condition": condition,
                                "method": method,
                                "fitting_observations": budget,
                                "validation_observations": 64,
                                "signature_controls": control_count,
                                "total_target_cost": budget + 64 + control_count,
                                "signature_decoder": [
                                    {"tokens": signature, "label": int(label)}
                                    for signature, label in decoder.items()
                                ],
                                "validation_error": error,
                                "accepted": accepted,
                                "fitted_pair": list(fitted[0]),
                                "fitted_operator": fitted[1],
                                "f1": classification_metrics(
                                    truth, evaluate_rule(INPUTS, *fitted).tolist()
                                )["f1"],
                                "predictions_deployable": accepted,
                            }
                        )
    cells = []
    for condition in conditions:
        for method, budget in [
            ("frozen", 0),
            *[(m, b) for b in budgets for m in ("adapted", "fixed_signature")],
        ]:
            rows = [
                r
                for r in records
                if r["condition"] == condition
                and r["method"] == method
                and r["fitting_observations"] == budget
            ]
            cells.append(
                {
                    "condition": condition,
                    "method": method,
                    "fitting_observations": budget,
                    "models": len(rows),
                    "accepted": sum(r["accepted"] for r in rows),
                    "offline_f1_including_abstentions": float(
                        np.mean([r["f1"] for r in rows])
                    ),
                }
            )
    result = {
        "experiment": "synthetic_predicate_adaptation",
        "seeds": list(seeds),
        "seed_note": "Table VI uses the listed seed plus 9000 for each RNG stream",
        "observation_format": "synthetic_api_signature_tokens",
        "response_noise_probability": 0.03,
        "hypotheses": len(HYPOTHESES),
        "inputs": len(INPUTS),
        "cells": cells,
        "scope": "Offline truth-table simulation; rejected-model predictions are never marked deployable",
    }
    write_jsonl(output_dir / "models.jsonl", records)
    write_jsonl(output_dir / "observations.jsonl", observations)
    write_json(output_dir / "summary.json", result)
    return result
