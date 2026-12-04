"""Matched scorer diagnostics, separate from legacy data.

All response patterns and noise are artificial. A response pattern alone never
establishes a rule identity.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np

import advanced_validation as legacy

ROOT = Path(__file__).resolve().parent
SCALES = (16, 32, 64)
SEEDS = list(legacy.SEEDS)
NEW_METHOD = 'Trigram LM matched multiscale'
LEGACY_METHOD = 'Trigram LM legacy 32'
T975_DF4 = 2.776445105


def window_grid(scales=SCALES):
    return [(start, length) for length in scales for start in range(32, 209-length, 8)]


def matched_trigram_score(tokens, likelihood, scales=SCALES):
    loss = np.r_[0., 0., likelihood[tokens[:-2], tokens[1:-1], tokens[2:]]]
    return max(float(np.mean(loss[start:start+length])) for start, length in window_grid(scales))


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classification_metrics(rows):
    tp = sum(int(r['prediction']) == 1 and int(r['truth']) == 1 for r in rows)
    fp = sum(int(r['prediction']) == 1 and int(r['truth']) == 0 for r in rows)
    fn = sum(int(r['prediction']) == 0 and int(r['truth']) == 1 for r in rows)
    tn = len(rows)-tp-fp-fn
    return dict(n=len(rows), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                f1=2*tp/max(1, 2*tp+fp+fn), fpr=fp/max(1, fp+tn),
                balanced_accuracy=.5*(tp/max(1, tp+fn)+tn/max(1, fp+tn)))


def paired_interval(differences):
    values = np.asarray(differences, dtype=float)
    mean = float(values.mean())
    half = float(T975_DF4*values.std(ddof=1)/math.sqrt(len(values)))
    return dict(seed_count=len(values), mean_difference=mean, t_halfwidth=half,
                lower=mean-half, upper=mean+half)


def scorer_experiment(out):
    observations = read_csv(ROOT/'advanced_data/discrimination_observations.csv')
    retrieval = read_csv(ROOT/'advanced_data/retrieval_observations.csv')
    methods = [LEGACY_METHOD if m == 'Trigram LM' else m for m in legacy.METHODS]+[NEW_METHOD]
    models = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        models[seed] = legacy.fit_likelihood([legacy.background(rng) for _ in range(100)])
    a, _ = legacy.motifs()
    prototype = legacy.gram(np.tile(a, 4), 3)
    max_original_error = 0.
    for row in observations+retrieval:
        tokens = np.fromstring(row['tokens'], sep=' ', dtype=np.int16)
        l2, l3 = models[int(row['seed'])]
        recalculated = legacy.scores(tokens, l2, l3, prototype)
        for name, score in recalculated.items():
            max_original_error = max(max_original_error, abs(float(row[name])-score))
        if max_original_error > 1e-10:
            raise ValueError('Reconstructed training does not reproduce stored scores')
        row[LEGACY_METHOD] = float(row['Trigram LM'])
        row[NEW_METHOD] = matched_trigram_score(tokens, l3)
    thresholds = []
    predictions = []
    for seed in SEEDS:
        validation = [r for r in observations if int(r['seed']) == seed and r['split'] == 'validation']
        test = [r for r in observations if int(r['seed']) == seed and r['split'] == 'test']
        for method in methods:
            threshold = legacy.choose_threshold([float(r[method]) for r in validation],
                                                [int(r['positive']) for r in validation])
            thresholds.append(dict(seed=seed, method=method, threshold=threshold,
                                   validation_n=len(validation), selection='pooled-validation-F1-41-quantiles'))
            for row in test:
                score = float(row[method])
                predictions.append(dict(seed=seed, id=row['id'], regime=row['regime'], method=method,
                                        score=score, threshold=threshold, prediction=int(score >= threshold),
                                        truth=int(row['positive'])))
    groups = defaultdict(list)
    for row in retrieval:
        groups[int(row['seed']), row['regime'], int(row['case'])].append(row)
    queries = []
    for (seed, regime, case), candidates in groups.items():
        target = next(int(r['candidate']) for r in candidates if int(r['truth']))
        for method in methods:
            order = sorted(candidates, key=lambda r: (-float(r[method]), int(r['candidate'])))
            for budget in (1, 2, 4):
                selected = [int(r['candidate']) for r in order[:budget]]
                queries.append(dict(seed=seed, regime=regime, case=case, method=method, budget=budget,
                                    selected=','.join(map(str, selected)), target=target,
                                    success=int(target in selected)))
    regimes = sorted({r['regime'] for r in predictions})
    metrics = []
    for seed in SEEDS+['pooled']:
        for regime in regimes:
            for method in methods:
                select = lambda r: r['method'] == method and r['regime'] == regime and (seed == 'pooled' or r['seed'] == seed)
                rows = [r for r in predictions if select(r)]
                metric = dict(seed=seed, regime=regime, method=method, **classification_metrics(rows))
                for budget in (1, 2, 4):
                    q = [r for r in queries if select(r) and r['budget'] == budget]
                    metric[f'q{budget}_success'] = sum(r['success'] for r in q)
                    metric[f'q{budget}_n'] = len(q)
                    metric[f'q{budget}_rate'] = sum(r['success'] for r in q)/len(q)
                metrics.append(metric)
    indexed = {(r['seed'], r['regime'], r['method']): r for r in metrics}
    effects = []
    for regime in regimes:
        for left, right in [('Full scan', NEW_METHOD), ('Bigram', NEW_METHOD), (NEW_METHOD, LEGACY_METHOD)]:
            for metric in ['f1', 'fpr', 'precision', 'recall', 'q1_rate', 'q2_rate', 'q4_rate']:
                differences = [indexed[s, regime, left][metric]-indexed[s, regime, right][metric] for s in SEEDS]
                effects.append(dict(regime=regime, left=left, right=right, metric=metric,
                                    **paired_interval(differences), differences=json.dumps(differences)))
    write_csv(out/'classification_predictions.csv', predictions)
    write_csv(out/'classification_thresholds.csv', thresholds)
    write_csv(out/'retrieval_budgets.csv', queries)
    write_csv(out/'scorer_metrics.csv', metrics)
    write_csv(out/'paired_scorer_effects.csv', effects)
    write_csv(out/'matched_scores.csv', [dict(seed=r['seed'], split=r.get('split', 'retrieval'),
              id=r.get('id', f"{r['seed']}-{r['regime']}-{r.get('case')}-{r.get('candidate')}"),
              regime=r['regime'], score=r[NEW_METHOD]) for r in observations+retrieval])
    return dict(original_score_max_absolute_error=max_original_error, observations=len(observations),
                retrieval_candidates=len(retrieval), test_predictions=len(predictions), methods=methods,
                grid=window_grid(), baseline_sequences_per_seed=100,
                label_use='validation labels select thresholds; test labels used only in evaluation')




def audit(out):
    predictions = read_csv(out/'classification_predictions.csv')
    queries = read_csv(out/'retrieval_budgets.csv')
    metrics = read_csv(out/'scorer_metrics.csv')
    checked = 0
    for metric in metrics:
        select = lambda r: r['method'] == metric['method'] and r['regime'] == metric['regime'] and (metric['seed'] == 'pooled' or r['seed'] == metric['seed'])
        rows = [r for r in predictions if select(r)]
        counts = {(a, b): sum(int(r['prediction']) == a and int(r['truth']) == b for r in rows)
                  for a, b in itertools.product([0, 1], repeat=2)}
        for name, key in [('tp', (1, 1)), ('fp', (1, 0)), ('fn', (0, 1)), ('tn', (0, 0))]:
            assert int(metric[name]) == counts[key], (metric, name)
        assert abs(float(metric['fpr'])-counts[1, 0]/(counts[1, 0]+counts[0, 0])) < 1e-12
        for budget in (1, 2, 4):
            q = [r for r in queries if select(r) and int(r['budget']) == budget]
            successes = sum(int(r['target']) in [int(v) for v in r['selected'].split(',')] for r in q)
            assert int(metric[f'q{budget}_success']) == successes
        checked += 1
    result = dict(arithmetic_audit_passed=True, scorer_metric_rows_checked=checked)
    (out/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, help='Audit an existing correction run')
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(audit(args.audit), indent=2))
        return
    started = datetime.now(timezone.utc)
    out = ROOT/'corrected_data'/started.strftime('run-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True, exist_ok=False)
    inputs = [ROOT/'advanced_data'/name for name in ['discrimination_observations.csv', 'retrieval_observations.csv']]
    record = dict(started_utc=started.isoformat(), python=sys.version, executable=sys.executable,
                  numpy=np.__version__, platform=platform.platform(), command=sys.argv, seeds=SEEDS,
                  inputs={str(p.relative_to(ROOT)): digest(p) for p in inputs},
                  source_sha256=digest(Path(__file__)), status='running',
                  evidence_scope='synthetic diagnostic; no commercial EDR executed')
    (out/'run.json').write_text(json.dumps(record, indent=2)+'\n')
    timer = time.perf_counter()
    try:
        record['scorer'] = scorer_experiment(out)
        print('Matched scorer complete', flush=True)
        record['audit'] = audit(out)
        record['status'] = 'complete'
    except Exception as error:
        record['status'] = 'failed'
        record['error'] = repr(error)
        raise
    finally:
        record['elapsed_seconds'] = time.perf_counter()-timer
        record['outputs_sha256'] = {p.name: digest(p) for p in sorted(out.iterdir()) if p.name != 'run.json'}
        (out/'run.json').write_text(json.dumps(record, indent=2)+'\n')
        (ROOT/'corrected_data/latest.json').write_text(json.dumps({'run': out.name, 'status': record['status']}, indent=2)+'\n')
        print(str(out), flush=True)


if __name__ == '__main__':
    main()
