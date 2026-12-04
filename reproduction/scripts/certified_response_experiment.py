"""Disjoint selection/confirmation/test on a declared iid synthetic mixture."""
import csv
import json
from pathlib import Path

import numpy as np

import advanced_validation as generator
from corrected_controls import matched_trigram_score
from evidence_statistics import binomial_upper, classification_metrics, negative_threshold

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'certification_data'
REGIMES = ['easy', 'matched_bigrams', 'distractor', 'noisy_order', 'signature_collision']
SEEDS = list(range(20261101, 20261106))


def write(name, rows):
    with (OUT/name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    raw, fits, predictions = [], [], []
    for seed in SEEDS:
        streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
        l2, l3 = generator.fit_likelihood([generator.background(streams[0]) for _ in range(100)])
        motif, _ = generator.motifs()
        prototype = generator.gram(np.tile(motif, 4), 3)
        groups = {}
        for index, (split, count) in enumerate([('select', 256), ('confirm', 256), ('test', 500)], 1):
            rng = streams[index]
            rows = []
            for i in range(count):
                positive = bool(rng.integers(2)) if split == 'test' else False
                regime = str(rng.choice(REGIMES))
                x, start, end = generator.make_trace(rng, positive, regime)
                scores = generator.scores(x, l2, l3, prototype)
                scores['Trigram LM'] = matched_trigram_score(x, l3)
                row = {'id': f'{seed}-{split}-{i}', 'seed': seed, 'split': split,
                       'regime': regime, 'truth': int(positive), 'start': start, 'end': end,
                       **scores, 'tokens': ' '.join(map(str, x))}
                rows.append(row)
                raw.append(row)
            groups[split] = rows
        for method in generator.METHODS:
            threshold = negative_threshold([r[method] for r in groups['select']], .025)
            errors = sum(r[method] >= threshold for r in groups['confirm'])
            bound = binomial_upper(errors, len(groups['confirm']), .05/len(generator.METHODS))
            accept = bound <= .05
            fits.append({'seed': seed, 'method': method, 'threshold': threshold,
                         'selection_negative_n': 256, 'confirmation_negative_n': 256,
                         'confirmation_fp': errors, 'fpr_upper': bound, 'certified': int(accept)})
            for r in groups['test']:
                predictions.append({'id': r['id'], 'seed': seed, 'regime': r['regime'],
                    'method': method, 'truth': r['truth'], 'raw_prediction': int(r[method] >= threshold),
                    'certified': int(accept), 'prediction': int(accept and r[method] >= threshold)})
        print(f'certification seed {seed} complete', flush=True)
    metrics = []
    for method in generator.METHODS:
        for regime in REGIMES+['pooled']:
            rr = [r for r in predictions if r['method'] == method and (regime == 'pooled' or r['regime'] == regime)]
            mm = classification_metrics([r['prediction'] for r in rr], [r['truth'] for r in rr])
            uncensored = classification_metrics([r['raw_prediction'] for r in rr], [r['truth'] for r in rr])
            metrics.append({'method': method, 'regime': regime, 'n': len(rr),
                'certified_seeds': sum(r['certified'] for r in fits if r['method'] == method),
                **mm, **{'raw_'+k: v for k, v in uncensored.items()}})
    write('observations.csv', raw)
    write('fits.csv', fits)
    write('predictions.csv', predictions)
    write('metrics.csv', metrics)
    summary = {'seeds': SEEDS, 'negative_selection_n': 256, 'negative_confirmation_n': 256,
        'test_n_per_seed': 500, 'nominal_fpr': .05, 'selection_tail': .025,
        'familywise_delta_per_seed': .05, 'methods': generator.METHODS,
        'trigram_windows': 'Matched 16/32/64-token full-scan grid, not the legacy 32-token arm.',
        'sampling': 'Each record independently chooses one of five regimes uniformly; test label is iid Bernoulli(0.5).',
        'limits': 'Finite-sample binomial upper bounds apply to this fixed synthetic mixture and frozen scorer only. No real deployment, unknown shift, or source-identity guarantee.',
        'metrics': [r for r in metrics if r['regime'] == 'pooled']}
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
