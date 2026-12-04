"""Independent ledger recount and leakage/budget checks for the new experiment."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from iterate_experiments import learn_rank, METHODS, wilson

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'iteration_data'
def read(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))

def main():
    obs=read('observations.csv');models=read('models_and_splits.csv');queries=read('query_ledger.csv')
    ranks=read('learned_rankings.csv');support=read('association_support.csv')
    assert len(obs)==29400 and len(queries)==10800
    assert not any(k in obs[0] for k in ['alert','visible','relevant','origin'])
    for model in models:
        splits=[set(model[k].split(',')) for k in ['train_families','validation_families','test_families']]
        assert not(splits[0]&splits[1] or splits[0]&splits[2] or splits[1]&splits[2])
        assert list(map(len,splits))==[16,4,4]
        rows=[r for r in obs if r['seed']==model['seed'] and r['profile']==model['profile'] and r['split']=='train']
        for r in rows:
            for k in ['behavior','edit','raw_edit']:r[k]=int(r[k])
            for m in METHODS:r[m]=float(r[m])
        computed,_=learn_rank(rows,model['method'])
        for r in ranks:
            if all(r[k]==model[k] for k in ['seed','profile','method']):
                assert computed[int(r['behavior'])].index(int(r['feature']))+1==int(r['rank'])
    group=defaultdict(list)
    frozen={(r['seed'],r['profile'],r['method'],r['behavior'],r['rank']):r['feature'] for r in ranks}
    for row in queries:
        group[tuple(row[k] for k in ['seed','profile','family','behavior','arm'])].append(row)
    assert len(group)==2700
    for rows in group.values():
        assert len(rows)==4 and len({r['canonical_edit'] for r in rows})==4
        assert int(rows[-1]['success_by_query'])==int(any(int(r['equivalent']) and not int(r['alert']) for r in rows))
        assert all(int(r['equivalent'])==int(int(r['canonical_edit'])!=0) for r in rows)
        for r in rows:
            if r['arm'] in METHODS:
                assert r['ranked_feature']==frozen[r['seed'],r['profile'],r['arm'],r['behavior'],r['query']]
    thresholds={(r['seed'],r['profile']):float(r['threshold']) for r in models if r['method']=='Full'}
    for r in support:
        for split in ['train','test']:
            matches=[v for v in obs if v['seed']==r['seed'] and v['profile']==r['profile'] and
                     str(v['behavior'])==r['behavior'] and str(v['edit'])=='-1' and v['split']==split]
            k=sum(float(v['Full'])>=thresholds[r['seed'],r['profile']] for v in matches)
            assert len(matches)==int(r[split+'_n']) and k==int(r[split+'_k'])
            lo,_=wilson(k,len(matches))
            assert r[split+'_lower']=='' if lo is None else abs(lo-float(r[split+'_lower']))<1e-12
    summary=json.loads((OUT/'summary.json').read_text())
    for result in summary['methods']:
        final=[r for r in queries if r['arm']==result['method'] and r['query']=='4']
        assert abs(np.mean([int(r['success_by_query']) for r in final])-result['success'])<1e-12
    report={'status':'passed','observations':len(obs),'query_rows':len(queries),'arm_cases':len(group),
        'support_rows':len(support),
        'checks':['Ranks independently recomputed from training observations without hidden labels.',
                  'Disjoint 16/4/4 family partitions checked for every fitted model.',
                  'All four-query budgets, frozen learned choices, invariants, successes, and support denominators recounted.',
                  'Every reported method success rate recomputed from query records.']}
    (ROOT/'iteration_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
