"""Reconstruct reported decisions and inference models from the exported ledgers."""
import ast
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from advanced_validation import infer_predicate,predicate,FEATURES,gram,motifs,f1

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'advanced_data'
def read(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))

def key(r,*fields):return tuple(r[f] for f in fields)
def groups(rows,*fields):
    result=defaultdict(list)
    for r in rows:result[key(r,*fields)].append(r)
    return result

def main():
    a,b=motifs();a=np.r_[np.tile(a,4),4];b=np.r_[np.tile(b,4),4]
    assert gram(a,1)==gram(b,1) and gram(a,2)==gram(b,2) and gram(a,3)!=gram(b,3)
    predictions=read('discrimination_predictions.csv')
    assert len(predictions)==17500
    for r in predictions:assert int(r['prediction'])==int(float(r['score'])>=float(r['threshold']))
    retrieval=groups(read('retrieval_observations.csv'),'seed','regime','case')
    budgets=read('retrieval_budgets.csv')
    for r in budgets:
        candidates=retrieval[key(r,'seed','regime','case')]
        order=sorted(candidates,key=lambda c:(-float(c[r['method']]),int(c['candidate'])))
        assert ','.join(c['candidate'] for c in order[:int(r['budget'])])==r['selected']
        assert int(r['success'])==int(r['target'] in r['selected'].split(','))
    calibration=groups(read('logic_calibration.csv'),'seed','case','setting','budget')
    discovery=groups(read('logic_discovery_observations.csv'),'seed','case')
    validation=groups(read('logic_validation_observations.csv'),'seed','case','setting')
    controls=groups(read('signature_controls.csv'),'seed','case','setting')
    test=groups(read('logic_predictions.csv'),'seed','case','setting','budget','adapter')
    for r in read('logic_models.csv'):
        ctrl=controls[key(r,'seed','case','setting')]
        flip=sum(c['observed_signature']!=c['labeled_response'] for c in ctrl)>8
        assert all(int(c['learned_flip'])==int(flip) for c in ctrl)
        budget=int(r['budget'])
        logs=discovery[key(r,'seed','case')] if not budget else calibration[key(r,'seed','case','setting','budget')]
        x=np.array([[int(c) for c in l['features']] for l in logs])
        y=np.array([bool(int(l['response_label'] if not budget else l['observed_signature'])) for l in logs])
        if budget and r['adapter']=='Recalibrated signature' and flip:y=~y
        fitted,_=infer_predicate(x,y)
        assert fitted==(r['op'],ast.literal_eval(r['pair']))
        if budget:
            vl=validation[key(r,'seed','case','setting')]
            vx=np.array([[int(c) for c in l['features']] for l in vl]);vy=np.array([bool(int(l['observed_signature'])) for l in vl])
            if r['adapter']=='Recalibrated signature' and flip:vy=~vy
            error=float(np.mean(predicate(*fitted,vx)!=vy))
            assert abs(error-float(r['validation_error']))<1e-12
            assert int(r['accepted'])==int(error<=.12)
        tr=test[key(r,'seed','case','setting','budget','adapter')]
        assert len(tr)==64
        pred=predicate(*fitted,FEATURES)
        assert all(int(t['prediction'])==int(pred[int(t['test_id'])]) for t in tr)
        metric,*_=f1([int(t['prediction']) for t in tr],[int(t['truth']) for t in tr])
        assert abs(metric-float(r['f1']))<1e-12
    result={'status':'passed','discrimination_predictions':len(predictions),'retrieval_budget_decisions':len(budgets),
        'logic_models':len(read('logic_models.csv')),
        'checks':['Unigram/bigram-matched motifs verified; trigram difference verified.',
                  'Every threshold decision and budgeted retrieval recomputed from exported scores.',
                  'Every learned predicate and response decoder reconstructed without target test labels.',
                  'All acceptance decisions and truth-table F1 values independently recomputed.']}
    (ROOT/'advanced_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
