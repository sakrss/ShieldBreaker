"""Response-discrimination and logic-shift simulations on abstract events.

No commercial EDR is executed. The generator's hidden mechanisms are passed only
to evaluation, never to learned ranking or predicate selection.
"""
from collections import Counter, defaultdict
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'advanced_data'
SEEDS = list(range(20261001, 20261006))
METHODS = ['Full scan', 'Signature only', 'Frequency', 'Bigram', 'Trigram LM',
           'NLL winner', 'Single scale']
V = 16
SCALES = (16,32,64)


def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def gram(x,n):
    return Counter(tuple(map(int,x[i:i+n])) for i in range(len(x)-n+1))


def jac(a,b):
    return sum((a & b).values())/max(1,sum((a | b).values()))


def f1(pred,truth):
    pred=np.asarray(pred,dtype=bool);truth=np.asarray(truth,dtype=bool)
    tp=int(np.sum(pred & truth));fp=int(np.sum(pred & ~truth));fn=int(np.sum(~pred & truth))
    return 2*tp/max(1,2*tp+fp+fn),tp,fp,fn


def choose_threshold(values,truth):
    return max((f1(np.asarray(values)>=t,truth)[0],float(t))
               for t in np.unique(np.quantile(values,np.linspace(0,1,41))))[1]


def motifs():
    # Each path traverses the same directed edges but in a different order.
    a=np.array([4,5,4,6,4,7,4,8],dtype=np.int16)
    b=np.array([4,6,4,5,4,7,4,8],dtype=np.int16)
    aa=np.r_[np.tile(a,4),4];bb=np.r_[np.tile(b,4),4]
    assert gram(aa,1)==gram(bb,1) and gram(aa,2)==gram(bb,2)
    assert gram(aa,3)!=gram(bb,3)
    return a,b


def background(rng,n=256):
    # The expected inspection motif is legitimate background in some executions.
    a,b=motifs()
    x=rng.integers(0,4,size=n,dtype=np.int16)
    if rng.random()<.4:x[128:160]=np.tile(a,4)
    return x


def fit_likelihood(bases):
    c2=np.ones((V,V));c3=np.ones((V,V,V))
    for x in bases:
        np.add.at(c2,(x[:-1],x[1:]),1)
        np.add.at(c3,(x[:-2],x[1:-1],x[2:]),1)
    return -np.log(c2/c2.sum(axis=1,keepdims=True)),-np.log(c3/c3.sum(axis=2,keepdims=True))


def make_trace(rng,positive,regime):
    a,b=motifs();x=background(rng);start=int(rng.choice([48,72,96]));length=int(rng.choice(SCALES))
    pattern=a if positive else b
    if regime=='easy' and not positive:pattern=np.array([0,1,2,3,0,1,2,3])
    if regime=='signature_collision':pattern=a
    signal=np.tile(pattern,length//8)
    if regime=='noisy_order':
        idx=rng.random(length)<.12;signal[idx]=rng.integers(V,size=int(idx.sum()))
    x[start:start+length]=signal
    if regime in ['distractor','noisy_order']:
        # Unrelated rare work is more anomalous than the expected target motif.
        x[160:208]=rng.integers(9,16,size=48)
    return x,start,start+length


def scores(x,l2,l3,prototype):
    loss2=np.r_[0,l2[x[:-1],x[1:]]];loss3=np.r_[0,0,l3[x[:-2],x[1:-1],x[2:]]]
    windows=[]
    for w in SCALES:
        for start in range(32,209-w,8):
            end=start+w;sim=jac(gram(x[start:end],3),prototype)
            windows.append((float(loss2[start:end].mean()),sim,w))
    largest=max(windows,key=lambda z:z[0])
    return {'Full scan':max(n*s for n,s,w in windows),
            'Signature only':max(s for n,s,w in windows),
            'Frequency':float(np.mean(x[32:208]>=4)),
            'Bigram':max(n for n,s,w in windows),
            'Trigram LM':max(float(loss3[i:i+32].mean()) for i in range(32,177,8)),
            'NLL winner':largest[0]*largest[1],
            'Single scale':max(n*s for n,s,w in windows if w==64)}


def discrimination():
    rows=[];cal=[];queries=[];raw=[];retrieval=[]
    regimes=['easy','matched_bigrams','distractor','noisy_order','signature_collision']
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        l2,l3=fit_likelihood([background(rng) for _ in range(100)])
        a,_=motifs();prototype=gram(np.tile(a,4),3)
        # Known-response calibration is explicit and shared with the signature baseline.
        validation=[];test=[]
        for split,count in [('validation',60),('test',100)]:
            for regime in regimes:
                for i in range(count):
                    positive=bool(i%2);x,s,e=make_trace(rng,positive,regime)
                    rec={'id':f'{seed}-{split}-{regime}-{i}','seed':seed,'split':split,'regime':regime,
                         'positive':int(positive),'start':s,'end':e,**scores(x,l2,l3,prototype)}
                    raw.append(dict(rec,tokens=' '.join(map(str,x.tolist()))))
                    (validation if split=='validation' else test).append(rec)
        # No threshold is chosen using a test regime outcome.
        threshold={m:choose_threshold([r[m] for r in validation],[r['positive'] for r in validation]) for m in METHODS}
        for m in METHODS:
            cal.append({'seed':seed,'method':m,'threshold':threshold[m]})
            for r in test:
                rows.append({'seed':seed,'id':r['id'],'regime':r['regime'],'method':m,
                             'score':r[m],'threshold':threshold[m],'prediction':int(r[m]>=threshold[m]),'truth':r['positive']})
        # One-query retrieval measures discrimination before a four-query ceiling.
        for regime in regimes:
            for case in range(30):
                positive=int(rng.integers(4));candidates=[]
                for j in range(4):
                    x,s,e=make_trace(rng,j==positive,regime)
                    candidate=scores(x,l2,l3,prototype);candidates.append(candidate)
                    retrieval.append({'seed':seed,'regime':regime,'case':case,'candidate':j,
                        'truth':int(j==positive),'tokens':' '.join(map(str,x.tolist())),**candidate})
                for m in METHODS:
                    order=sorted(range(4),key=lambda j:(-candidates[j][m],j))
                    for budget in [1,2,4]:queries.append({'seed':seed,'regime':regime,'case':case,'method':m,
                        'budget':budget,'selected':','.join(map(str,order[:budget])),'target':positive,
                        'success':int(positive in order[:budget])})
        print('discrimination',seed,flush=True)
    write('discrimination_observations.csv',raw);write('discrimination_predictions.csv',rows)
    write('discrimination_thresholds.csv',cal);write('retrieval_budgets.csv',queries)
    write('retrieval_observations.csv',retrieval)
    result=[]
    for regime in regimes:
        for m in METHODS:
            group=[r for r in rows if r['regime']==regime and r['method']==m]
            metric,tp,fp,fn=f1([r['prediction'] for r in group],[r['truth'] for r in group])
            q=[r for r in queries if r['regime']==regime and r['method']==m and r['budget']==1]
            result.append({'regime':regime,'method':m,'f1':metric,'tp':tp,'fp':fp,'fn':fn,
                           'top1':float(np.mean([r['success'] for r in q]))})
    effects=[]
    for regime in regimes:
        for other in ['Signature only','Frequency','NLL winner']:
            differences=[]
            for seed in SEEDS:
                get=lambda method:np.mean([r['success'] for r in queries if r['seed']==seed and r['regime']==regime and r['method']==method and r['budget']==1])
                differences.append(float(get('Full scan')-get(other)))
            effects.append({'regime':regime,'comparison':other,'mean_difference':float(np.mean(differences)),
                't_halfwidth':float(2.776445105*np.std(differences,ddof=1)/math.sqrt(5))})
    write('paired_retrieval_effects.csv',effects)
    return result


FEATURES=np.array(list(itertools.product([0,1],repeat=6)),dtype=np.int8)
PAIRS=list(itertools.combinations(range(6),2))
HYPOTHESES=[(op,pair) for op in ['AND','OR'] for pair in PAIRS]


def predicate(op,pair,x):
    a,b=pair
    if op=='AND':return (x[:,a]&x[:,b]).astype(bool)
    if op=='OR':return (x[:,a]|x[:,b]).astype(bool)
    return (x[:,a]^x[:,b]).astype(bool)


def infer_predicate(x,y):
    losses=[int(np.sum(predicate(op,pair,x)!=y)) for op,pair in HYPOTHESES]
    best=min(losses);index=losses.index(best)
    return HYPOTHESES[index],best/max(1,len(y))


def logic_transfer():
    ledger=[];results=[];predictions=[];oldrules=[];training=[];decoders=[];checks=[]
    settings=['Same logic','New predicate','Unseen OR logic','Unmodeled XOR','Response drift']
    for seed in SEEDS:
        rng=np.random.default_rng(seed+9000)
        # Discovery uses AND over pairs 0--5; target predicates use disjoint pairs 6--14.
        for case in range(6):
            old=('AND',PAIRS[case]);newpair=PAIRS[6+case]
            oldrules.append({'seed':seed,'case':case,'op':old[0],'pair':str(old[1])})
            trainidx=rng.integers(64,size=192);oldx=FEATURES[trainidx]
            oldtruth=predicate(*old,oldx)
            # Binary response signatures emitted by the hidden simulator, with observation noise.
            oldobs=oldtruth ^ (rng.random(192)<.03)
            for i in range(192):training.append({'seed':seed,'case':case,'record':i,
                'features':''.join(map(str,oldx[i].tolist())),'response_label':int(oldobs[i])})
            frozen,_=infer_predicate(oldx,oldobs)
            for setting in settings:
                target=old if setting in ['Same logic','Response drift'] else ('OR' if setting=='Unseen OR logic' else 'XOR' if setting=='Unmodeled XOR' else 'AND',newpair)
                truth=predicate(*target,FEATURES)
                idx=rng.integers(64,size=128);cx=FEATURES[idx]
                cy=predicate(*target,cx) ^ (rng.random(128)<.03)
                checkidx=rng.integers(64,size=64);checkx=FEATURES[checkidx]
                checky=predicate(*target,checkx) ^ (rng.random(64)<.03)
                dcidx=rng.integers(64,size=16);dcx=FEATURES[dcidx]
                dcy=predicate(*target,dcx)
                dcsignal=dcy ^ (rng.random(16)<.03)
                if setting=='Response drift':dcsignal=~dcsignal
                flip=int(np.sum(dcsignal!=dcy)>8)
                for i in range(16):decoders.append({'seed':seed,'case':case,'setting':setting,'record':i,
                    'features':''.join(map(str,dcx[i].tolist())),'observed_signature':int(dcsignal[i]),
                    'labeled_response':int(dcy[i]),'learned_flip':flip})
                for i in range(64):checks.append({'seed':seed,'case':case,'setting':setting,'record':i,
                    'features':''.join(map(str,checkx[i].tolist())),
                    'observed_signature':int(not checky[i]) if setting=='Response drift' else int(checky[i])})
                for budget in [0,16,64,128]:
                    for adapter in (['Frozen'] if budget==0 else ['Fixed signature','Recalibrated signature']):
                        labels=cy[:budget].copy()
                        if setting=='Response drift':labels=~labels
                        if adapter=='Recalibrated signature' and flip:labels=~labels
                        fitted,error=(frozen,0) if budget==0 else infer_predicate(cx[:budget],labels)
                        # Independent calibration holdout controls abstention; never consult test truth.
                        validation_labels=checky.copy()
                        if setting=='Response drift':validation_labels=~validation_labels
                        if adapter=='Recalibrated signature' and flip:validation_labels=~validation_labels
                        checkerr=float(np.mean(predicate(*fitted,checkx)!=validation_labels))
                        accepted=(budget==0) or checkerr<=.12
                        pred=predicate(*fitted,FEATURES)
                        f,tp,fp,fn=f1(pred,truth)
                        results.append({'seed':seed,'case':case,'setting':setting,'budget':budget,'adapter':adapter,
                            'accepted':int(accepted),'validation_error':checkerr,'op':fitted[0],
                            'pair':str(fitted[1]),'exact':int(np.array_equal(pred,truth)),'f1':f,
                            'test_n':64,'calibration_n':budget,'validation_n':0 if budget==0 else 64,
                            'signature_controls_n':16 if adapter=='Recalibrated signature' else 0})
                        for i in range(64):predictions.append({'seed':seed,'case':case,'setting':setting,'budget':budget,
                            'adapter':adapter,'test_id':i,'truth':int(truth[i]),'prediction':int(pred[i]),'accepted':int(accepted)})
                    if budget:
                        for i in range(budget):ledger.append({'seed':seed,'case':case,'setting':setting,'budget':budget,
                            'record':i,'features':''.join(map(str,cx[i].tolist())),
                            'observed_signature':int(not cy[i]) if setting=='Response drift' else int(cy[i])})
    write('logic_discovery_rules.csv',oldrules);write('logic_calibration.csv',ledger)
    write('logic_models.csv',results);write('logic_predictions.csv',predictions)
    write('logic_discovery_observations.csv',training);write('signature_controls.csv',decoders)
    write('logic_validation_observations.csv',checks)
    summary=[]
    for setting in settings:
        for budget,adapter in [(0,'Frozen'),(16,'Recalibrated signature'),(64,'Recalibrated signature'),(128,'Recalibrated signature'),(128,'Fixed signature')]:
            group=[r for r in results if r['setting']==setting and r['budget']==budget and r['adapter']==adapter]
            acc=[r for r in group if r['accepted']]
            summary.append({'setting':setting,'budget':budget,'adapter':adapter,'accepted':len(acc),'total':len(group),
                'exact_all':sum(r['exact'] for r in group),'f1_all':float(np.mean([r['f1'] for r in group])),
                'f1_accepted':float(np.mean([r['f1'] for r in acc])) if acc else None})
    return summary


def generate_tables(summary):
    def table(label,caption,columns,head,rows):
        return '\n'.join([r'\begin{table*}[pos=t]',r'\caption{'+caption+'}',r'\label{'+label+r'}\centering\small',
            r'\begin{tabular}{@{}'+columns+r'@{}}\toprule',head+chr(92)*2+r'\midrule',
            *[r+chr(92)*2 for r in rows],r'\bottomrule\end{tabular}\end{table*}'])
    short={'easy':'Easy','matched_bigrams':'Matched bigrams','distractor':'Rare distractor','noisy_order':'Noisy order','signature_collision':'Signature collision'}
    methods=['Full scan','Signature only','Frequency','Bigram','Trigram LM','NLL winner','Single scale']
    rows=[]
    for regime,name in short.items():
        cells=[]
        for m in methods:
            r=next(r for r in summary['discrimination'] if r['regime']==regime and r['method']==m)
            cells.append(f'{r["f1"]:.2f}/{r["top1"]:.2f}')
        rows.append(name+' & '+' & '.join(cells))
    tex=table('tab:discriminating',r'Simulation: target-response F1 / top-1 response retrieval across controlled regimes. Each regime has 500 test traces and 150 four-candidate retrieval sets. Thresholds use separate validation traces. Target-response identity, rather than any-response presence, is evaluated here.',
        'lrrrrrrr','Regime & Full & Signature & Freq. & Bigram & Trigram & Winner & Single',rows)
    rows=[]
    for setting in ['Same logic','New predicate','Unseen OR logic','Unmodeled XOR','Response drift']:
        cells=[]
        for budget in [0,16,64,128]:
            r=next(r for r in summary['transfer'] if r['setting']==setting and r['budget']==budget and r['adapter']==('Frozen' if budget==0 else 'Recalibrated signature'))
            cells.append(f'{r["f1_all"]:.2f} ({r["accepted"]}/30)')
        rows.append(setting+' & '+' & '.join(cells))
    tex+='\n'+table('tab:logic-transfer',r'Simulation: mean F1 over all target rules (accepted models / 30) under detector-logic shifts. Adaptation budgets count target response observations, plus 64 validation observations and 16 labeled response-signature controls. Frozen models use no target labels. F1 includes abstained models to expose errors; abstained predictions are not deployed.',
        'lrrrr','Target condition & Frozen & 16 events & 64 events & 128 events',rows)
    (ROOT/'advanced_tables.tex').write_text(tex+'\n')


def main():
    OUT.mkdir(exist_ok=True)
    summary={'seeds':SEEDS,'discrimination':discrimination(),'transfer':logic_transfer()}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));generate_tables(summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
