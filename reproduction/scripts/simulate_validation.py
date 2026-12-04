"""Controlled post-localization validation. No commercial EDR or malware is run."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import random
import statistics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'simulation'
SEED=20260910

def wilson(k,n):
    z=1.959963984540054
    p=k/n
    den=1+z*z/n
    m=(p+z*z/(2*n))/den
    d=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return m-d,m+d

def csvout(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

def grams(x): return Counter(tuple(x[i:i+3]) for i in range(len(x)-2))
def similarity(a,b):
    return sum((a&b).values())/sum((a|b).values())

def fragment(rng,b,noise):
    motif=[1,3,5,7,12+b*4,13+b*4,14+b*4,15+b*4]
    return [rng.randrange(48) if rng.random()<noise else motif[i%8] for i in range(rng.randint(48,72))]

def prf(tp,fp,fn):
    return (tp/(tp+fp) if tp+fp else 0, tp/(tp+fn) if tp+fn else 0,
            2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)

def run_associations():
    rng=random.Random(SEED)
    profiles=[('S1',.97,.01),('S2',.93,.04),('S3',.89,.08)]
    traces=[]; clusters=[]; models={}; selected={}; metrics=[]
    for name,p,noise in profiles:
        for b in range(8):
            for split,n in [('train',80),('validation',40),('test',60)]:
                for i in range(n):
                    tid=f'{name}-B{b}-{split}-{i:03}'
                    start=rng.uniform(15,35); end=start+2
                    cs=[]
                    if rng.random()<p-.006*b:
                        t=end+rng.uniform(-.5,4.5)
                        cs.append({'start':t,'end':t+rng.uniform(.2,1.2),'kind':b,'target':1,'tokens':fragment(rng,b,noise)})
                    for j in range(rng.randint(1,4)):
                        kind=rng.randrange(8); t=rng.uniform(0,98)
                        cs.append({'start':t,'end':t+rng.uniform(.2,1.2),'kind':kind,'target':0,'tokens':fragment(rng,kind,min(.2,noise+.03))})
                    for j,c in enumerate(cs):
                        c['id']=tid+f'-C{j}'; c['signature']=grams(c['tokens'])
                        clusters.append({'trace':tid,'cluster':c['id'],'start':c['start'],'end':c['end'],
                            'latent_type':c['kind'],'is_target_response':c['target'],'tokens':' '.join(map(str,c['tokens']))})
                    traces.append({'id':tid,'profile':name,'behavior':b,'split':split,'start':start,'end':end,'clusters':cs})
            training=[c for t in traces if t['profile']==name and t['behavior']==b and t['split']=='train'
                      for c in t['clusters'] if c['start']<=t['end']+5 and c['end']>=t['start']]
            # The medoid uses observed signatures only, not the planted type label.
            medoid=max(training,key=lambda a:sum(similarity(a['signature'],c['signature']) for c in training))
            models[name,b]=medoid['signature']
        val=[(similarity(models[name,t['behavior']],c['signature']),c['kind']==t['behavior'])
             for t in traces if t['profile']==name and t['split']=='validation' for c in t['clusters']]
        candidates=[]
        for threshold in [.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8]:
            tp=sum(s>=threshold and truth for s,truth in val)
            fp=sum(s>=threshold and not truth for s,truth in val)
            fn=sum(s<threshold and truth for s,truth in val)
            candidates.append((prf(tp,fp,fn)[2],threshold))
        selected[name]=max(candidates)[1]
    rows=[]; inference=[]
    for t in traces:
        threshold=selected[t['profile']]; proto=models[t['profile'],t['behavior']]
        strict=lambda c: similarity(proto,c['signature'])>=threshold
        overlap=lambda c: c['start']<=t['end']+5 and c['end']>=t['start']
        shifted=lambda c:c['start']<=t['end']+55 and c['end']>=t['start']+50
        inference.append({'trace':t['id'],'profile':t['profile'],'behavior':f'B{t["behavior"]}',
            'split':t['split'],'behavior_start':t['start'],'behavior_end':t['end'],
            'behavior_present':1,'temporal_hit':int(any(overlap(c) for c in t['clusters'])),
            'strict_hit':int(any(overlap(c) and strict(c) for c in t['clusters'])),
            'shifted_strict_hit':int(any(shifted(c) and strict(c) for c in t['clusters']))})
    for name,p,noise in profiles:
        tp=fp=fn=0
        for t in traces:
            if t['profile']!=name or t['split']!='test':continue
            for c in t['clusters']:
                pred=similarity(models[name,t['behavior']],c['signature'])>=selected[name]
                truth=c['kind']==t['behavior']
                tp+=pred and truth;fp+=pred and not truth;fn+=not pred and truth
        test=[t for t in inference if t['profile']==name and t['split']=='test']
        precision,recall,f1=prf(tp,fp,fn)
        metrics.append({'profile':name,'threshold':selected[name],'TP':tp,'FP':fp,'FN':fn,
                        'precision':precision,'recall':recall,'f1':f1,'n_test':len(test),
                        'temporal':sum(t['temporal_hit'] for t in test),'strict':sum(t['strict_hit'] for t in test),
                        'shifted':sum(t['shifted_strict_hit'] for t in test)})
        for b in range(8):
            group=[t for t in inference if t['profile']==name and t['behavior']==f'B{b}']
            train=[t for t in group if t['split']=='train']; test=[t for t in group if t['split']=='test']
            k=sum(t['strict_hit'] for t in train);kt=sum(t['strict_hit'] for t in test)
            lo,hi=wilson(kt,len(test)); tl=wilson(k,len(train))[0]
            rows.append({'profile':name,'behavior':f'B{b}','train_n':len(train),'train_k':k,
                         'train_lower':tl,'retained':int(k>=5 and tl>=.7),'test_n':len(test),'test_k':kt,
                         'test_lower':lo,'test_upper':hi})
    csvout('execution_hits.csv',inference);csvout('clusters.csv',clusters)
    csvout('associations.csv',rows);csvout('matching_metrics.csv',metrics)
    return rows,metrics

def main():
    OUT.mkdir(exist_ok=True)
    associations,matching=run_associations()
    result={'seed':SEED,'associations':associations,'matching':matching}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))
    tex=[r'\begin{table*}[pos=t]',r'\caption{Simulation: complete per-association support audit. All behaviors are present in 80 discovery and 60 test executions; validation contains another 40 per behavior. Retention uses the unrounded discovery Wilson lower endpoint. Intervals are two-sided 95\% Wilson intervals for strict test matches. These are generated S1--S3 records, not reconstructed commercial-product denominators.}',r'\label{tab:sim-associations}\centering\scriptsize\setlength{\tabcolsep}{8pt}',r'\begin{tabular}{@{}llrrrrl@{}}\toprule Profile & Behavior & Train $k/n$ & Train lower & Retained & Test $k/n$ & Test interval\\\midrule']
    for r in associations:
        tex.append(f'{r["profile"]} & {r["behavior"]} & {r["train_k"]}/{r["train_n"]} & {r["train_lower"]:.3f} & {"yes" if r["retained"] else "no"} & {r["test_k"]}/{r["test_n"]} & [{r["test_lower"]:.3f}, {r["test_upper"]:.3f}] \\\\')
    tex += [r'\bottomrule\end{tabular}\end{table*}',r'\begin{table*}[pos=t]',r'\caption{Simulation: frozen signature matching and temporal controls on 480 test executions per profile, including all eight candidates. Match precision/recall/F1 use generated response-type labels for every test cluster. Hit counts use an identical five-second response horizon; the null shifts the behavior interval by 50 seconds.}',r'\label{tab:sim-matching}\centering\small',r'\begin{tabular}{@{}lrrrrrrr@{}}\toprule Profile & Threshold & Precision & Recall & F1 & Temporal hits & Strict hits & Shifted hits\\\midrule']
    for r in matching:
        tex.append(f'{r["profile"]} & {r["threshold"]:.2f} & {r["precision"]:.3f} & {r["recall"]:.3f} & {r["f1"]:.3f} & {r["temporal"]}/480 & {r["strict"]}/480 & {r["shifted"]}/480 \\\\')
    tex += [r'\bottomrule\end{tabular}\end{table*}']
    (ROOT/'simulation_tables.tex').write_text('\n'.join(tex)+'\n')
    print(json.dumps({'matching':matching,'retained':sum(r['retained'] for r in associations)},indent=2))

if __name__=='__main__':main()
