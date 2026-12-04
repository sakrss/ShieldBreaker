"""Learn guidance from generated API observations, never from hidden predicates.

This experiment operates on abstract features and events. It does not generate
malware, issue attack commands, or evaluate a commercial product.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'iteration_data'
SEEDS = [20260910 + i for i in range(5)]
METHODS = ['Full', 'API frequency', 'Bigram', 'Temporal only',
           'No semantics', 'No signature', 'Single scale']
PROFILES = {'S1': (.02, .03), 'S2': (.06, .10), 'S3': (.12, .20)}
V, N, DT = 48, 256, .025
SCALES, STRIDE = (16, 32, 64), 8


def save_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def wilson(k, n):
    if not n: return None, None
    z = 1.959963984540054; p = k/n; d = 1+z*z/n
    c = (p+z*z/(2*n))/d
    r = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-r, c+r


def background(rng):
    x = np.empty(N, dtype=np.int16); x[0] = rng.integers(8)
    for i in range(1,N):
        x[i] = (x[i-1]+rng.choice([0,1,2],p=[.15,.8,.05])) % 8
    return x


def emit(rng, behavior, edit, relevant, noise, missing, regime='ordinary'):
    """Hidden environment. Only observations are passed to the learner."""
    equivalent = edit != 0
    alert = bool(equivalent and edit not in relevant)
    visible = alert and rng.random() >= missing
    origin = 'detector' if visible else 'none'
    response_type = behavior
    if regime == 'same_behavior_other_response' and visible:
        response_type = (behavior+1) % 6
    if regime == 'lookalike_other_mechanism':
        alert, visible, origin = False, True, 'bookkeeping'
    if regime == 'response_without_alert':
        alert, visible, origin = False, True, 'inspection'
    if regime == 'alert_without_response':
        alert, visible, origin = True, False, 'none'
    if regime == 'benign_no_alert':
        alert, visible, origin = False, False, 'none'
    x = background(rng)
    interval = None
    if visible:
        start = int(rng.integers(85,145)); length = int(rng.choice([16,32,64]))
        motif = np.array([8,9,10,11,16+response_type*4,17+response_type*4,
                          18+response_type*4,19+response_type*4], dtype=np.int16)
        signal = np.resize(motif,length).copy()
        corrupt = rng.random(length) < noise
        signal[corrupt] = rng.integers(V,size=corrupt.sum())
        x[start:start+length] = signal
        interval = (start,start+length)
    # Nuisance can share rare tokens, but not the ordered target motif.
    if rng.random() < .35:
        length = 24;start=int(rng.integers(185,225))
        x[start:start+length]=rng.integers(8,40,size=length)
    return x, {'alert':int(alert),'equivalent':int(equivalent),'visible':int(visible),
               'origin':origin,'response_type':response_type if visible else -1,
               'start':interval[0] if interval else -1,'end':interval[1] if interval else -1}


def signature(x):
    return set(zip(x[:-2].tolist(),x[1:-1].tolist(),x[2:].tolist()))


def jaccard(a,b):
    return len(a & b)/max(1,len(a | b))


def fit_model(baselines):
    counts=np.ones((V,V),dtype=float)
    for x in baselines: np.add.at(counts,(x[:-1],x[1:]),1)
    nll=-np.log(counts/counts.sum(axis=1,keepdims=True))
    freq=np.bincount(np.concatenate(baselines),minlength=V).astype(float)
    return nll,freq/freq.sum()


def features(x,nll,basefreq,prototype=None):
    loss=np.r_[0,nll[x[:-1],x[1:]]]; cs=np.r_[0,np.cumsum(loss)]
    scores={};best={}
    for w in SCALES:
        starts=np.arange(64,min(176,N-w)+1,STRIDE)
        vals=(cs[starts+w]-cs[starts])/w
        index=int(np.argmax(vals));scores[w]=float(vals[index]);best[w]=(int(starts[index]),int(starts[index]+w))
    w=max(SCALES,key=lambda k:scores[k]);s,e=best[w]
    sub=x[s:e]
    freq=np.bincount(x[64:208],minlength=V).astype(float)/144
    sim=jaccard(signature(sub),prototype) if prototype is not None else 1.0
    s1,e1=best[64]
    sim1=jaccard(signature(x[s1:e1]),prototype) if prototype is not None else 1.0
    # Timestamp-only observation: fixed-rate sampling contains no API identity.
    burst=float(len(x[64:208]))
    return {'Full':scores[w]*sim,'API frequency':float(np.abs(freq-basefreq).sum()/2),
            'Bigram':scores[32],'Temporal only':burst,'No semantics':scores[w]*sim,
            'No signature':scores[w],'Single scale':scores[64]*sim1},signature(sub)


def choose_threshold(values,labels):
    candidates=np.unique(np.quantile(values,np.linspace(0,1,41)))
    best=(-1,0)
    for threshold in candidates:
        pred=values>=threshold
        tp=int(np.sum(pred & labels));fp=int(np.sum(pred & ~labels));fn=int(np.sum(~pred & labels))
        f=2*tp/max(1,2*tp+fp+fn)
        if (f,float(threshold))>best:best=f,float(threshold)
    return best[1]


def learn_rank(observations,method):
    """No alert, hidden response label, relevant-feature set, or test input."""
    absent=defaultdict(list); originals=defaultdict(list)
    for row in observations:
        b=row['behavior']; edit=row['raw_edit'] if method=='No semantics' else row['edit']
        if edit==-1:originals[b].append(row[method])
        else:absent[b,edit].append(row[method])
    ranks={};effects={}
    for b in originals:
        control=float(np.mean(originals[b]))
        effect={j:control-float(np.mean(absent[b,j])) for j in range(13)}
        ranks[b]=sorted(range(13),key=lambda j:(-effect[j],j))
        effects[b]=effect
    return ranks,effects


def run_pipeline():
    observations=[]; truths=[];queryrows=[];modelrows=[];rankrows=[];predrows=[];assoc=[];controls=[]
    for seed in SEEDS:
        for pi,(profile,(noise,missing)) in enumerate(PROFILES.items()):
            rng=np.random.default_rng(seed+1000*pi)
            hidden={b:set(map(int,rng.choice(np.arange(1,13),2,replace=False))) for b in range(6)}
            families=rng.permutation(24)
            split={int(f):'train' if i<16 else 'validation' if i<20 else 'test' for i,f in enumerate(families)}
            perms={int(f):rng.permutation(13) for f in families}
            nll,freq=fit_model([background(rng) for _ in range(80)])
            corpus=[]
            for family in range(24):
                for b in range(6):
                    # B5 is absent from all test families: report unactivated candidates.
                    if split[family]=='test' and b==5:continue
                    for edit in [-1]+list(range(13)):
                        x,truth=emit(rng,b,edit,hidden[b],noise,missing)
                        rid=f'{seed}-{profile}-F{family:02}-B{b}-E{edit}'
                        raw=-1 if edit==-1 else int(perms[family][edit])
                        corpus.append({'id':rid,'seed':seed,'profile':profile,'family':family,'split':split[family],
                            'behavior':b,'edit':edit,'raw_edit':raw,'x':x,'truth':truth})
            # Select a prototype from unchanged discovery stimuli by observable NLL.
            proto={}
            for b in range(6):
                originals=[r for r in corpus if r['split']=='train' and r['behavior']==b and r['edit']==-1]
                candidates=[features(r['x'],nll,freq) for r in originals]
                proto[b]=max(candidates,key=lambda item:item[0]['No signature'])[1]
            processed=[]
            for r in corpus:
                scores,_=features(r['x'],nll,freq,proto[r['behavior']])
                row={k:r[k] for k in ['id','seed','profile','family','split','behavior','edit','raw_edit']}
                row.update(scores);processed.append(row)
                observations.append(dict(row,tokens=' '.join(map(str,r['x'].tolist()))))
                truths.append(dict(id=r['id'],**r['truth']))
            lookup={r['id']:r for r in corpus}
            train=[r for r in processed if r['split']=='train'];val=[r for r in processed if r['split']=='validation']
            ranks={};thresholds={}
            for method in METHODS:
                ranks[method],effects=learn_rank(train,method)
                threshold=choose_threshold(np.array([r[method] for r in val]),
                    np.array([bool(lookup[r['id']]['truth']['visible']) for r in val]))
                thresholds[method]=threshold
                for b in range(6):
                    for j in range(13):rankrows.append({'seed':seed,'profile':profile,'method':method,'behavior':b,
                        'feature':j,'effect':effects[b][j],'rank':ranks[method][b].index(j)+1})
                for r in processed:
                    if r['split']!='test':continue
                    truth=lookup[r['id']]['truth'];pred=int(r[method]>=threshold)
                    predrows.append({'seed':seed,'profile':profile,'method':method,'id':r['id'],
                        'family':r['family'],'behavior':r['behavior'],'regime':'ordinary',
                        'prediction':pred,'visible':truth['visible'],'alert':truth['alert']})
                modelrows.append({'seed':seed,'profile':profile,'method':method,'threshold':threshold,
                    'train_families':','.join(str(f) for f in sorted(split) if split[f]=='train'),
                    'validation_families':','.join(str(f) for f in sorted(split) if split[f]=='validation'),
                    'test_families':','.join(str(f) for f in sorted(split) if split[f]=='test')})
            # Per-behavior support only uses unmodified stimuli; other rows estimate contrasts.
            for b in range(6):
                groups={s:[r for r in processed if r['behavior']==b and r['edit']==-1 and r['split']==s]
                        for s in ['train','test']}
                k={s:sum(r['Full']>=thresholds['Full'] for r in rs) for s,rs in groups.items()}
                lo,hi=wilson(k['test'],len(groups['test']));tl=wilson(k['train'],len(groups['train']))[0]
                assoc.append({'seed':seed,'profile':profile,'behavior':b,'train_n':len(groups['train']),
                    'train_k':k['train'],'train_lower':tl,'retained':int(k['train']>=5 and tl>=.7),
                    'test_n':len(groups['test']),'test_k':k['test'],'test_lower':lo,'test_upper':hi})
            for family in sorted(f for f in split if split[f]=='test'):
                for b in range(5):
                    # Arms see the same hidden rule and have exactly four nonadaptive queries.
                    armchoices={m:ranks[m][b][:4] for m in METHODS}
                    armchoices['Unguided']=list(map(int,rng.permutation(13)[:4]))
                    other=(b+1)%6;armchoices['Shuffled']=ranks['Full'][other][:4]
                    for arm,choices in armchoices.items():
                        success=False
                        for q,choice in enumerate(choices,1):
                            # Unnormalized raw-name ranking is interpreted in the test family's encoding.
                            edit=int(np.where(perms[family]==choice)[0][0]) if arm=='No semantics' else int(choice)
                            equivalent=int(edit!=0);alert=int(bool(equivalent and edit not in hidden[b]))
                            success=success or bool(equivalent and not alert)
                            queryrows.append({'seed':seed,'profile':profile,'family':family,'behavior':b,'arm':arm,
                                'query':q,'ranked_feature':int(choice),'canonical_edit':edit,'equivalent':equivalent,
                                'alert':alert,'success_by_query':int(success)})
                    # Prespecified difficult regimes, each paired across observation methods.
                    for regime in ['same_behavior_other_response','lookalike_other_mechanism','response_without_alert',
                                   'alert_without_response','benign_no_alert']:
                        x,t=emit(rng,b,-1,hidden[b],noise,missing,regime)
                        scores,_=features(x,nll,freq,proto[b])
                        for method in METHODS:
                            predrows.append({'seed':seed,'profile':profile,'method':method,
                                'id':f'{seed}-{profile}-{family}-{b}-{regime}','family':family,'behavior':b,
                                'regime':regime,'prediction':int(scores[method]>=thresholds[method]),
                                'visible':t['visible'],'alert':t['alert']})
                        controls.append({'seed':seed,'profile':profile,'family':family,'behavior':b,
                            'regime':regime,'tokens':' '.join(map(str,x.tolist())),**t})
            print(f'completed seed {seed}, {profile}',flush=True)
    save_csv('observations.csv',observations);save_csv('hidden_evaluation_labels.csv',truths)
    save_csv('learned_rankings.csv',rankrows);save_csv('query_ledger.csv',queryrows)
    save_csv('response_predictions.csv',predrows);save_csv('models_and_splits.csv',modelrows)
    save_csv('association_support.csv',assoc);save_csv('hard_case_observations.csv',controls)
    return queryrows,predrows,assoc


def interval_seed(values):
    # Descriptive interval: mean +/- t(.975,4) * standard error across five seeds.
    return float(np.mean(values)),float(2.776445105*np.std(values,ddof=1)/math.sqrt(len(values)))


def summarize(queries,predictions,associations):
    methodstats=[]
    for method in METHODS+['Unguided','Shuffled']:
        rates=[];macro=[];f1s=[]
        for seed in SEEDS:
            final=[r for r in queries if r['seed']==seed and r['arm']==method and r['query']==4]
            rates.append(np.mean([r['success_by_query'] for r in final]))
            macro.append(np.mean([np.mean([r['success_by_query'] for r in final if r['behavior']==b]) for b in range(5)]))
            pp=[r for r in predictions if r['seed']==seed and r['method']==method and r['regime']=='ordinary']
            if pp:
                tp=sum(r['prediction'] and r['visible'] for r in pp);fp=sum(r['prediction'] and not r['visible'] for r in pp)
                fn=sum(not r['prediction'] and r['visible'] for r in pp)
                f1s.append(2*tp/max(1,2*tp+fp+fn))
        mean,half=interval_seed(rates)
        methodstats.append({'method':method,'success':mean,'seed_halfwidth':half,'macro':float(np.mean(macro)),
                            'response_f1':float(np.mean(f1s)) if f1s else None,'seed_rates':list(map(float,rates))})
    difficult=[]
    for regime in ['ordinary','same_behavior_other_response','lookalike_other_mechanism','response_without_alert','alert_without_response','benign_no_alert']:
        pp=[r for r in predictions if r['method']=='Full' and r['regime']==regime]
        difficult.append({'regime':regime,'n':len(pp),'predictions':sum(r['prediction'] for r in pp),
                          'alerts':sum(r['alert'] for r in pp),'visible':sum(r['visible'] for r in pp)})
    base=next(r for r in methodstats if r['method']=='Full');ung=next(r for r in methodstats if r['method']=='Unguided')
    diff,half=interval_seed(np.array(base['seed_rates'])-np.array(ung['seed_rates']))
    summary={'seeds':SEEDS,'methods':methodstats,'hard_cases':difficult,
             'guidance_difference':{'mean':diff,'halfwidth':half},'observed_candidates':len(associations),
             'retained':sum(r['retained'] for r in associations),'unactivated':sum(r['test_n']==0 for r in associations),
             'query_rows':len(queries),'observation_rows':len(list(csv.DictReader((OUT/'observations.csv').open())))}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary


def tables(s):
    def table(label,caption,columns,header,rows):
        return '\n'.join([r'\begin{table*}[pos=t]',r'\caption{'+caption+'}',r'\label{'+label+r'}\centering\small',
            r'\begin{tabular}{@{}'+columns+r'@{}}\toprule',header+r'\\\midrule',
            *[r+chr(92)*2 for r in rows],r'\bottomrule\end{tabular}\end{table*}'])
    rows=[]
    for r in s['methods']:
        f='--' if r['response_f1'] is None else f'{r["response_f1"]:.3f}'
        rows.append(f'{r["method"]} & {f} & {r["success"]*100:.1f} & {r["macro"]*100:.1f} & $\\pm${r["seed_halfwidth"]*100:.1f}')
    t=table('tab:learned',r'Simulation: guidance learned from discovery API observations, with equal four-query test budgets. Response F1 uses observable-response presence, not internal detector identity. The last column is the half-width of a two-sided 95\% t interval across five independent seed runs; pooled and behavior-macro success coincide in this balanced design.',
            'lrrrr',r'Method & Response F1 & Success (\%) & Macro (\%) & Seed interval (pp)',rows)
    rows=[f'{r["regime"].replace("_"," ")} & {r["n"]} & {r["visible"]} & {r["alerts"]} & {r["predictions"]}' for r in s['hard_cases']]
    t+='\n'+table('tab:hard','Simulation: prespecified difficult cases for the full pipeline. Predictions are observable-response matches. Cases with an unrelated but indistinguishable response remain a limitation for detector attribution.',
            'lrrrr','Condition & Cases & Visible responses & Alerts & Predicted matches',rows)
    (ROOT/'iteration_tables.tex').write_text(t+'\n')


def main():
    OUT.mkdir(exist_ok=True)
    q,p,a=run_pipeline();s=summarize(q,p,a);tables(s)
    print(json.dumps(s,indent=2))


if __name__=='__main__':main()
