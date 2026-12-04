"""Verify source-count arithmetic and the generated simulation ledgers."""
import csv
import json
import math
from pathlib import Path
from simulate_validation import wilson

ROOT=Path(__file__).resolve().parent
def read(name):
    with (ROOT/'simulation'/name).open() as f:return list(csv.DictReader(f))

def mcnemar(b,c):
    n=b+c
    return min(1,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n)

def main():
    original={}
    for name,counts in [('Falcon',(13,1,0,2)),('Kaspersky',(2,4,2,8)),('Elastic',(4,0,1,11))]:
        aa,ap,pa,pp=counts
        assert sum(counts)==16
        original[name]={'contingency':counts,'agreement':(aa+pp)/16,
                        'agreement_ci':wilson(aa+pp,16),'nonalerting':(aa+ap)/16,
                        'nonalerting_ci':wilson(aa+ap,16)}
    assert 6+1+1+3+5+0+0==16
    p=[mcnemar(9,1),mcnemar(11,1),mcnemar(6,4)]
    order=sorted(range(3),key=p.__getitem__);adjusted=[0]*3;running=0
    for i,j in enumerate(order):
        running=max(running,min(1,p[j]*(3-i)));adjusted[j]=running
    original['comparisons']={'raw':p,'holm':adjusted}
    original['semantic_high_ci']=wilson(40,50)
    original['wilson_boundary']={'5/5':wilson(5,5)[0],'9/9':wilson(9,9)[0],'18/20':wilson(18,20)[0]}
    assert wilson(18,20)[0]<.70 and wilson(9,9)[0]>=.70
    hits=read('execution_hits.csv');assoc=read('associations.csv')
    assert len(hits)==4320 and len({r['trace'] for r in hits})==4320
    assert len(assoc)==24
    for r in assoc:
        records=[h for h in hits if h['profile']==r['profile'] and h['behavior']==r['behavior']]
        for split,prefix in [('train','train'),('test','test')]:
            partition=[h for h in records if h['split']==split]
            k=sum(int(h['strict_hit']) for h in partition)
            assert len(partition)==int(r[prefix+'_n']) and k==int(r[prefix+'_k'])
            assert abs(wilson(k,len(partition))[0]-float(r[prefix+'_lower']))<1e-12
        assert int(r['retained'])==int(int(r['train_k'])>=5 and float(r['train_lower'])>=.7)
    result={'original_aggregate_calculations':original,'checks':[
        'All 24 association denominators and Wilson intervals recomputed from 4,320 execution records.',
        'Original contingency tables, Venn totals, Wilson intervals, and Holm-adjusted paired tests recomputed.']}
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
