from materials import *
from itertools import product
import numpy as np
def exact_case(b,m,h,v,z,a):
    assert b<m<h
    gap=max(0.,z-v)
    irreducible=max(0.,h-m-gap)
    insuff=max(0.,min(v+a,h)-m)
    reject=max(0.,h-max(b,v+a,z+a))
    return np.array((irreducible,insuff,reject))/(h-b)
def enumerate_case(b,m,h,v,z,a):
    points=sorted({b,m,h,*[x for x in [v+a,z+a]if b<x<h]})
    result=np.zeros(4)
    for u,w in zip(points,points[1:]):
        demand=(u+w)/2
        state=(0 if demand<=m else 2) if demand<=v+a else ((1 if demand<=m else 0) if demand<=z+a else 3)
        result[state]+=(w-u)/(h-b)
    return result
def vcheck(b,m,h,v,z,a):
    floor,bad,reject=exact_case(b,m,h,v,z,a)
    states=enumerate_case(b,m,h,v,z,a)
    assert max(abs(states[2]-bad),abs(states[3]-reject))<1e-9
    assert bad+reject>=floor-1e-9 and max(states[0],sum(states[:2]))<=1-floor+1e-9
    return floor,bad,reject
for b,m,h in [(1.,2.,3.),(1.,2.,5.),(.5,3.,4.)]:
    for v,z in product([0.,.5,1.,2.,3.,4.,5.],repeat=2):
        for a in sorted({t-w for t in [b,m,h] for w in [v,z]}|{-8.,0.,8.,1.5,-1.75}):
            vcheck(b,m,h,v,z,a)
        floor,bad,reject=vcheck(b,m,h,v,z,m-v)
        assert abs(bad+reject-floor)<1e-10
        assert abs(enumerate_case(b,m,h,v,z,m-v)[0]+floor-1)<1e-10
p=rd(C/'Information_Assessment/Data/candidate_level_predictions.csv')
obs={r['UniqueID']:float(r['NuTest']) for r in rd(C/'Expanded_database/Data/experimental_database.csv')}
levels=defaultdict(list)
for t in p:
    if t['model']=='GPR_Raw_N':
        levels[t['group']].append((float(t['Tf_mm']),t['source'],t['ids'].split('|')))
groups={g:sorted(z) for g,z in levels.items() if len(z)==3}
assert len(groups)==16 and len(set(t[0][1]for t in groups.values()))==5
base=defaultdict(dict)
for t in rd(C/'Expanded_database/Results/formal/predictions.csv'):
    if t['scheme']=='source':
        base[t['model']][t['UniqueID']]=float(t['predicted_kN'])
design={(a,r,m):vals for (a,r,c,m),vals in memberships().items() if c=='115'}
for model,values in base.items():
    design['original',0,model]=values
bench={t['omitted']:t for t in rd(D/'mechanical_slopes.csv')}
gain={(r['group'],int(r['adjacent_index'])):float(r['mechanical_gain_kN']) for r in rd(C/'Information_Assessment/Results/mechanical_training_increments.csv')}
saved={(r['group'],r['rule']):r for r in rd(D/'group_diagnostics.csv')if r['domain']=='full'}
out=[]
agg=[]
for arm,rep,model in sorted([*design,*[('original',0,m) for m in ['Mechanical_calibrated','Mean_ratio','Mechanical_unfitted']]]):
    records=[]
    for g,t in sorted(groups.items()):
        source=t[0][1]
        b,m,h=[stats.fmean([obs[i]for i in ids])for _,_,ids in t]
        if (arm,rep,model)in design:
            est=design[arm,rep,model]
            pb,v,z=[stats.fmean([est[i]for i in ids])for _,_,ids in t]
            rule=model+'_additive'
        else:
            beta=1. if model=='Mechanical_unfitted' else float(bench[source][model])
            pb=b
            v=b+beta*gain[g,0]
            z=v+beta*gain[g,1]
            rule=model
        floor,bad,rej=vcheck(b,m,h,v,z,b-pb)
        optimum=m-v
        knots=sorted({c-x for c in [b,m,h] for x in [v,z]})
        losses=[sum(enumerate_case(b,m,h,v,z,tau)[2:]) for tau in knots]
        best=enumerate_case(b,m,h,v,z,optimum)
        assert max(abs(min(losses)-floor),abs(1-best[0]-floor))<1e-9
        assert (floor<1e-10)==(h-z<=m-v+1.e-9)
        if arm=='original':
            row=saved[g,rule]
            assert max(abs(bad*100-float(row['insufficient'])),abs(rej*100-float(row['rejected'])))<1e-7
        gap=z-v
        records.append(dict(arm=arm,rep=rep,rule=rule,source=source,group=g,b_kN=b,m_kN=m,h_kN=h,actual_upper_gain=h-m,predicted_upper_gain=gap,shift_kN=b-pb,lower_kN=h-z,upper_kN=m-v,span_kN=h-b,floor_pct=100*floor,minimum_at_bound_pct=100*best[0],insufficient_pct=100*bad,rejection_pct=100*rej,loss_pct=100*(bad+rej),distance_pct=100*(bad+rej-floor) if bad+rej>floor+1.e-12 else 0.,positive_floor=int(floor>1e-10),attained=int(bad+rej-floor<1.e-10)))
    out.extend(records)
    sources=sorted({r['source']for r in records})
    agg.append(dict(arm=arm,rep=rep,rule=rule,sources=len(sources),groups=len(records),positive_floor=sum(r['positive_floor']for r in records),attained=sum(r['attained']for r in records),**{metric:stats.fmean(stats.fmean(r[metric]for r in records if r['source']==s)for s in sources)for metric in ['floor_pct','loss_pct','distance_pct','minimum_at_bound_pct','insufficient_pct','rejection_pct']}))
assert len(out)==880 and len(agg)==55
dump('selection_floor_by_group.csv',out)
dump('selection_floor.csv',agg)
rows=[]
for r in agg:
    if r['arm']!='original':continue
    d={k:v for k,v in r.items() if k not in ['arm','rep']}
    data=[a for a in out if a['rule']==r['rule'] and a['arm']=='original']
    src=np.array([t['source'] for t in data])
    s=sorted(set(src))
    count=len(s)
    n=50000
    rng=np.random.default_rng(20261217)
    draws=rng.integers(0,count,(n,count))
    weights=np.zeros((n,len(data)))
    for k,x in enumerate(s):
        indices=np.flatnonzero(src==x)
        a,_=np.nonzero(draws==k)
        pick=rng.choice(indices,(len(a),len(indices)))
        np.add.at(weights,(a[:,None],pick),1/(count*len(indices)))
    np.testing.assert_allclose(weights.sum(axis=1),1)
    for key in ['floor_pct','loss_pct','distance_pct']:
        vec=np.array([t[key] for t in data])
        lo,hi=np.quantile(weights@vec,[.025,.975])
        d[key+'_low']=lo
        d[key+'_high']=hi
    rows.append(d)
dump('selection_floor_intervals.csv',rows)
