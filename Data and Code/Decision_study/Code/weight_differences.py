from materials import *
import numpy as np
aligned=rd(D/'aligned_by_group.csv')
metric=rd(D/'aligned_metrics.csv')
idx={(r['fit'],r['pop'],r['model'],r['weight']):r for r in metric if r['arm']=='original'}
rows=[]
for co,pop in [('79','original'),('115','original'),('115','expanded'),('transfer','additional')]:
    v={(r['model'],r['group']):r for r in aligned if r['arm']=='original' and r['fit']==co and r['pop']==pop}
    groups=sorted({k[1]for k in v})
    src=np.array([v['GPR_Raw_N',g]['source']for g in groups])
    pairs=np.array([float(v['GPR_Raw_N',g]['pairs'])for g in groups])
    labs=sorted(set(src))
    n=len(labs)
    rng=np.random.default_rng(20261217)
    B0=50000
    draws=rng.integers(0,n,(B0,n))
    cluster=np.zeros((B0,len(groups)))
    sizes=np.ones(len(groups))
    for i,h in enumerate(labs):
        at=np.flatnonzero(src==h)
        a,_=np.nonzero(draws==i)
        b=rng.choice(at,(len(a),len(at)))
        np.add.at(cluster,(a[:,None],b),1)
        sizes[at]=len(at)
    for key,kw in [('pair',pairs),('group',np.ones(len(src))),('source',1/sizes)]:
        w=kw/kw.sum()
        d=cluster*kw
        d/=d.sum(axis=1,keepdims=True)
        for f in ['GPR','KRR']:
            m=f+'_Membrane6_N'
            r=f+'_Raw_N'
            def matrix(model):
                val=np.array([[float(v[model,g][k])for k in ['end_MAE','gain_MAE','suff','minimum','bad','reject']]for g in groups])
                q=idx[co,pop,model,key]
                np.testing.assert_allclose(w@val,[float(q[z]) for z in ['endpoint_MAE','gain_MAE','sufficient','minimum','insufficient','rejected']],atol=1.e-8,rtol=1.e-11)
                return np.insert(val,2,val[:,0]-val[:,1]/2,axis=1)
            u=matrix(r)
            y=matrix(m)
            dv=y-u
            delta=w@dv
            assert abs(2*(delta[0]-delta[2])-delta[1])<1.e-8
            samples=d@dv
            lo,hi=np.percentile(samples,[2.5,97.5],axis=0)
            deletes=[]
            for h in labs:
                z=kw*(src!=h)
                deletes.append((z/z.sum())@dv)
            de=np.array(deletes)
            for j,metricname in enumerate(['endpoint_MAE','gain_MAE','overlap','sufficient','minimum','insufficient','rejected']):
                rows.append(dict(fit=co,pop=pop,family=f,weight=key,metric=metricname,sources=n,groups=len(groups),adjacent=int(sum(pairs)),raw=w@u[:,j],membrane=w@y[:,j],membrane_minus_raw=delta[j],p025=lo[j],p975=hi[j],omit_min=min(de[:,j]),omit_max=max(de[:,j])))
dump('matched_contrasts.csv',rows)
out=[]
x=rd(D/'seed_metrics.csv')
for key in ['MAPE','gain_MAE','gain_MAE_source','additive_minimum','additive_sufficient','additive_insufficient','additive_reject','additive_infeasible_reject']:
    maximize=key in ('additive_minimum','additive_sufficient','additive_infeasible_reject')
    for arm,rep in sorted({(v['arm'],v['rep'])for v in x}):
        vals=[r for r in x if (r['arm'],r['rep'])==(arm,rep) and r['pop']=='expanded']
        vals.sort(key=lambda r:float(r[key]),reverse=maximize)
        assert len(vals)==4
        delta=abs(float(vals[0][key])-float(vals[1][key]))
        best=[v['model']for v in vals if abs(float(v[key])-float(vals[0][key]))<=1.e-8]
        out.append(dict(metric=key,arm=arm,rep=rep,lowest_or_highest='|'.join(best),first=float(vals[0][key]),second=float(vals[1][key]),absolute_gap=delta))
dump('task_leaders.csv',out)
