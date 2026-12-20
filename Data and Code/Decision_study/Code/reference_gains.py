"""Source-disjoint gain benchmarks for strictly matched jacket thickness pairs."""
from materials import *
import numpy as np

pairs = rd(C/'Information_Assessment/Results/mechanical_training_increments.csv')
transfer = rd(D/'fixed79_additional_predictions.csv')
add_source = {p['SourceGroup'] for p in transfer}
orig = [p for p in pairs if p['source'] not in add_source]
add = [p for p in pairs if p['source'] in add_source]
assert (len(orig), len(add), len(add_source)) == (37, 11, 5)
models = ['GPR_Raw_N','GPR_Membrane6_N','KRR_Raw_N','KRR_Membrane6_N']
slopes = ['Mean_ratio', 'Mechanical_calibrated']
means = rd(D/'aligned_by_group.csv')
ref = {(p['fit'],p['pop'],p['model'],p['group']):float(p['gain_MAE'])
       for p in means if p['arm']=='original'}
observed = {p['UniqueID']: float(p['NuTest'])
            for p in rd(C/'Expanded_database/Data/experimental_database.csv')}
estimated = {}
for code, table in [('79',rd(C/'Comparison/Results/formal/predictions.csv')),
                    ('115',rd(C/'Expanded_database/Results/formal/predictions.csv')),
                    ('transfer',transfer)]:
    for r in table:
        if r.get('scheme','source')!='source': continue
        k=code,r['model'],r['UniqueID']
        assert k not in estimated
        estimated[k]=float(r.get('predicted_kN',r.get('prediction_kN')))
assert len(estimated)==4*(79+115+36)

def fitted(data):
    srcs=sorted({r['source'] for r in data})
    groupcount={s:len({r['group']for r in data if r['source']==s})for s in srcs}
    pergroup=Counter(r['group']for r in data)
    weights=np.array([1/(len(srcs)*groupcount[r['source']]*pergroup[r['group']])for r in data])
    denominator=np.array([float(r['nominal_capacity_kN']) for r in data])
    x=np.array([float(r['mechanical_gain_kN'])for r in data])/denominator
    y=np.array([float(r['observed_gain_kN'])for r in data])/denominator
    assert min(x)>0 and min(y)>0 and abs(weights.sum()-1.)<1e-12
    return {slopes[0]:float(weights@(y/x)),slopes[1]:float(max(0.,(weights@(x*y))/(weights@(x*x))))}

def group_draws(src, n=50000, seed=20261217):
    rng=np.random.default_rng(seed)
    sources=sorted(set(src))
    draws=rng.integers(0,len(sources),size=(n,len(sources)))
    a=np.zeros((n,len(src)))
    for k,s in enumerate(sources):
        idx=np.flatnonzero(src==s)
        rows,_=np.nonzero(draws==k)
        pick=rng.choice(idx,(len(rows),len(idx)))
        np.add.at(a,(rows[:,None],pick),1)
    return a

records=[]
summary=[]
contrasts=[]

for fit,pop,train,targets in [('79','original',orig,orig),('transfer','additional',orig,add),
                              ('115','original',pairs,orig),('115','additional',pairs,add),
                              ('115','expanded',pairs,pairs)]:
    z=[]
    for r in targets:
        g=r['group']
        s=r['source']
        ad=int(r['adjacent_index'])
        fold=[a for a in train if a['source']!=s]
        assert all(a['source']!=s for a in fold)
        coef=fitted(fold)
        ii,jj=([x for x in r[key].split('|')] for key in ('lower_ids','upper_ids'))
        def diff(fetch):
            return stats.fmean(fetch(i) for i in jj)-stats.fmean(fetch(i)for i in ii)
        true=diff(observed.__getitem__)
        assert abs(true-float(r['observed_gain_kN']))<1e-8
        for model in models+slopes:
            prediction=(diff(lambda i:estimated[fit,model,i]) if model in models
                        else float(r['mechanical_gain_kN'])*coef[model])
            z.append(dict(fit=fit,pop=pop,source=s,group=g,adjacent_index=ad,
                          model=model,coefficient=coef.get(model,''),observed_kN=true,
                          force_increment_kN=float(r['mechanical_gain_kN']),
                          observed_ratio=true/float(r['mechanical_gain_kN']),
                          predicted_ratio=prediction/float(r['mechanical_gain_kN']),
                          predicted_kN=prediction,abs_error_kN=abs(prediction-true)))
    records.extend(z)
    groups=sorted({r['group'] for r in targets})
    gsrc={r['group']:r['source']for r in targets}
    counts=Counter(r['group'] for r in targets)
    src=np.array([gsrc[g] for g in groups])
    sources=sorted(set(src))
    vals=[]
    for g in groups:
        row=[]
        for m in models+slopes:
            errs=[r['abs_error_kN'] for r in z if r['model']==m and r['group']==g]
            assert len(errs)==counts[g]
            row.append(stats.fmean(errs))
            check=ref.get((fit,pop,m,g))
            if check is not None: assert abs(check-row[-1])<1e-8
        vals.append(row)
    x=np.asarray(vals)
    cluster=group_draws(src)
    num=np.array([counts[g] for g in groups],float)
    for s in sources:
        pick=(src==s)
        for i,m in enumerate(models+slopes):
            summary.append(dict(fit=fit,pop=pop,source=s,pairs=int(sum(num[pick])),
                                groups=int(pick.sum()),weight='pair',model=m,
                                gain_MAE_kN=np.average(x[pick,i],weights=num[pick])))
    for weighting,w in [('pair',num),('source',np.array([1/(src==s).sum()for s in src]))]:
        total=np.average(x,axis=0,weights=w)
        for i,m in enumerate(models+slopes):
            summary.append(dict(fit=fit,pop=pop,source='all',pairs=len(targets),groups=len(groups),
                                weight=weighting,model=m,gain_MAE_kN=total[i]))
        samples=cluster*w
        samples=samples/samples.sum(axis=1,keepdims=True)
        assert np.max(np.abs(samples.sum(axis=1)-1))<1e-12
        for j,m in enumerate(models+[slopes[1]]):
            k=j if j<4 else 5
            delta=x[:,4]-x[:,k]
            draw=samples@delta
            drops=[np.average(delta[src!=s],weights=w[src!=s])for s in sources]
            nbetter=sum(np.average(delta[src==s],weights=num[src==s])<0 for s in sources)
            lo,hi=np.percentile(draw,[2.5,97.5])
            contrasts.append(dict(fit=fit,pop=pop,sources=len(sources),pairs=len(targets),
                                  weight=weighting,comparator=m,ratio_minus_comparator_kN=total[4]-total[k],
                                  p025=lo,p975=hi,minimum_omission=min(drops),maximum_omission=max(drops),
                                  lower_pair_MAE_sources=nbetter))
for t in summary:
    match=[r for r in records if r['fit']==t['fit']and r['pop']==t['pop']and r['model']==t['model']
           and (t['source']=='all' or r['source']==t['source'])]
    assert len(match)==t['pairs']
    def aggregate(field):
        if t['weight']=='pair':
            return stats.fmean(r[field]for r in match)
        gset={r['group']:r['source'] for r in match}
        gvals={g:stats.fmean(r[field] for r in match if r['group']==g)for g in gset}
        return stats.fmean(stats.fmean(gvals[g]for g in gset if gset[g]==s)for s in sorted(set(gset.values())))
    for field in ('force_increment_kN','observed_ratio','predicted_ratio'):
        t['mean_'+field]=aggregate(field)
    assert abs(t['gain_MAE_kN']-aggregate('abs_error_kN'))<1e-7
    total=sum(q['abs_error_kN']for q in records if q['model']==t['model'] and q['fit']==t['fit']and q['pop']==t['pop'])
    t['share_total_abs_error_pct']=100.*sum(r['abs_error_kN']for r in match)/total
diagnostics=[]
for fitting,scope in [('79','original'),('115','expanded')]:
    rows=[r for r in records if r['model']=='Mean_ratio'and r['fit']==fitting and r['pop']==scope]
    av=stats.fmean
    sources=sorted({r['source']for r in rows})
    def by_group(sub,key):
        return av(av(r[key]for r in sub if r['group']==g)for g in sorted({r['group']for r in sub}))
    mean=av(by_group([r for r in rows if r['source']==s],'observed_ratio')for s in sources)
    n=len(sources)
    for s in sources:
        chosen=[r for r in rows if r['source']==s]
        val=by_group(chosen,'observed_ratio')
        c=chosen[0]['coefficient']
        assert all(r['coefficient']==c for r in chosen)
        err=n/(n-1)*(mean-val)
        assert abs(c-val-err)<1e-12
        for r in chosen:
            assert abs(r['force_increment_kN']*abs(c-r['observed_ratio'])-r['abs_error_kN'])<1e-8
        diagnostics.append(dict(fit=fitting,source=s,sources=n,pairs=len(chosen),source_ratio=val,
                                training_ratio=c,all_source_ratio=mean,normalised_bias=err,
                                mean_force_kN=av(r['force_increment_kN'] for r in chosen),
                                mean_absolute_gain_error_kN=av(r['abs_error_kN']for r in chosen),
                                error_share_pct=100*sum(r['abs_error_kN']for r in chosen)/sum(r['abs_error_kN']for r in rows)))
dump('source_ratio_identity.csv',diagnostics)
dump('reference_gain_pairs.csv',records)
dump('reference_gain_summary.csv',summary)
dump('reference_gain_contrasts.csv',contrasts)

