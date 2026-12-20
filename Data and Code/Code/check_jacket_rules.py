import numpy as np
import pandas as pd
from screen_jackets import decision, ROOT, MODELS, screen, descriptors

def read(name):
    return pd.read_csv(ROOT/name,float_precision='round_trip')

def benchmark_tests(candidates):
    from screen_jackets import MECHANICAL, COLUMNS, mechanical_profile
    data=read('Expanded_database/Data/experimental_database.csv').set_index('UniqueID')
    increments=read('Information_Assessment/Results/mechanical_training_increments.csv')

    matched=candidates[candidates.model==MODELS[0]].copy()
    training=read('Comparison/Data/main79.csv')
    original=set(training.SourceGroup)
    labels={'mean-ratio':'Mean_ratio','fitted-slope':'Mechanical_calibrated','unit-slope':'Mechanical_unfitted'}
    results=[]
    for group,f in matched.groupby('group'):
        f=f.sort_values('Tf_mm')
        source=f.source.iloc[0]
        ids=[s.split('|')[0] for s in f.ids]
        z=descriptors(data.loc[ids,COLUMNS]).reset_index(drop=True)
        obs=f.observed_mean_kN.to_numpy()
        nom=f.nominal_capacity_kN.iloc[0]
        d=nom*np.arange(10,61)/20
        for rule in MECHANICAL:
            o=mechanical_profile(z,obs[0],rule,'expanded',source)
            p=o.conditioned_capacity_kN.to_numpy()
            y= increments[increments.source!=source]
            u=y.normalized_mechanical_gain.to_numpy()
            v=y.normalized_observed_gain.to_numpy()
            weights=1/(y.groupby('source').group.transform('nunique')*y.groupby(['source','group']).group.transform('size'))
            b={'unit-slope':1.,'mean-ratio':np.average(v/u,weights=weights),
               'fitted-slope':max(0.,np.sum(weights*u*v)/np.sum(weights*u*u))}[rule]
            step=increments[increments.group==group].sort_values('adjacent_index').mechanical_gain_kN.to_numpy()
            expected=obs[0]+np.r_[0.,np.cumsum(b*step)]
            assert np.allclose(p,expected,rtol=1e-13,atol=1e-9)
            for request in d:
                q,row=decision(p,request,obs[0],'additive')
                eligible=np.flatnonzero(expected>=request)
                j=int(eligible[0]) if len(eligible) else -1
                assert j==row['selected_level_index']
                results.append(dict(rule=labels[rule],group=group,source=source,reject=j==-1,
                                  sufficient=j>=0 and obs[j]>=request,
                                  insufficient=j>=0 and obs[j]<request,
                                  excess=j>0 and obs[j-1]>=request))
        if source not in original:
            for rule in MECHANICAL[:2]:
                t=screen(z,None,nom,obs[0],rule,'comparison')
                assert t.fit_pairs.iloc[0]==37 and t.fit_sources.iloc[0]==5
    assert len(results)==3*32*51
    rates=pd.DataFrame(results).groupby(['rule','source','group']).mean().groupby(level=[0,1]).mean().groupby(level=0).mean()*100
    reference=read('Decision_study/Results/grid_domains.csv')
    reference=reference[(reference.domain=='all_requests')&(reference.levels==0)].set_index('rule')
    err=np.abs(rates-reference.loc[rates.index,rates.columns]).to_numpy().max()
    assert err<1e-10
    example=read('Data/Examples/jacket_candidates.csv')
    for c,n,g in [('comparison',37,5),('expanded',48,9)]:
        for rule in MECHANICAL:
            o=screen(example.iloc[::-1],None,1900.,1749.,rule,c)
            assert o.Tf.is_monotonic_increasing and o.selected.sum()<=1
            assert (o.fit_pairs.iloc[0],o.fit_sources.iloc[0])==((0,0) if rule=='unit-slope' else (n,g))
            assert np.allclose(o.decision_capacity_kN,o.conditioned_capacity_kN,rtol=1e-14)
    for bad in (None,0.,-1.,np.inf):
        try: screen(example,None,1900.,bad,'mean-ratio','expanded')
        except ValueError:continue
        raise AssertionError('first-level measurement')
    print(f'Mechanical jacket choices {len(results)}, maximum rate difference {err:.3g} percentage points.')


def main():
    records=read('Engineering_Assessment/Results/Assessment/all_scenarios_decisions.csv')
    records=records[records.scenario.isin(['anchored_matched','descriptor_only'])]
    candidates=read('Engineering_Assessment/Results/Primary/candidate_level_predictions.csv')
    intervals=read('Information_Assessment/Results/anchor_choice_intervals.csv')
    intervals=intervals[(intervals.scope=='all') & intervals.policy.str.startswith(('GPR','KRR'))]
    matched=intervals[(intervals.lower_delta_kN<=0)&(intervals.upper_delta_kN>0)]
    ref=matched.set_index(['group','policy','demand_ratio']).to_dict('index')
    tests=0
    counts=0
    primary=0
    for (group,model),frame in candidates.groupby(['group','model']):
        g=frame.sort_values('Tf_mm')
        p=g.predicted_mean_kN.to_numpy()
        first=float(g.observed_mean_kN.iloc[0])
        subset=records[(records.group==group)&(records.policy==model)]
        for rec in subset.itertuples():
            known=rec.scenario=='anchored_matched'
            rule='additive' if known else 'descriptor'
            d=rec.demand_kN
            q,row=decision(p,d,first if known else None,rule)
            j=row['selected_level_index']
            assert j==rec.selected_level_index
            if j>=0:assert abs(q[j]-rec.selected_prediction_kN)<1e-8
            tests+=1
            if rec.truth_domain=='nontrivial_feasible':primary+=1
            if not known:continue
            for rule in ('additive','proportional'):
                q,row=decision(p,d,first,rule)
                expected=ref[group,model+'_'+rule,rec.demand_ratio]
                assert abs(expected['demand_kN']-d)<1e-9
                for name in ['lower_delta_kN','upper_delta_kN']:
                    assert np.isclose(row[name],expected[name],rtol=1e-11,atol=1e-8)
                for name in ['selected_level_index','lower_closed','upper_closed']:
                    assert row[name]==expected[name]
                counts+=1
    assert tests==counts==13056 and primary==1720


    assert decision([10,14,12],14)[1]['selected_level_index']==1
    assert decision([10,14,12],14.01)[1]['selected_level_index']==-1
    assert decision([10,14],14,10,'additive')[1]['lower_delta_kN']==0
    assert decision([10,14],14,10,'additive')[1]['lower_closed']
    for raw in ([10.,14.,12.],[16.,9.,8.],[12.,13.,15.]):
        for first in (5.,10.,20.):
            for demand in (5.,8.,12.,14.,22.):
                q,rec=decision(raw,demand,first,'screen')
                assert q[0]==first and q[1:].tolist()==raw[1:]
                assert rec['selected_level_index']==next((j for j,v in enumerate(q) if v>=demand),-1)
                for z in (1.,5.,10.,15.,20.,demand,demand+1.,demand-.5):
                    _,moved=decision(raw,demand,z,'screen')
                    inside=rec['lower_delta_kN']<=z-first<rec['upper_delta_kN']
                    assert inside==(rec['selected_level_index']==moved['selected_level_index'])
    example=read('Data/Examples/jacket_candidates.csv')
    for group in ('comparison','expanded'):
        for model in MODELS:
            a=screen(example,model,1900.,1749.,'additive',group)
            assert a.decision_capacity_kN.iloc[0]==1749. and a.selected.sum()<=1
    for k,v in [('D',2.),('L',np.inf),('Tf',0.),('fy',np.nan),('FRPType','other')]:
        try: descriptors(example.assign(**{k:v}))
        except ValueError:continue
        raise AssertionError(k)
    benchmark_tests(candidates)
    print(f'Jacket choices {tests}, primary choices {primary}, choice intervals {counts}.')

if __name__=='__main__':
    main()
