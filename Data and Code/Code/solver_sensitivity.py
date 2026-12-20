import sys
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import warnings
import json
import argparse
import tempfile
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import clone
from threadpoolctl import threadpool_limits
from continuous_demand import fractions, classify

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Solver_sensitivity/Results'
FORMAL='Expanded_database/Results/formal/'
MODELS=('GPR_Membrane6_N','GPR_Raw_N')

def read(p):
    return pd.read_csv(ROOT/p,float_precision='round_trip')

def jobs():
    registry=json.loads((ROOT/'Config/model_registry.json').read_text(encoding='utf8'))
    for row in registry:
        if '/GPR_' not in row['path']:continue
        path=ROOT/row['path']
        cfg=json.loads((path.parent/'selection.json').read_text(encoding='utf8'))
        messages=cfg.get('selected_warnings',cfg.get('warnings',[]))
        abnormal=any('failed to converge' in w.get('message','') for w in messages)
        if abnormal or (row['path'].startswith(FORMAL) and row['job']['scheme']=='source'):
            yield row,abnormal

def fit_again(row,abnormal):
    file=ROOT/row['path']
    base=ROOT/Path(row['data']).parent.parent
    sys.path.insert(0,str(base/'Code'))
    from route_features import features
    f=joblib.load(file)
    X=read(row['data']) if row['path'].startswith('Expanded_database/') else pd.read_csv(ROOT/row['data'])
    table=X.iloc[row['job']['test']].copy()
    obs=table.NuTest.to_numpy()
    x,offset,_=features(table,f['view'])
    zx=(x[:,f['keep']]-f['mu'][f['keep']])/f['sd'][f['keep']]
    original=getattr(f['model'],'estimator',f['model'])
    result=[]
    pred={}
    for method in ['original','same_starts','polish']:
        optimizations=[]
        if method=='original':
            model=original
        else:
            def solve(objective,initial_theta,bounds):
                r=minimize(objective,initial_theta,jac=True,bounds=bounds,method='L-BFGS-B',
                    options=dict(maxls=100,ftol=1e-12,gtol=1e-8,maxiter=15000))
                optimizations.append(r)
                return r.x,r.fun
            model=clone(original)
            if method=='polish':
                model.set_params(kernel=clone(original.kernel_),n_restarts_optimizer=0)
            model.set_params(optimizer=solve)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                model.fit(original.X_train_,original.y_train_)
        p=offset*np.exp(f['ym']+f['ys']*model.predict(zx))
        assert np.isfinite(p).all() and np.all(p>0)
        pred[method]=p
        result.append(dict(task=row['job']['task'],model=file.parent.name,method=method,
            original_line_search_warning=abnormal,starts=len(optimizations) if optimizations else 2,
            successful_reoptimisations=sum(int(v.success) for v in optimizations) if optimizations else np.nan,
            training_log_likelihood=model.log_marginal_likelihood_value_,
            log_likelihood_change=model.log_marginal_likelihood_value_-original.log_marginal_likelihood_value_,
            n=len(p),MAPE_percent=np.mean(abs(p/obs-1))*100,
            maximum_absolute_capacity_change_kN=np.max(abs(p-pred['original']))))
    saved=read(file.parent/'predictions.csv')
    assert saved.UniqueID.tolist()==table.UniqueID.tolist()
    assert np.max(abs(saved.predicted_kN.to_numpy()-pred['original']))<1e-7
    table=table[['UniqueID','SourceGroup','Tf','NuTest']].copy()
    table['task']=row['job']['task']
    table['model']=file.parent.name
    for key,values in pred.items():table[key]=values
    return result,table

def effects(p):
    d=read('Engineering_Assessment/Results/Assessment/all_scenarios_decisions.csv')
    d=d[(d.scenario=='descriptor_only')&(d.truth_domain=='nontrivial_feasible')]
    levels=read('Engineering_Assessment/Results/Primary/candidate_level_predictions.csv')
    records=[]
    for model in MODELS:
        t=p[p.model==model].set_index('UniqueID')
        assert len(t)==115 and t.index.is_unique
        for method in ('original','same_starts','polish'):
            for rule in ('descriptor','additive'):
                rows=[]
                gains=[]
                changed=0
                for group,g in levels[levels.model==model].groupby('group'):
                    g=g.sort_values('Tf_mm')
                    y=g.observed_mean_kN.to_numpy()
                    v=np.array([t.loc[ids.split('|'),method].mean() for ids in g.ids])
                    old=g.predicted_mean_kN.to_numpy()
                    gains.extend(abs(np.diff(v)-np.diff(y)))
                    q=v if rule=='descriptor' else y[0]+(v-v[0])
                    prior=old if rule=='descriptor' else y[0]+(old-old[0])
                    z=d[(d.policy==model)&(d.group==group)]
                    chosen=[classify(y,q,x) for x in z.demand_kN]
                    absrates=fractions(y,q,y[0],max(y))
                    changed+=sum(j[0]!=classify(y,prior,x)[0]for j,x in zip(chosen,z.demand_kN))
                    rates=np.array([j[2]for j in chosen]).mean(0)
                    rows.append([g.source.iloc[0],*rates[:3],*absrates[:3]])
                cols=['grid_sufficient','grid_insufficient','grid_rejected','full_sufficient','full_insufficient','full_rejected']
                agg=pd.DataFrame(rows,columns=['source']+cols).groupby('source').mean().mean()
                assert len(gains)==48
                records.append(dict(model=model,method=method,rule=rule,
                    MAPE_percent=100*np.mean(abs(t[method]/t.NuTest-1)),
                    gain_MAE_kN=np.mean(gains),changed_of_215=changed,**agg.to_dict()))
    return pd.DataFrame(records)


def selection_offsets(p):
    tab=read('Engineering_Assessment/Results/Primary/candidate_level_predictions.csv')
    rows=[]
    for model in MODELS:
        t=p[p.model==model].set_index('UniqueID')
        assert len(t)==115 and t.index.is_unique
        for method in ('original','same_starts','polish'):
            for name,g in tab[tab.model==model].groupby('group'):
                g=g.sort_values('Tf_mm')
                y=g.observed_mean_kN.to_numpy()
                q=np.array([t.loc[ids.split('|'),method].mean() for ids in g.ids])
                assert np.all(np.diff(y)>0)
                screen=np.r_[y[0],q[1:]]
                add=y[0]+(q-q[0])
                out={}
                for rule,z in [('descriptor',q),('screen',screen),('additive',add)]:
                    rates=fractions(y,z,y[0],y[-1])
                    for k,val in zip(('sufficient','insufficient','reject'),rates[:3]):
                        out[rule+'_'+k]=val*100
                out['after_screen_pp']=out['additive_sufficient']-out['screen_sufficient']
                if len(y)==3:
                    out['bound_pct']=max(0., y[2]-y[1]-max(0.,q[2]-q[1]))*100/(y[2]-y[0])
                    out['excess_pp']=100-out['additive_sufficient']-out['bound_pct']
                    assert out['excess_pp'] > -1.e-8
                rows.append(dict(model=model,method=method,source=g.source.iloc[0],group=name,levels=len(y),**out))
    data=pd.DataFrame(rows)
    counts=data.groupby(['model','method']).size()
    assert len(counts)==6 and np.all(counts==32)
    agg=[]
    for n in (0,2,3):
        subset=data if n==0 else data[data.levels==n]
        for (m,method),g in subset.groupby(['model','method']):
            z=g.drop(columns=['model','method','levels','group']).groupby('source').mean().mean().to_dict()
            if n!=3:z['bound_pct']=z['excess_pp']=np.nan
            agg.append(dict(model=m,method=method,levels=n,groups=len(g),sources=g.source.nunique(),**z))
    return data,pd.DataFrame(agg)

def analysis(out):
    out.mkdir(exist_ok=True,parents=True)
    records=[];pred=[];primary=[]
    with threadpool_limits(limits=1):
        for row,flag in jobs():
            r,p=fit_again(row,flag)
            records.extend(r);pred.append(p)
            if row['path'].startswith(FORMAL):primary.append(p)
    summary=pd.DataFrame(records)
    assert len(summary)==75 and len(primary)==22
    agg=effects(pd.concat(primary))
    shifts,by_level=selection_offsets(pd.concat(primary))
    shifts.to_csv(out/'offset_groups.csv',index=False)
    by_level.to_csv(out/'offset_summary.csv',index=False)
    summary.to_csv(out/'fit_comparison.csv',index=False)
    pd.concat(pred).to_csv(out/'held_out_predictions.csv',index=False)
    agg.to_csv(out/'downstream_effects.csv',index=False)
    print(agg.to_string(index=False))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['analyze','verify'])
    if ap.parse_args().mode=='verify':
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            analysis(path)
            for f in path.iterdir():
                pd.testing.assert_frame_equal(read(f),read(OUT/f.name),check_exact=False,rtol=1e-9,atol=1e-7)
    else:
        analysis(OUT)

if __name__=='__main__':
    main()
