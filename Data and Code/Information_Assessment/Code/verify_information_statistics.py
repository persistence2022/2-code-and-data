from pathlib import Path
import argparse,json,time,hashlib,warnings
import numpy as np
import pandas as pd

METRICS=['adequate_selection','insufficient_selection','exact_adequate_selection',
         'excess_adequate_selection','rejected','adequate_excess_Tf_mm',
         'insufficient_shortfall_fraction','selected_shortfall_fraction_unconditional']
DOMAINS=['all_requests','truth_feasible','lowest_level_sufficient','nontrivial_feasible','infeasible']
NAMES=['scope','policy','source','group']

class Audit:
    def __init__(self):self.checks=0;self.maximum=0.
    def equal(self,a,b,label):
        self.checks+=np.size(a);assert np.array_equal(np.asarray(a),np.asarray(b)),label
    def near(self,a,b,label,atol=2e-12):
        a=np.asarray(a,float);b=np.asarray(b,float)
        assert a.shape==b.shape,(label,a.shape,b.shape)
        self.checks+=a.size
        finite=np.isfinite(a)&np.isfinite(b)
        if finite.any():self.maximum=max(self.maximum,float(np.max(np.abs(a[finite]-b[finite]))))
        assert np.allclose(a,b,rtol=2e-12,atol=atol,equal_nan=True),(label,float(np.nanmax(abs(a-b))))

def masked(frame,domain):
    if domain=='all_requests':return frame
    if domain=='truth_feasible':return frame[frame.truth_feasible]
    return frame[frame.truth_domain==domain]

def compute_groups(decisions):
    out=[]
    for domain in DOMAINS:
        f=masked(decisions,domain)
        for key,g in f.groupby(NAMES,sort=True):
            r=dict(zip(NAMES,key),evaluation_domain=domain,requests=len(g))
            for metric in METRICS:
                vals=g[metric].to_numpy(float);v=vals[np.isfinite(vals)]
                r[metric]=sum(v)/len(v) if len(v) else np.nan
                r[metric+'_requests']=len(v)
            out.append(r)
    return pd.DataFrame(out)

def compute_summary(groups,decisions):
    out=[]
    for (scope,policy,domain),g in groups.groupby(['scope','policy','evaluation_domain'],sort=True):
        raw=masked(decisions[(decisions.scope==scope)&(decisions.policy==policy)],domain)
        for weighting in ['difference_equal','group_equal','source_equal']:
            r=dict(scope=scope,policy=policy,evaluation_domain=domain,weighting=weighting,
                   requests=len(raw),groups=g.group.nunique(),sources=g.source.nunique())
            for metric in METRICS:
                if weighting=='difference_equal':values=raw[metric].to_numpy(float)
                elif weighting=='group_equal':values=g[metric].to_numpy(float)
                else:
                    values=np.array([p[metric].dropna().sum()/p[metric].notna().sum() if p[metric].notna().any() else np.nan
                                     for _,p in g.groupby('source',sort=True)])
                finite=values[np.isfinite(values)]
                r[metric]=sum(finite)/len(finite) if len(finite) else np.nan
                r[metric+'_weighting_units']=len(finite)
                r[metric+'_requests']=int(g[metric+'_requests'].sum())
                r[metric+'_groups']=int(g[metric].notna().sum())
            out.append(r)
    return pd.DataFrame(out)

def match_frame(audit,expected,saved,keys,columns,label):
    a=expected.set_index(keys).sort_index();b=saved.set_index(keys).sort_index()
    audit.equal(np.array(a.index.tolist(),dtype=object),np.array(b.index.tolist(),dtype=object),label+' keys')
    for c in columns:audit.near(a[c].to_numpy(float),b[c].to_numpy(float),label+' '+c)

def verify_bootstrap(root,groups,summary,cfg,audit):
    results=root/'Results';intervals=pd.read_csv(results/'comparison_resampling_intervals.csv');contrasts=pd.read_csv(results/'comparison_paired_contrasts.csv')
    stats={};reconstructed={}
    for scope in ['all','Ding2018','Hassanein2023','Tao2007']:
        saved=np.load(results/f'comparison_resampling_{scope}.npz',allow_pickle=False)
        policies=list(saved['policies']);metrics=list(saved['metrics']);audit.equal(metrics,METRICS,'bootstrap metric contract')
        table=groups[(groups.scope==scope)&(groups.evaluation_domain=='nontrivial_feasible')]
        sources=sorted(table.source.unique());audit.equal(sources,list(saved['sources']),'bootstrap sources')
        lookup={}
        for source in sources:
            ids=sorted(table[table.source==source].group.unique())
            index=table[table.source==source].set_index(['group','policy'])
            lookup[source]=np.array([[index.loc[(g,p),METRICS].to_numpy(float) for p in policies] for g in ids])
        rng=np.random.default_rng(cfg['bootstrap']['seed']);draw_count=cfg['bootstrap']['draws']
        source_choice=rng.integers(len(sources),size=(draw_count,len(sources)))
        total=np.zeros((draw_count,len(policies)*len(metrics)));denominator=np.zeros_like(total,dtype=np.int16)
        for slot in range(len(sources)):
            for source_index,source in enumerate(sources):
                selected=np.where(source_choice[:,slot]==source_index)[0];data=lookup[source];n=len(data)
                group_choice=rng.integers(n,size=(len(selected),n))
                frequency=np.zeros((len(selected),n),dtype=np.int16)
                np.add.at(frequency,(np.repeat(np.arange(len(selected)),n),group_choice.ravel()),1)
                flat=data.reshape(n,-1);valid=np.isfinite(flat)
                numerator=frequency@np.nan_to_num(flat,nan=0.);divisor=frequency@valid.astype(np.int16)
                means=np.divide(numerator,divisor,out=np.zeros_like(numerator),where=divisor>0)
                total[selected]+=means;denominator[selected]+=(divisor>0)
        boot=np.divide(total,denominator,out=np.full_like(total,np.nan),where=denominator>0).reshape(draw_count,len(policies),len(metrics))
        audit.near(boot,saved['draws'],'independent frequency-weight bootstrap '+scope)
        audit.equal(denominator.reshape(boot.shape),saved['valid_source_occurrences'],'conditional bootstrap source denominators '+scope)
        point=summary[(summary.scope==scope)&(summary.weighting=='source_equal')&(summary.evaluation_domain=='nontrivial_feasible')].set_index('policy')
        for row in intervals[intervals.scope==scope].itertuples(index=False):
            value=boot[:,policies.index(row.policy),metrics.index(row.metric)];finite=value[np.isfinite(value)]
            ci=np.quantile(finite,[.025,.975]) if len(finite) else [np.nan,np.nan]
            audit.near(np.r_[row.point,row.percentile_2_5,row.percentile_97_5],np.r_[point.loc[row.policy,row.metric],ci],'individual interval '+scope)
            audit.equal(row.valid_draws,len(finite),'individual interval support')
        for row in contrasts[contrasts.scope==scope].itertuples(index=False):
            value=boot[:,policies.index(row.left),metrics.index(row.metric)]-boot[:,policies.index(row.right),metrics.index(row.metric)]
            finite=value[np.isfinite(value)];ci=np.quantile(finite,[.025,.975]) if len(finite) else [np.nan,np.nan]
            audit.near(np.r_[row.point,row.percentile_2_5,row.percentile_97_5],np.r_[point.loc[row.left,row.metric]-point.loc[row.right,row.metric],ci],'paired interval '+scope)
            audit.equal(row.valid_draws,len(finite),'paired interval support')
        stats[scope]={'draws':draw_count,'policies':len(policies),'sources':len(sources),'coordinates':boot.size}
        reconstructed[scope]=(boot,policies)
    joint=pd.read_csv(results/'comparison_joint_advantage.csv')
    for row in joint.itertuples(index=False):
        c=contrasts[(contrasts.scope==row.scope)&(contrasts.left==row.left)&(contrasts.right==row.right)].set_index('metric')
        expected=c.loc['adequate_selection','percentile_2_5']>0 and c.loc['insufficient_selection','percentile_97_5']<=0
        audit.equal(bool(row.joint_advantage_rule_satisfied),bool(expected),'joint directional criterion')
    return stats

def verify_scenarios(root,audit):
    levels=pd.read_csv(root/'Results/policy_levels.csv');routes={}
    for key,g in levels.groupby(['scope','policy','group'],sort=True):routes[key]=g.sort_values('level_index')
    counts={}
    for filename in ['anchor_scenarios.csv','anchor_replicate_scenarios.csv']:
        frame=pd.read_csv(root/'Results'/filename);checked=0
        for key,g in frame.groupby(['scope','policy','group'],sort=True):
            v=routes[key];q=v.prediction_at_zero_kN.to_numpy();s=v.anchor_sensitivity.to_numpy();truth=v.observed_mean_kN.to_numpy();tf=v.Tf_mm.to_numpy();n0=truth[0]
            demand=g.demand_ratio.to_numpy()*v.nominal_capacity_kN.iloc[0];audit.near(g.demand_kN.to_numpy(),demand,'fixed demand grid')
            delta=g.delta_kN.to_numpy();audit.near(g.supplied_anchor_kN.to_numpy(),n0+delta,'supplied anchor input')
            p=q[:,None]+s[:,None]*delta;ok=p>=demand
            choice=np.where(ok.any(axis=0),ok.argmax(axis=0),-1)
            sufficient=truth[:,None]>=demand;oracle=np.where(sufficient.any(axis=0),sufficient.argmax(axis=0),-1)
            selected_truth=np.where(choice>=0,truth[np.maximum(choice,0)],np.nan)
            good=(choice>=0)&(selected_truth>=demand);bad=(choice>=0)&~good;reject=choice<0
            expected={
                'selected_level_index':choice,'oracle_level_index':oracle,
                'adequate_selection':good,'exact_adequate_selection':good&(choice==oracle),
                'excess_adequate_selection':good&(choice!=oracle),'insufficient_selection':bad,'rejected':reject,
                'selected_observed_kN':selected_truth,'selected_Tf_mm':np.where(choice>=0,tf[np.maximum(choice,0)],np.nan),
                'selected_prediction_kN':np.where(choice>=0,p[np.maximum(choice,0),np.arange(len(g))],np.nan),
                'adequate_excess_Tf_mm':np.where(good,tf[np.maximum(choice,0)]-tf[np.maximum(oracle,0)],np.nan),
                'insufficient_shortfall_fraction':np.where(bad,(demand-selected_truth)/demand,np.nan),
                'selected_shortfall_fraction_unconditional':np.where(bad,(demand-selected_truth)/demand,0.)}
            for name,values in expected.items():audit.near(g[name].to_numpy(float),values,'independent scenario '+filename+' '+name)
            domain=np.where(oracle<0,'infeasible',np.where(truth[0]>=demand,'lowest_level_sufficient','nontrivial_feasible'))
            audit.equal(g.truth_domain.to_numpy(),domain,'scenario truth strata');checked+=len(g)
        counts[filename]=checked
    return counts

def verify_interval_completeness(root,audit):
    result=root/'Results'
    intervals=pd.read_csv(result/'anchor_choice_intervals.csv')
    adequate=pd.read_csv(result/'anchor_adequate_intervals.csv')
    stability=pd.read_csv(result/'anchor_stability.csv')
    keys=['scope','policy','source','group','demand_ratio']
    adequate_groups={k:g.sort_values('component_index') for k,g in adequate.groupby(keys,sort=False)}
    stable=stability.set_index(keys);expected_requests=[]
    for key,g in intervals.groupby(keys,sort=False):
        g=g.sort_values('lower_delta_kN');lo=g.lower_delta_kN.to_numpy();hi=g.upper_delta_kN.to_numpy();n0=float(g.N0_kN.iloc[0])
        audit.near(lo[:1],[-n0],'interval domain begins at strictly positive anchor boundary')
        audit.equal(np.isposinf(hi[-1]),True,'interval domain is unbounded above')
        audit.near(hi[:-1],lo[1:],'complete interval partition without gaps or overlaps',atol=0.)
        audit.equal(g.lower_closed.to_numpy(),np.arange(len(g))>0,'strict positive-anchor lower bound')
        audit.equal(g.upper_closed.to_numpy(),np.zeros(len(g),bool),'upper endpoints excluded')
        inside=(lo<=0)&(hi>0);audit.equal(inside.sum(),1,'unique zero-error interval')
        b=g.iloc[int(np.flatnonzero(inside)[0])];row=stable.loc[key]
        audit.near([row.stable_lower_delta_kN,row.stable_upper_delta_kN],[b.lower_delta_kN,b.upper_delta_kN],'choice stability interval')
        audit.equal([row.baseline_selected_level_index,row.baseline_outcome],[b.selected_level_index,b.outcome],'choice stability baseline')
        good=g.outcome.isin(['exact_adequate','excess_adequate']).to_numpy();components=[]
        start=None
        for k in range(len(g)+1):
            if k<len(g) and good[k]:
                if start is None:start=k
            elif start is not None:
                components.append((lo[start],hi[k-1],bool(g.lower_closed.iloc[start]),False,'|'.join(map(str,g.selected_level_index.iloc[start:k].tolist()))));start=None
        saved=adequate_groups.get(key)
        audit.equal(0 if saved is None else len(saved),len(components),'all adequate components, including disconnected sets')
        if saved is not None:
            audit.near(saved[['lower_delta_kN','upper_delta_kN']].to_numpy(),np.array([x[:2] for x in components]),'adequate component boundaries')
            audit.equal(saved.selected_levels.astype(str).to_numpy(),np.array([x[4] for x in components]),'adequate component level membership')
        audit.equal(row.adequate_components,len(components),'reported adequate component count')
        for label,allowed in [('insufficient',{'insufficient'}),('rejected',{'rejected'}),('insufficient_or_rejected',{'insufficient','rejected'})]:
            for direction in ['negative','positive']:
                candidates=[]
                for k,state in enumerate(g.outcome):
                    if state not in allowed:continue
                    if lo[k]<=0<hi[k]:candidates.append((0.,True))
                    elif direction=='positive' and lo[k]>=0:candidates.append((lo[k],bool(g.lower_closed.iloc[k])))
                    elif direction=='negative' and hi[k]<=0:candidates.append((hi[k],False))
                expected=min(candidates,key=lambda x:abs(x[0])) if candidates else (np.nan,False)
                prefix=direction+'_'+label+'_'
                audit.equal(bool(row[prefix+'exists']),bool(candidates),'nearest event existence')
                audit.near([row[prefix+'delta_kN'],row[prefix+'r']],[expected[0],expected[0]/n0],'nearest event location')
                audit.equal(bool(row[prefix+'boundary_attained']),expected[1],'nearest event endpoint attainment')
        expected_requests.append(dict(zip(keys,key),truth_domain=str(row.truth_domain),n0=n0,stable_lo=lo[inside][0],stable_hi=hi[inside][0],adequate_components=components,baseline_adequate=bool(good[inside][0])))
    sym=pd.read_csv(result/'anchor_symmetric_stability_group.csv');radii=sorted(sym.radius.unique());expected=[]
    for row in expected_requests:
        for radius in radii:
            left=-row['n0']*radius;right=row['n0']*radius
            robust=any((left>c[0] or (left==c[0] and c[2])) and right<c[1] for c in row['adequate_components'])
            expected.append({k:row[k] for k in keys+['truth_domain']}|dict(radius=radius,stable_choice_fraction=float(left>=row['stable_lo'] and right<row['stable_hi']),robust_adequate_fraction=float(robust),baseline_adequate_fraction=float(row['baseline_adequate'])))
    request=pd.DataFrame(expected);stats=[]
    for domain in ['all','lowest_level_sufficient','nontrivial_feasible','infeasible']:
        part=request if domain=='all' else request[request.truth_domain!='infeasible'] if domain=='truth_feasible' else request[request.truth_domain==domain]
        for key,g in part.groupby(['scope','policy','source','group','radius'],sort=True):
            stats.append(dict(zip(['scope','policy','source','group','radius'],key),truth_domain=domain,requests=len(g),**{m:float(g[m].mean()) for m in ['stable_choice_fraction','robust_adequate_fraction','baseline_adequate_fraction']}))
    columns=['requests','stable_choice_fraction','robust_adequate_fraction','baseline_adequate_fraction']
    match_frame(audit,pd.DataFrame(stats),sym,['scope','policy','source','group','radius','truth_domain'],columns,'symmetric robust intervals')
    return {'request_partitions':len(expected_requests),'choice_intervals':len(intervals),'adequate_components':len(adequate),'symmetric_request_radius_cases':len(request),'symmetric_group_rows':len(sym)}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--study-root',type=Path,default=Path(__file__).resolve().parent.parent);parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args();root=args.study_root;out=args.output_dir or root.parent/'evidence';out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();audit=Audit();cfg=json.loads((root/'Config/protocol.json').read_text(encoding='utf8'))
    d=pd.read_csv(root/'Results/policy_decisions.csv');g=compute_groups(d)
    expected_summary=compute_summary(g,d);saved_summary=pd.read_csv(root/'Results/policy_summary.csv')

    expected_summary['weighting']=expected_summary.weighting.replace({'difference_equal':'request_equal'})
    saved_weights=set(saved_summary.weighting)
    if 'request_equal' not in saved_weights:expected_summary=expected_summary[expected_summary.weighting.isin(saved_weights)]
    groups_saved=pd.read_csv(root/'Results/policy_group_metrics.csv')
    match_frame(audit,g,groups_saved,NAMES+['evaluation_domain'],['requests']+METRICS+[m+'_requests' for m in METRICS],'group statistics')
    cols=['requests','groups','sources']+METRICS+[m+s for m in METRICS for s in ['_weighting_units','_requests','_groups']]
    match_frame(audit,expected_summary,saved_summary,['scope','policy','evaluation_domain','weighting'],cols,'hierarchical policy summary')
    bootstrap=verify_bootstrap(root,g,expected_summary,cfg,audit)
    scenarios=verify_scenarios(root,audit)
    exact=verify_interval_completeness(root,audit)
    report={'status':'PASS','checks':int(audit.checks),'maximum_absolute_difference':audit.maximum,'bootstrap':bootstrap,'anchor_scenario_rows':scenarios,'exact_interval_outputs':exact,'independent_method':'Original verified case outcomes aggregated separately; hierarchical bootstrap reconstructed with group-frequency matrix products. Every saved anchor-error scenario predicted directly from affine policy inputs. Verified choice intervals independently checked for complete domain partition, all adequate components, nearest events and symmetric robustness. No production module imported.','elapsed_seconds':time.perf_counter()-start}
    (out/'independent_statistics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
