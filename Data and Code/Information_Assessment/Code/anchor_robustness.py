from pathlib import Path
import argparse
import csv
import json
import math
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
METRICS = ['adequate_selection', 'exact_adequate_selection',
           'excess_adequate_selection', 'insufficient_selection', 'rejected',
           'selection_changed', 'adequate_excess_Tf_mm',
           'insufficient_shortfall_fraction', 'selected_shortfall_fraction_unconditional']
CONDITIONS = {'adequate_excess_Tf_mm': 'adequate_count',
              'insufficient_shortfall_fraction': 'insufficient_count'}


class Rows:
    def __init__(self, path):
        self.path = path
        self.handle = None
        self.writer = None

    def write(self, row):
        if self.handle is None:
            self.handle = self.path.open('w', encoding='utf-8', newline='')
            self.writer = csv.DictWriter(self.handle, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)

    def close(self):
        if self.handle is not None:
            self.handle.close()


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def truth_definition(observed, demand):
    feasible = np.flatnonzero(observed >= demand)
    oracle = int(feasible[0]) if len(feasible) else -1
    domain = ('infeasible' if oracle < 0 else
              'lowest_level_sufficient' if observed[0] >= demand else
              'nontrivial_feasible')
    return oracle, domain


def selected_index(q, demand):
    indices = np.flatnonzero(q >= demand)
    return int(indices[0]) if len(indices) else -1


def outcome_at(j, observed, demand, oracle):
    if j < 0:
        return 'rejected'
    if observed[j] < demand:
        return 'insufficient'
    return 'exact_adequate' if j == oracle else 'excess_adequate'


def intervals(q, sensitivity, observed, thickness, demand, n0):
    thresholds = (demand - q) / sensitivity
    oracle, domain = truth_definition(observed, demand)
    out = []
    earlier_minimum = math.inf
    for j, threshold in enumerate(thresholds):
        low, high = max(float(threshold), -n0), earlier_minimum
        if low < high:
            out.append(dict(lower_delta_kN=low, upper_delta_kN=high,
                            lower_closed=low > -n0, upper_closed=False,
                            selected_level_index=j, selected_Tf_mm=thickness[j],
                            outcome=outcome_at(j, observed, demand, oracle)))
        earlier_minimum = min(earlier_minimum, float(threshold))
    if earlier_minimum > -n0:
        out.append(dict(lower_delta_kN=-n0, upper_delta_kN=earlier_minimum,
                        lower_closed=False, upper_closed=False,
                        selected_level_index=-1, selected_Tf_mm=math.nan,
                        outcome='rejected'))
    out.sort(key=lambda z: z['lower_delta_kN'])
    assert out[0]['lower_delta_kN'] == -n0
    assert out[-1]['upper_delta_kN'] == math.inf
    for left, right in zip(out, out[1:]):
        assert left['upper_delta_kN'] == right['lower_delta_kN']
        assert right['lower_closed']
    return thresholds, out, oracle, domain


def contains(interval, delta):
    low, high = interval['lower_delta_kN'], interval['upper_delta_kN']
    return (delta > low or (delta == low and interval['lower_closed'])) and delta < high


def sufficient_components(parts):
    out = []
    for x in parts:
        if x['outcome'] not in ['exact_adequate', 'excess_adequate']:
            continue
        if out and out[-1]['upper_delta_kN'] == x['lower_delta_kN']:
            out[-1]['upper_delta_kN'] = x['upper_delta_kN']
            out[-1]['upper_closed'] = x['upper_closed']
            out[-1]['selected_levels'] += '|' + str(x['selected_level_index'])
        else:
            out.append({k: x[k] for k in ['lower_delta_kN', 'upper_delta_kN',
                                        'lower_closed', 'upper_closed']})
            out[-1]['selected_levels'] = str(x['selected_level_index'])
    return out


def nearest_event(parts, labels, direction):
    candidates = []
    for x in parts:
        if x['outcome'] not in labels:
            continue
        low, high = x['lower_delta_kN'], x['upper_delta_kN']
        if contains(x, 0.0):
            candidates.append((0.0, True))
        elif direction == 'positive' and high > 0 and low >= 0:
            candidates.append((low, x['lower_closed']))
        elif direction == 'negative' and low < 0 and high <= 0:
            candidates.append((high, x['upper_closed']))
    if not candidates:
        return math.nan, False, False
    value, attained = min(candidates, key=lambda z: abs(z[0]))
    return value, attained, True


def evaluate(q0, sensitivity, observed, thickness, demands, ratios, n0, r, base_selection):
    q = q0 + sensitivity * (n0 * r)
    result = []
    for k, (demand, ratio) in enumerate(zip(demands, ratios)):
        oracle, domain = truth_definition(observed, demand)
        j = selected_index(q, demand)
        outcome = outcome_at(j, observed, demand, oracle)
        adequate = outcome in ['exact_adequate', 'excess_adequate']
        insufficient = outcome == 'insufficient'
        deficit = (demand - observed[j]) / demand if insufficient else 0.0
        result.append(dict(demand_ratio=ratio, demand_kN=demand, r=r,
                           delta_kN=n0*r, supplied_anchor_kN=n0*(1+r),
                           truth_domain=domain, oracle_level_index=oracle,
                           oracle_Tf_mm=thickness[oracle] if oracle >= 0 else math.nan,
                           selected_level_index=j,
                           selected_Tf_mm=thickness[j] if j >= 0 else math.nan,
                           selected_prediction_kN=q[j] if j >= 0 else math.nan,
                           selected_observed_kN=observed[j] if j >= 0 else math.nan,
                           outcome=outcome, adequate_selection=float(adequate),
                           exact_adequate_selection=float(outcome == 'exact_adequate'),
                           excess_adequate_selection=float(outcome == 'excess_adequate'),
                           insufficient_selection=float(insufficient),
                           rejected=float(j < 0),
                           selection_changed=float(j != base_selection[k]),
                           adequate_excess_Tf_mm=thickness[j]-thickness[oracle] if adequate else math.nan,
                           insufficient_shortfall_fraction=deficit if insufficient else math.nan,
                           selected_shortfall_fraction_unconditional=deficit))
    return pd.DataFrame(result)


def summarize_group(frame, metadata):
    rows = []
    for domain in ['all', 'lowest_level_sufficient', 'nontrivial_feasible', 'infeasible']:
        d = frame if domain == 'all' else frame[frame.truth_domain == domain]
        if len(d) == 0:
            continue
        row = dict(metadata, truth_domain=domain, requests=len(d),
                   adequate_count=int(d.adequate_selection.sum()),
                   insufficient_count=int(d.insufficient_selection.sum()))
        row.update({m: float(d[m].mean()) for m in METRICS})
        rows.append(row)
    return rows


def aggregate(groups, dimensions, stem, out):
    sources = []
    for key, g in groups.groupby(dimensions + ['source'], sort=True, dropna=False):
        row = dict(zip(dimensions + ['source'], key))
        row.update(requests=int(g.requests.sum()), groups=g.group.nunique(),
                   adequate_count=int(g.adequate_count.sum()),
                   insufficient_count=int(g.insufficient_count.sum()))
        row.update({m: float(g[m].mean()) for m in METRICS})
        for metric, count in CONDITIONS.items():
            row[metric+'_groups'] = int((g[count] > 0).sum())
        sources.append(row)
    sources = pd.DataFrame(sources)
    totals = []
    for key, g in groups.groupby(dimensions, sort=True, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        base = dict(zip(dimensions, key))
        select = np.ones(len(sources), dtype=bool)
        for k, v in base.items():
            select &= sources[k].eq(v).to_numpy()
        s = sources[select]
        for weighting, frame in [('source_equal', s), ('group_equal', g), ('request_equal', g)]:
            row = dict(base, weighting=weighting, requests=int(g.requests.sum()),
                       groups=g.group.nunique(), sources=g.source.nunique(),
                       adequate_count=int(g.adequate_count.sum()),
                       insufficient_count=int(g.insufficient_count.sum()))
            for metric in METRICS:
                if weighting != 'request_equal':
                    row[metric] = float(frame[metric].mean())
                else:
                    weight = frame[CONDITIONS.get(metric, 'requests')].to_numpy(float)
                    good = np.isfinite(frame[metric].to_numpy(float)) & (weight > 0)
                    row[metric] = float(np.average(frame[metric].to_numpy(float)[good], weights=weight[good])) if good.any() else math.nan
            for metric, count in CONDITIONS.items():
                contributing = g[g[count] > 0]
                row[metric+'_requests'] = int(contributing[count].sum())
                row[metric+'_groups'] = contributing.group.nunique()
                row[metric+'_sources'] = contributing.source.nunique()
            totals.append(row)
    groups.to_csv(out / (stem+'_group_summary.csv'), index=False)
    sources.to_csv(out / (stem+'_source_summary.csv'), index=False)
    pd.DataFrame(totals).to_csv(out / (stem+'_summary.csv'), index=False)


def self_test():
    observed = np.array([100., 90., 120.])
    thickness = np.array([1., 2., 3.])
    for q in [np.array([100., 90., 120.]), np.array([100., 160., 120.]), np.array([50., 40., 30.])]:
        for sensitivity in [np.ones(3), np.array([1., 0.6, 2.])]:
            for demand in [50., 90., 100., 105., 120., 150.]:
                thresholds, parts, _, _ = intervals(q, sensitivity, observed, thickness, demand, 100.)
                probes = [-99.999, -50., 0., 50., 500.]
                for b in thresholds:
                    probes.extend([float(b), float(b)-1e-7, float(b)+1e-7])
                for delta in probes:
                    if delta <= -100.:
                        continue
                    found = [x for x in parts if contains(x, delta)]
                    assert len(found) == 1
                    j = selected_index(q+sensitivity*delta, demand)
                    assert found[0]['selected_level_index'] == j
    q=np.array([100.,160.,120.]);s=np.ones(3)
    _,parts,_,_=intervals(q,s,observed,thickness,95.,100.)
    assert len(sufficient_components(parts))==1
    q=np.array([100.,110.,120.])
    _,parts,_,_=intervals(q,s,observed,thickness,95.,100.)
    assert len(sufficient_components(parts))==2
    _,parts,_,_=intervals(np.array([100.,200.]),np.ones(2),np.array([100.,200.]),np.array([1.,2.]),100.,100.)
    assert parts[0]['lower_delta_kN']==-100. and not parts[0]['lower_closed']
    print('Synthetic interval, exact-threshold, nonmonotonic-truth and positive-anchor checks passed.')


def symmetric_stability():
    out=STUDY/'Results'
    table=read(out/'anchor_stability.csv')
    adequate=read(out/'anchor_adequate_intervals.csv')
    keys=['scope','policy','source','group','demand_ratio']
    ok=((adequate.lower_r<0)|((adequate.lower_r==0)&adequate.lower_closed))&(adequate.upper_r>0)
    a=adequate.loc[ok,keys+['lower_r','upper_r','lower_closed']].rename(columns={'lower_r':'adequate_lower_r','upper_r':'adequate_upper_r','lower_closed':'adequate_lower_closed'})
    assert not a.duplicated(keys).any()
    table=table.merge(a,on=keys,how='left',validate='one_to_one')
    grouped=[]
    for radius in np.arange(21,dtype=float)*0.005:
        low=table.stable_lower_r.to_numpy();high=table.stable_upper_r.to_numpy()
        stable=((-radius>low)|((-radius==low)&table.stable_lower_closed.to_numpy()))&(radius<high)
        al=table.adequate_lower_r.to_numpy();au=table.adequate_upper_r.to_numpy()
        acl=table.adequate_lower_closed.fillna(False).to_numpy(bool)
        robust=((-radius>al)|((-radius==al)&acl))&(radius<au)
        t=table[keys+['truth_domain']].copy();t['stable_choice_fraction']=stable.astype(float)
        t['robust_adequate_fraction']=robust.astype(float)
        t['baseline_adequate_fraction']=table.baseline_outcome.isin(['exact_adequate','excess_adequate']).astype(float)
        allrows=t.copy();allrows['truth_domain']='all';t=pd.concat([t,allrows],ignore_index=True)
        g=t.groupby(['scope','policy','source','group','truth_domain'],sort=True).agg(requests=('demand_ratio','size'),stable_choice_fraction=('stable_choice_fraction','mean'),robust_adequate_fraction=('robust_adequate_fraction','mean'),baseline_adequate_fraction=('baseline_adequate_fraction','mean')).reset_index()
        g['radius']=radius;grouped.append(g)
    groups=pd.concat(grouped,ignore_index=True)
    dims=['scope','policy','truth_domain','radius'];metrics=['stable_choice_fraction','robust_adequate_fraction','baseline_adequate_fraction']
    source=groups.groupby(dims+['source'],sort=True).agg(requests=('requests','sum'),groups=('group','nunique'),**{m:(m,'mean') for m in metrics}).reset_index()
    totals=[]
    for weighting,frame in [('source_equal',source),('group_equal',groups)]:
        summary=frame.groupby(dims,sort=True).agg(**{m:(m,'mean') for m in metrics}).reset_index()
        counts=groups.groupby(dims,sort=True).agg(requests=('requests','sum'),groups=('group','nunique'),sources=('source','nunique')).reset_index()
        summary=summary.merge(counts,on=dims,validate='one_to_one');summary['weighting']=weighting;totals.append(summary)
    groups.to_csv(out/'anchor_symmetric_stability_group.csv',index=False)
    source.to_csv(out/'anchor_symmetric_stability_source.csv',index=False)
    pd.concat(totals,ignore_index=True).to_csv(out/'anchor_symmetric_stability_summary.csv',index=False)


def run(scopes):
    config = json.loads((STUDY/'Config/protocol.json').read_text(encoding='utf-8'))
    out = STUDY/'Results';out.mkdir(exist_ok=True)
    levels = read(out/'policy_levels.csv')
    if scopes:
        levels = levels[levels.scope.isin(scopes)].copy()
    assert len(levels) and not levels.duplicated(['scope','policy','group','level_index']).any()
    assert np.isfinite(levels.anchor_sensitivity).all() and (levels.anchor_sensitivity>0).all()
    database = read(STUDY/'Data/experimental_database.csv').set_index('UniqueID')
    lo, hi = config['demand_grid']['numerators']
    ratios = np.arange(lo, hi+1, dtype=float)/config['demand_grid']['denominator']
    scenario_r = config['anchor_error']['saved_request_scenarios']
    low, high = config['anchor_error']['curve_grid_bounds']
    step = config['anchor_error']['curve_grid_step']
    curve_r = np.arange(round(low/step),round(high/step)+1,dtype=float)*step
    writers = {name:Rows(out/(name+'.csv')) for name in ['anchor_breakpoints','anchor_choice_intervals',
                'anchor_adequate_intervals','anchor_stability','anchor_scenarios','anchor_replicate_scenarios']}
    scenario_groups=[];curve_groups=[];replicate_groups=[];replicate_means=[]
    primary_keys=set()
    try:
        for (scope,policy,source,group), g in levels.groupby(['scope','policy','source','group'],sort=True):
            g=g.sort_values('level_index');assert list(g.level_index)==list(range(len(g)))
            q=g.prediction_at_zero_kN.to_numpy(float);s=g.anchor_sensitivity.to_numpy(float)
            observed=g.observed_mean_kN.to_numpy(float);thickness=g.Tf_mm.to_numpy(float)
            n0=float(g.N0_kN.iloc[0]);nominal=float(g.nominal_capacity_kN.iloc[0])
            assert np.all(np.diff(thickness)>0) and observed[0]==n0 and q[0]==n0 and s[0]==1.
            demands=ratios*nominal;base=np.array([selected_index(q,d) for d in demands])
            meta=dict(scope=scope,policy=policy,source=source,group=group,N0_kN=n0,nominal_capacity_kN=nominal)
            for k,(demand,ratio) in enumerate(zip(demands,ratios)):
                thresholds,parts,oracle,domain=intervals(q,s,observed,thickness,demand,n0)
                context=dict(meta,demand_ratio=ratio,demand_kN=demand,truth_domain=domain,
                             oracle_level_index=oracle,oracle_Tf_mm=thickness[oracle] if oracle>=0 else math.nan)
                if scope=='all' and domain=='nontrivial_feasible':primary_keys.add((group,ratio))
                for j,b in enumerate(thresholds):
                    writers['anchor_breakpoints'].write(dict(context,level_index=j,Tf_mm=thickness[j],q0_kN=q[j],sensitivity=s[j],threshold_delta_kN=b,threshold_r=b/n0,active_choice_interval=any(x['selected_level_index']==j for x in parts)))
                for i,x in enumerate(parts):
                    writers['anchor_choice_intervals'].write(dict(context,interval_index=i,**x,lower_r=x['lower_delta_kN']/n0,upper_r=x['upper_delta_kN']/n0))
                adequate=sufficient_components(parts)
                for i,x in enumerate(adequate):
                    writers['anchor_adequate_intervals'].write(dict(context,component_index=i,**x,lower_r=x['lower_delta_kN']/n0,upper_r=x['upper_delta_kN']/n0))
                current=next(x for x in parts if contains(x,0.))
                assert current['selected_level_index']==base[k]
                row=dict(context,baseline_selected_level_index=base[k],baseline_outcome=current['outcome'],
                         stable_lower_delta_kN=current['lower_delta_kN'],stable_upper_delta_kN=current['upper_delta_kN'],
                         stable_lower_r=current['lower_delta_kN']/n0,stable_upper_r=current['upper_delta_kN']/n0,
                         stable_lower_closed=current['lower_closed'],stable_upper_closed=current['upper_closed'],
                         adequate_components=len(adequate))
                for event,labels in [('insufficient',{'insufficient'}),('rejected',{'rejected'}),('insufficient_or_rejected',{'insufficient','rejected'})]:
                    for direction in ['negative','positive']:
                        delta,attained,exists=nearest_event(parts,labels,direction)
                        prefix=direction+'_'+event
                        row[prefix+'_exists']=exists;row[prefix+'_delta_kN']=delta
                        row[prefix+'_r']=delta/n0;row[prefix+'_boundary_attained']=attained
                writers['anchor_stability'].write(row)
            for r in scenario_r:
                frame=evaluate(q,s,observed,thickness,demands,ratios,n0,r,base)
                for row in frame.to_dict('records'):writers['anchor_scenarios'].write(dict(meta,**row))
                scenario_groups.extend(summarize_group(frame,dict(meta,r=r)))
            for r in curve_r:
                frame=evaluate(q,s,observed,thickness,demands,ratios,n0,r,base)
                curve_groups.extend(summarize_group(frame,dict(meta,r=r)))
            first=g.iloc[0];ids=first.ids.split('|')
            if len(ids)>1:
                assert len(ids)==int(first.n)
                assert source in ['Ostrowski2020','DengLi']
                values=database.loc[ids,'NuTest'].to_numpy(float)
                assert math.isclose(float(values.mean()),n0,rel_tol=0,abs_tol=1e-9)
                group_frames=[]
                for uid,a in zip(ids,values):
                    r=(float(a)-n0)/n0
                    frame=evaluate(q,s,observed,thickness,demands,ratios,n0,r,base)
                    repmeta=dict(meta,anchor_id=uid,anchor_actual_kN=a,first_level_replicates=len(ids))
                    for row in frame.to_dict('records'):writers['anchor_replicate_scenarios'].write(dict(repmeta,**row))
                    replicate_groups.extend(summarize_group(frame,dict(repmeta,r=r)))
                    group_frames.append(frame)
                pooled=pd.concat(group_frames,ignore_index=True)
                replicate_means.extend(summarize_group(pooled,dict(meta,first_level_replicates=len(ids))))
    finally:
        for writer in writers.values():writer.close()
    if not scopes or 'all' in scopes:
        assert len(primary_keys)==config['nontrivial_feasible_demands']
    dims=['scope','policy','r','truth_domain']
    aggregate(pd.DataFrame(scenario_groups),dims,'anchor_scenario',out)
    aggregate(pd.DataFrame(curve_groups),dims,'anchor_curve',out)
    pd.DataFrame(replicate_groups).to_csv(out/'anchor_replicate_individual_summary.csv',index=False)
    aggregate(pd.DataFrame(replicate_means),['scope','policy','truth_domain'],'anchor_replicate',out)
    symmetric_stability()
    print('Anchor sensitivity results written for',levels.scope.nunique(),'scopes and',levels.policy.nunique(),'policy labels.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--summarize-stability',action='store_true')
    parser.add_argument('--scope',nargs='*')
    args=parser.parse_args()
    if args.self_test:self_test()
    elif args.summarize_stability:symmetric_stability()
    else:run(args.scope)
