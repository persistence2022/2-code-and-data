from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data'
OUT = ROOT / 'Results'
CFG = json.loads((ROOT / 'Config/protocol.json').read_text(encoding='utf-8'))
MODELS = CFG['models']
FORMULAS = ['Ding2018', 'Hassanein2023', 'Tao2007']
POLICIES = [m + '_' + c for m in MODELS for c in ['additive', 'proportional']] + ['Mechanical_calibrated', 'Mechanical_unfitted']
METRICS = ['adequate_selection', 'insufficient_selection', 'exact_adequate_selection', 'excess_adequate_selection', 'rejected', 'adequate_excess_Tf_mm', 'insufficient_shortfall_fraction', 'selected_shortfall_fraction_unconditional']
DOMAINS = ['all_requests', 'truth_feasible', 'lowest_level_sufficient', 'nontrivial_feasible', 'infeasible']


def read(name):
    return pd.read_csv(DATA / name, float_precision='round_trip')


def write(frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / name, index=False, encoding='utf-8')


def write_metric_definitions():
    definitions={
        'first_level_information':'Measured mean peak capacity at the smallest positive observed jacket thickness.',
        'N0_kN':'Stored interface field for the measured first-level capacity N_b. It is distinct from the fixed force reference N_0 used in the representation analysis.',
        'prediction_at_zero_kN':'Predicted capacity at zero perturbation of the first-level capacity input, not at zero jacket thickness.',
        'anchor_sensitivity':'Derivative of predicted capacity with respect to an additive perturbation of the supplied first-level capacity. Dimensionless.',
        'adequate_selection':'A thickness is selected and its observed mean capacity meets the fixed demand. Denominator: all requests.',
        'exact_adequate_selection':'The selected adequate thickness is the smallest observed thickness meeting the fixed demand. Denominator: all requests.',
        'excess_adequate_selection':'The selected thickness meets the fixed demand and exceeds the smallest observed adequate thickness. Denominator: all requests.',
        'insufficient_selection':'A thickness is selected but its observed mean capacity is below the fixed demand. Denominator: all requests.',
        'rejected':'No candidate thickness is selected. Denominator: all requests.',
        'adequate_excess_Tf_mm':'Selected thickness minus smallest observed adequate thickness, only for adequate selections. Missing when no adequate selection exists.',
        'insufficient_shortfall_fraction':'Demand minus selected observed capacity, divided by demand, only for insufficient selections. Missing when no insufficient selection exists.',
        'selected_shortfall_fraction_unconditional':'For an insufficient selection, (demand minus selected observed capacity)/demand. Zero for adequate selections and rejections. Denominator: all requests. Rejection frequency is reported separately. This quantity is not total decision loss.',
        'source_equal_weighting':'Mean over requests within each group, then groups within each source, then sources. For conditional metrics, groups and sources without applicable observations are omitted at the corresponding averaging level. Each saved aggregate includes its applicable request, group and weighting-unit counts.',
        'conditional_bootstrap':'Each sampled source occurrence averages its sampled applicable groups. Source occurrences with no applicable groups are omitted for that metric. Paired contrasts use draws where both conditional metrics are defined, with the retained draw count reported.',
        'nontrivial_feasible':'The smallest observed jacket thickness is insufficient and at least one observed candidate thickness is adequate for the fixed demand.',
        'fixed_thickness_diagnostics':'Always_lowest and Always_largest are outcome comparators. They are retained in decision tables and omitted from the anchor-sensitive level interface.',
        'interpretation':'All supplied kernel predictions are source omissions. The nine mechanical scalar coefficients exclude the complete evaluated source. The assessment uses the existing physical tests and fixed demand cases.'}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'policy_metric_definitions.json').write_text(json.dumps(definitions,indent=2),encoding='utf-8')


def mechanical_j(row, thickness):
    return 1e-3 * 1.7 * math.pi * (float(row.D) - 2 * float(row.ts)) * thickness * float(row.NativeF)


def prepare_levels():
    db = read('experimental_database.csv')
    groups = read('control_groups.csv')
    base = read('candidate_level_predictions.csv')
    predictions = read('source_and_series_predictions.csv')
    predictions = predictions[predictions.scheme.eq('source')]
    assert len(db) == CFG['database_physical_tests'] and db.UniqueID.is_unique
    assert len(groups) == CFG['control_groups'] and groups.source.nunique() == CFG['control_sources']
    assert groups.specimens.sum() == 92
    original = db.set_index('UniqueID')

    membership = json.loads((DATA / 'source_training_membership.json').read_text(encoding='utf-8'))
    for record in membership:
        source = Path(record['path']).parts[-3].removeprefix('source_')
        train = db.iloc[record['training_indices']]
        test = db.iloc[record['job']['test']]
        assert source not in set(train.SourceGroup)
        assert set(test.SourceGroup) == {source}
        assert set(train.UniqueID).isdisjoint(test.UniqueID)
        assert set(train.UniqueID) | set(test.UniqueID) == set(db.UniqueID)
    assert len(membership) == 44
    for row in base.itertuples(index=False):
        ids = row.ids.split('|')
        observed = original.loc[ids]
        predicted = predictions[(predictions.model == row.model) & predictions.UniqueID.isin(ids)]
        assert len(observed) == row.n == len(predicted)
        assert set(observed.SourceGroup) == {row.source}
        assert (predicted.task == 'source_' + row.source).all()
        assert np.allclose(observed.Tf, row.Tf_mm, rtol=0, atol=1e-12)
        assert np.isclose(observed.NuTest.mean(), row.observed_mean_kN, rtol=0, atol=1e-9)
        assert np.isclose(predicted.predicted_kN.mean(), row.predicted_mean_kN, rtol=0, atol=1e-9)
        if row.n > 1:
            assert np.isclose(observed.NuTest.std(ddof=1), row.observed_sd_kN, rtol=0, atol=1e-9)
    truth = base[base.model == MODELS[0]].copy()
    assert len(truth) == CFG['candidate_levels']
    increments = []
    group_rows = groups.set_index('group')
    for gid, part in truth.groupby('group', sort=True):
        part = part.sort_values('Tf_mm')
        geom = group_rows.loc[gid]
        nom = float(geom.nominal_capacity_kN)
        j = mechanical_j(geom, part.Tf_mm.to_numpy())
        for k in range(len(part)-1):
            a, b = part.iloc[k], part.iloc[k+1]
            gain = b.observed_mean_kN-a.observed_mean_kN
            dj = j[k+1]-j[k]
            increments.append(dict(source=geom.source, group=gid, adjacent_index=k,
                lower_ids=a.ids, upper_ids=b.ids, lower_Tf_mm=a.Tf_mm, upper_Tf_mm=b.Tf_mm,
                observed_gain_kN=gain, mechanical_gain_kN=dj, nominal_capacity_kN=nom,
                normalized_observed_gain=gain/nom, normalized_mechanical_gain=dj/nom))
    inc = pd.DataFrame(increments)
    assert len(inc) == 48 and inc.source.nunique() == 9
    write(inc, 'mechanical_training_increments.csv')
    fits = []
    fit_members = []
    for held in sorted(inc.source.unique()):
        train = inc[inc.source != held].copy()
        s = train.source.nunique()
        ng = train.groupby('source').group.nunique().to_dict()
        ni = train.groupby('group').size().to_dict()
        train['weight'] = [1/s/ng[r.source]/ni[r.group] for r in train.itertuples(index=False)]
        assert np.isclose(train.weight.sum(), 1, rtol=0, atol=1e-14)
        x, y, w = (train[k].to_numpy(float) for k in ['normalized_mechanical_gain', 'normalized_observed_gain', 'weight'])
        numerator = float(np.dot(w*x, y)); denominator = float(np.dot(w*x, x))
        assert denominator > 0
        beta = max(0., numerator/denominator)
        fits.append(dict(held_out_source=held, beta=beta, unconstrained_beta=numerator/denominator,
            weighted_xy=numerator, weighted_xx=denominator, weighted_SSE=float(np.dot(w, (y-beta*x)**2)),
            training_sources=s, training_groups=train.group.nunique(), training_adjacent_gains=len(train),
            training_source_labels='|'.join(sorted(train.source.unique())), complete_test_source_excluded=True))
        train.insert(0, 'held_out_source', held)
        fit_members.append(train)
    fits = pd.DataFrame(fits)
    write(fits, 'mechanical_fit_coefficients.csv')
    write(pd.concat(fit_members, ignore_index=True), 'mechanical_fit_membership.csv')
    beta_map = fits.set_index('held_out_source').beta.to_dict()
    all_levels = []
    for gid, part in truth.groupby('group', sort=True):
        part = part.sort_values('Tf_mm')
        geom = group_rows.loc[gid]
        n0 = float(part.observed_mean_kN.iloc[0])
        j = mechanical_j(geom, part.Tf_mm.to_numpy())
        for policy in POLICIES:
            if policy.startswith('Mechanical'):
                beta = beta_map[geom.source] if policy == 'Mechanical_calibrated' else 1.
                estimate = n0 + beta*(j-j[0]); sensitivity = np.ones(len(part))
            else:
                model, calibration = policy.rsplit('_',1)
                p = base[(base.group == gid) & (base.model == model)].sort_values('Tf_mm').predicted_mean_kN.to_numpy()
                assert len(p) == len(part) and np.all(p > 0)
                sensitivity = p/p[0] if calibration == 'proportional' else np.ones(len(p))
                estimate = n0*sensitivity if calibration == 'proportional' else n0+p-p[0]
            assert abs(estimate[0]-n0) < 1e-9 and sensitivity[0] == 1.
            estimate[0]=n0;sensitivity[0]=1.
            for index, row in enumerate(part.itertuples(index=False)):
                all_levels.append(dict(scope='all', policy=policy, source=row.source, group=gid,
                    level_index=index, Tf_mm=row.Tf_mm, n=row.n, ids=row.ids,
                    observed_mean_kN=row.observed_mean_kN, observed_sd_kN=row.observed_sd_kN,
                    N0_kN=n0, nominal_capacity_kN=row.nominal_capacity_kN,
                    prediction_at_zero_kN=estimate[index], anchor_sensitivity=sensitivity[index]))
    levels = pd.DataFrame(all_levels)
    formula_table = read('classical_capacity_predictions.csv')
    eligibility = read('classical_complete_groups.csv')
    scoped = [levels]
    for formula in FORMULAS:
        pred = formula_table[(formula_table.Formula == formula) & (formula_table.Model == formula)].set_index('UniqueID')
        accepted = []
        for group in groups.itertuples(index=False):
            yes = all(uid in pred.index for uid in group.ids.split('|'))
            old = eligibility[(eligibility.formula == formula) & (eligibility.group == group.group)]
            assert len(old) == 1 and bool(old.eligible.iloc[0]) == yes
            if yes:accepted.append(group.group)
        data = levels[levels.group.isin(accepted)].copy();data['scope'] = formula
        records = []
        for gid, part in truth[truth.group.isin(accepted)].groupby('group', sort=True):
            part = part.sort_values('Tf_mm');n0 = float(part.observed_mean_kN.iloc[0])
            p = np.array([pred.loc[row.ids.split('|'),'Predicted_kN'].mean() for row in part.itertuples(index=False)])
            assert np.all(p > 0)
            for calibration in ['additive','proportional']:
                sensitivity = p/p[0] if calibration == 'proportional' else np.ones(len(p))
                estimate = n0*sensitivity if calibration == 'proportional' else n0+p-p[0]
                estimate[0]=n0;sensitivity[0]=1.
                for index,row in enumerate(part.itertuples(index=False)):
                    records.append(dict(scope=formula, policy=formula+'_'+calibration, source=row.source,
                        group=gid, level_index=index, Tf_mm=row.Tf_mm, n=row.n, ids=row.ids,
                        observed_mean_kN=row.observed_mean_kN, observed_sd_kN=row.observed_sd_kN,
                        N0_kN=n0, nominal_capacity_kN=row.nominal_capacity_kN,
                        prediction_at_zero_kN=estimate[index], anchor_sensitivity=sensitivity[index]))
        scoped.extend([data,pd.DataFrame(records)])
    result = pd.concat(scoped, ignore_index=True).sort_values(['scope','policy','source','group','level_index']).reset_index(drop=True)
    assert not result.duplicated(['scope','policy','group','level_index']).any()
    assert np.isfinite(result.prediction_at_zero_kN).all() and (result.anchor_sensitivity > 0).all()
    assert len(result[result.scope.eq('all')]) == 800
    write(result, 'policy_levels.csv')
    print('POLICY_LEVELS_READY', len(result), flush=True)
    return result


def decisions(levels):
    output=[]
    grid=CFG['demand_grid']
    ratios=np.arange(grid['numerators'][0],grid['numerators'][1]+1,dtype=float)/grid['denominator']
    for (scope,gid), group in levels.groupby(['scope','group'],sort=True):
        first_policy=POLICIES[0]
        truth=group[group.policy==first_policy].sort_values('level_index')
        obs=truth.observed_mean_kN.to_numpy();tf=truth.Tf_mm.to_numpy()
        nom=float(truth.nominal_capacity_kN.iloc[0]);n0=float(obs[0]);source=truth.source.iloc[0]
        for policy in sorted(group.policy.unique())+['Always_lowest','Always_largest']:
            p=group[group.policy==policy].sort_values('level_index').prediction_at_zero_kN.to_numpy()
            for ratio in ratios:
                demand=float(ratio*nom)
                feasible=np.flatnonzero(obs>=demand);oracle=int(feasible[0]) if len(feasible) else -1
                domain='infeasible' if oracle<0 else 'lowest_level_sufficient' if n0>=demand else 'nontrivial_feasible'
                if policy=='Always_lowest':chosen=0
                elif policy=='Always_largest':chosen=len(tf)-1
                else:
                    accept=np.flatnonzero(p>=demand);chosen=int(accept[0]) if len(accept) else -1
                reject=chosen<0;adequate=(not reject) and obs[chosen]>=demand;insufficient=(not reject) and not adequate
                shortfall=max(0.,demand-obs[chosen]) if not reject else 0.
                row=dict(scope=scope,policy=policy,source=source,group=gid,demand_ratio=ratio,demand_kN=demand,
                    nominal_capacity_kN=nom,N0_kN=n0,truth_domain=domain,truth_feasible=oracle>=0,
                    candidate_levels=len(tf),selected_level_index=chosen,oracle_level_index=oracle,
                    selected_Tf_mm=tf[chosen] if not reject else np.nan,oracle_Tf_mm=tf[oracle] if oracle>=0 else np.nan,
                    selected_observed_kN=obs[chosen] if not reject else np.nan,
                    selected_prediction_kN=p[chosen] if (not reject and len(p)) else np.nan,
                    adequate_selection=adequate,exact_adequate_selection=adequate and chosen==oracle,
                    excess_adequate_selection=adequate and chosen!=oracle,insufficient_selection=insufficient,
                    rejected=reject,false_rejection=reject and oracle>=0,correct_rejection=reject and oracle<0,
                    adequate_excess_Tf_mm=tf[chosen]-tf[oracle] if adequate else np.nan,
                    insufficient_shortfall_fraction=shortfall/demand if insufficient else np.nan,
                    insufficient_shortfall_kN=shortfall if insufficient else np.nan,
                    selected_shortfall_kN_unconditional=shortfall,
                    selected_shortfall_fraction_unconditional=shortfall/demand)
                assert sum(row[k] for k in ['exact_adequate_selection','excess_adequate_selection','insufficient_selection','rejected'])==1
                output.append(row)
    result=pd.DataFrame(output)
    main=result[(result.scope=='all')&(result.policy==POLICIES[0])&(result.truth_domain=='nontrivial_feasible')]
    assert len(main)==215 and main.group.nunique()==32 and main.source.nunique()==9
    write(result,'policy_decisions.csv')
    return result


def summarize(cases):
    blocks=[]
    for domain in DOMAINS:
        part=cases if domain=='all_requests' else cases[cases.truth_feasible] if domain=='truth_feasible' else cases[cases.truth_domain==domain]
        part=part.copy();part['evaluation_domain']=domain;blocks.append(part)
    all_cases=pd.concat(blocks,ignore_index=True)
    rows=[]
    for key,part in all_cases.groupby(['scope','policy','evaluation_domain','source','group'],sort=True):
        row=dict(zip(['scope','policy','evaluation_domain','source','group'],key),requests=len(part))
        for metric in METRICS:
            values=pd.to_numeric(part[metric],errors='coerce')
            row[metric]=values.mean();row[metric+'_requests']=int(values.notna().sum())
        rows.append(row)
    groups=pd.DataFrame(rows);write(groups,'policy_group_metrics.csv')
    sources=[]
    for key,part in groups.groupby(['scope','policy','evaluation_domain','source'],sort=True):
        row=dict(zip(['scope','policy','evaluation_domain','source'],key),requests=int(part.requests.sum()),groups=len(part))
        for metric in METRICS:
            row[metric]=part[metric].mean();row[metric+'_groups']=int(part[metric].notna().sum())
            row[metric+'_requests']=int(part[metric+'_requests'].sum())
        sources.append(row)
    sources=pd.DataFrame(sources);write(sources,'policy_source_metrics.csv')
    summary=[]
    for weighting,table in [('source_equal',sources),('group_equal',groups)]:
        for key,part in table.groupby(['scope','policy','evaluation_domain'],sort=True):
            row=dict(zip(['scope','policy','evaluation_domain'],key),weighting=weighting,
                requests=int(part.requests.sum()),groups=int(part.groups.sum()) if weighting=='source_equal' else len(part),sources=part.source.nunique())
            for metric in METRICS:
                row[metric]=part[metric].mean();row[metric+'_weighting_units']=int(part[metric].notna().sum())
                row[metric+'_requests']=int(part[metric+'_requests'].sum())
                row[metric+'_groups']=int(part[metric+'_groups'].sum()) if weighting=='source_equal' else int(part[metric].notna().sum())
            summary.append(row)
    summary=pd.DataFrame(summary);write(summary,'policy_summary.csv')
    return groups,sources,summary


def verify_existing(cases,summary):
    existing=read('existing_all_decisions.csv')
    existing=existing[existing.scenario=='anchored_matched']
    ours=cases[(cases.scope=='all')&cases.policy.isin([m+'_additive' for m in MODELS])].copy()
    ours['policy']=ours.policy.str.removesuffix('_additive')
    paired=ours.merge(existing,on=['policy','source','group','demand_ratio'],suffixes=('_current','_existing'),validate='one_to_one')
    assert len(paired)==32*51*4
    for key in ['demand_kN','selected_level_index','oracle_level_index','truth_domain','adequate_selection','exact_adequate_selection','excess_adequate_selection','insufficient_selection','rejected']:
        assert np.array_equal(paired[key+'_current'],paired[key+'_existing']),key
    common=[m for m in METRICS if m!='selected_shortfall_fraction_unconditional']
    old=read('existing_decision_summary.csv');old=old[old.scenario=='anchored_matched']
    q=summary[(summary.scope=='all')&summary.policy.isin([m+'_additive' for m in MODELS])].copy()
    q['policy']=q.policy.str.removesuffix('_additive')
    z=q.merge(old,on=['policy','evaluation_domain','weighting'],suffixes=('_current','_existing'),validate='one_to_one')
    for key in common:assert np.allclose(z[key+'_current'],z[key+'_existing'],rtol=0,atol=2e-14,equal_nan=True),key
    old=read('existing_classical_summary.csv');old=old[old.scenario=='anchored_matched']
    q=summary[summary.scope!='all'].copy()
    q=q[q.policy.isin([m+'_additive' for m in MODELS+FORMULAS])]
    q['policy']=q.policy.str.removesuffix('_additive');q=q.rename(columns={'scope':'formula_scope'})
    z=q.merge(old,on=['formula_scope','policy','evaluation_domain','weighting'],suffixes=('_current','_existing'),validate='one_to_one')
    for key in common:assert np.allclose(z[key+'_current'],z[key+'_existing'],rtol=0,atol=2e-14,equal_nan=True),key
    print('EXISTING_ADDITIVE_DECISIONS_AND_SUMMARIES_MATCH',len(paired),len(z),flush=True)


def resample(groups,summary):
    intervals=[];contrasts=[];decisions=[]
    for scope in ['all']+FORMULAS:
        table=groups[(groups.scope==scope)&(groups.evaluation_domain=='nontrivial_feasible')]
        sources=sorted(table.source.unique());policies=POLICIES+([] if scope=='all' else [scope+'_additive',scope+'_proportional'])+['Always_lowest','Always_largest']
        gids={s:sorted(table[table.source==s].group.unique()) for s in sources}
        values={}
        for source in sources:
            index=table[table.source==source].set_index(['group','policy'])
            values[source]=np.array([[index.loc[(g,p),METRICS].to_numpy(float) for p in policies] for g in gids[source]])
        rng=np.random.default_rng(CFG['bootstrap']['seed'])
        draws=CFG['bootstrap']['draws'];source_indices=rng.integers(0,len(sources),size=(draws,len(sources)))
        sums=np.zeros((draws,len(policies),len(METRICS)));counts=np.zeros_like(sums,dtype=np.int16)
        for slot in range(len(sources)):
            for si,source in enumerate(sources):
                selected=np.flatnonzero(source_indices[:,slot]==si)
                selected_groups=rng.integers(0,len(gids[source]),size=(len(selected),len(gids[source])))
                vals=values[source][selected_groups]
                valid=np.isfinite(vals);denom=valid.sum(axis=1)
                means=np.divide(np.where(valid,vals,0.).sum(axis=1),denom,out=np.zeros_like(denom,dtype=float),where=denom>0)
                sums[selected]+=means;counts[selected]+=(denom>0)
        boot=np.divide(sums,counts,out=np.full_like(sums,np.nan),where=counts>0)
        np.savez_compressed(OUT/f'comparison_resampling_{scope}.npz',draws=boot,valid_source_occurrences=counts,
            policies=np.array(policies),metrics=np.array(METRICS),sources=np.array(sources))
        points=summary[(summary.scope==scope)&(summary.weighting=='source_equal')&(summary.evaluation_domain=='nontrivial_feasible')].set_index('policy')
        for pi,policy in enumerate(policies):
            for mi,metric in enumerate(METRICS):
                val=boot[:,pi,mi];valid=np.isfinite(val)
                lo,hi=np.quantile(val[valid],[.025,.975]) if valid.any() else (np.nan,np.nan)
                intervals.append(dict(scope=scope,policy=policy,metric=metric,point=points.loc[policy,metric],
                    percentile_2_5=lo,percentile_97_5=hi,valid_draws=int(valid.sum()),draws=draws,
                    requests=int(points.loc[policy,metric+'_requests']),groups=int(points.loc[policy,metric+'_groups']),
                    source_weighting_units=int(points.loc[policy,metric+'_weighting_units'])))
        if scope=='all':
            plans=[('primary',*s.split(' - ')) for s in CFG['primary_contrasts']]
            plans += [('secondary',m+'_proportional',m+'_additive') for m in MODELS]
            plans += [('secondary','Mechanical_calibrated','Mechanical_unfitted')]
        else:plans=[('secondary',scope+'_proportional',scope+'_additive')]
        for role,left,right in plans:
            for mi,metric in enumerate(METRICS):
                delta=boot[:,policies.index(left),mi]-boot[:,policies.index(right),mi]
                valid=np.isfinite(delta);v=delta[valid]
                lo,hi=np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan)
                contrasts.append(dict(scope=scope,role=role,left=left,right=right,metric=metric,
                    point=points.loc[left,metric]-points.loc[right,metric],percentile_2_5=lo,percentile_97_5=hi,
                    valid_draws=len(v),draws=draws,positive_draw_fraction=float((v>0).mean()) if len(v) else np.nan,
                    zero_draw_fraction=float((v==0).mean()) if len(v) else np.nan))
        print('PAIRED_RESAMPLING_COMPLETE',scope,draws,len(sources),flush=True)
    intervals=pd.DataFrame(intervals);contrasts=pd.DataFrame(contrasts)
    write(intervals,'comparison_resampling_intervals.csv');write(contrasts,'comparison_paired_contrasts.csv')
    for key,part in contrasts.groupby(['scope','role','left','right'],sort=True):
        by=part.set_index('metric');a=by.loc['adequate_selection'];b=by.loc['insufficient_selection']
        joint=bool(a.percentile_2_5>0 and b.percentile_97_5<=0)
        decisions.append(dict(zip(['scope','role','left','right'],key),adequate_point=a.point,
            adequate_low=a.percentile_2_5,adequate_high=a.percentile_97_5,insufficient_point=b.point,
            insufficient_low=b.percentile_2_5,insufficient_high=b.percentile_97_5,
            joint_advantage_rule_satisfied=joint))
    write(pd.DataFrame(decisions),'comparison_joint_advantage.csv')
    return contrasts


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['levels','analysis'],default='analysis')
    args=parser.parse_args()
    write_metric_definitions()
    levels=prepare_levels()
    if args.stage=='levels':return
    cases=decisions(levels);groups,sources,summary=summarize(cases)
    verify_existing(cases,summary)
    contrasts=resample(groups,summary)
    print(contrasts[(contrasts.role=='primary')&contrasts.metric.isin(['adequate_selection','insufficient_selection'])].to_string(index=False))


if __name__=='__main__':main()
