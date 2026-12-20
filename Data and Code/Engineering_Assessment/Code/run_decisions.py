from pathlib import Path
import hashlib
import json
import math
import platform
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE
CONFIG = json.loads((HERE / 'Config/decision_config.json').read_text(encoding='utf-8'))
OUT = HERE / 'Results/Primary'
OUT.mkdir(parents=True, exist_ok=True)
MODEL_NAMES = CONFIG['models'] + CONFIG['diagnostic_policies']


def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip')


def prepare_levels():
    database = read_csv(PROJECT / CONFIG['database_relative_to_project'])
    predictions = read_csv(PROJECT / CONFIG['predictions_relative_to_project'])
    predictions = predictions[predictions.scheme == 'source'].copy()
    assert database.UniqueID.is_unique
    for model in CONFIG['models']:
        p = predictions[predictions.model == model]
        assert p.UniqueID.is_unique and set(p.UniqueID) == set(database.UniqueID)
        q = p.merge(database[['UniqueID', 'SourceGroup', 'NuTest']], on='UniqueID', suffixes=('_prediction', '_data'))
        assert (q.SourceGroup_prediction == q.SourceGroup_data).all()
        assert np.allclose(q.NuTest_prediction, q.NuTest_data, rtol=0, atol=1e-10)
        assert (q.task == 'source_' + q.SourceGroup_prediction).all()
    rows = []
    groups = []
    for num, (key, group) in enumerate(database.groupby(CONFIG['grouping_fields'], sort=True, dropna=False)):
        positive = group[group.Tf > 0]
        if positive.Tf.nunique() < 2:
            continue
        gid = 'control_' + str(num + 1)
        descriptors = dict(zip(CONFIG['grouping_fields'], key))
        D, ts = descriptors['D'], descriptors['ts']
        ac = math.pi * (D - 2 * ts) ** 2 / 4
        ass = math.pi * (D * D - (D - 2 * ts) ** 2) / 4
        nnom = (ac * descriptors['NativeFC'] + ass * descriptors['fy']) / 1000
        groups.append(dict(group=gid, source=key[0], **{k: v for k, v in descriptors.items() if k != 'SourceGroup'}, specimens=len(positive), levels=positive.Tf.nunique(), Ac_mm2=ac, As_mm2=ass, nominal_capacity_kN=nnom, ids='|'.join(positive.UniqueID)))
        for thickness, level in positive.groupby('Tf', sort=True):
            for model in CONFIG['models']:
                p = predictions[(predictions.model == model) & predictions.UniqueID.isin(level.UniqueID)]
                assert len(p) == len(level)
                rows.append(dict(group=gid, source=key[0], FRPType=key[1], Tf_mm=thickness, n=len(level), ids='|'.join(level.UniqueID), observed_mean_kN=level.NuTest.mean(), observed_sd_kN=level.NuTest.std(ddof=1), predicted_mean_kN=p.predicted_kN.mean(), model=model, nominal_capacity_kN=nnom))
    group_table = pd.DataFrame(groups)
    levels = pd.DataFrame(rows)
    assert len(group_table) == CONFIG['expected_groups']
    assert group_table.source.nunique() == CONFIG['expected_sources']
    assert group_table.specimens.sum() == CONFIG['expected_contributing_specimens']
    group_table.to_csv(OUT / 'control_groups.csv', index=False)
    levels.to_csv(OUT / 'candidate_level_predictions.csv', index=False)
    return levels, group_table


def evaluate(levels, scenarios=None):
    if scenarios is None:
        scenarios = [
            ('descriptor_only', CONFIG['primary_ratio_numerators'], CONFIG['primary_ratio_denominator'], False, False),
            ('known_first_level', CONFIG['anchored_ratio_numerators'], CONFIG['anchored_ratio_denominator'], True, True),
        ]
    rows = []
    for (group, source), all_levels in levels.groupby(['group', 'source'], sort=True):
        truth = all_levels[all_levels.model == CONFIG['models'][0]].sort_values('Tf_mm')
        thickness = truth.Tf_mm.to_numpy()
        observed = truth.observed_mean_kN.to_numpy()
        nnom = float(truth.nominal_capacity_kN.iloc[0])
        for scenario, limits, denominator, anchor_prediction, anchor_demand in scenarios:
            ratios = np.arange(limits[0], limits[1] + 1, dtype=float) / denominator
            demands = ratios * nnom + (observed[0] if anchor_demand else 0)
            for policy in MODEL_NAMES:
                if policy in CONFIG['models']:
                    p = all_levels[all_levels.model == policy].sort_values('Tf_mm').predicted_mean_kN.to_numpy()
                    estimates = observed[0] + p - p[0] if anchor_prediction else p
                else:
                    estimates = np.full(len(thickness), np.nan)
                for ratio, demand in zip(ratios, demands):
                    feasible = np.flatnonzero(observed >= demand)
                    oracle = int(feasible[0]) if len(feasible) else -1
                    domain = 'infeasible' if oracle < 0 else ('lowest_level_sufficient' if observed[0] >= demand else 'nontrivial_feasible')
                    if policy == 'Always_lowest':
                        selection = 0
                    elif policy == 'Always_largest':
                        selection = len(thickness) - 1
                    else:
                        accepted = np.flatnonzero(estimates >= demand)
                        selection = int(accepted[0]) if len(accepted) else -1
                    rejected = selection < 0
                    adequate = not rejected and observed[selection] >= demand
                    under_strength = not rejected and not adequate
                    thickness_error = (thickness[selection] - thickness[oracle]) if selection >= 0 and oracle >= 0 else np.nan
                    excess = thickness_error if adequate and oracle >= 0 else np.nan
                    rows.append(dict(scenario=scenario, policy=policy, group=group, source=source, FRPType=truth.FRPType.iloc[0], demand_ratio=ratio, demand_kN=demand, nominal_capacity_kN=nnom, first_level_capacity_kN=observed[0], truth_domain=domain, truth_feasible=oracle >= 0, candidate_levels=len(thickness), selected_level_index=selection, selected_Tf_mm=thickness[selection] if selection >= 0 else np.nan, selected_prediction_kN=estimates[selection] if selection >= 0 else np.nan, selected_observed_kN=observed[selection] if selection >= 0 else np.nan, oracle_level_index=oracle, oracle_Tf_mm=thickness[oracle] if oracle >= 0 else np.nan, adequate_selection=adequate, exact_adequate_selection=adequate and selection==oracle, excess_adequate_selection=adequate and selection!=oracle, insufficient_selection=under_strength, rejected=rejected, false_rejection=rejected and oracle >= 0, correct_rejection=rejected and oracle < 0, oracle_agreement=selection == oracle, exact_feasible_selection=(selection == oracle) if oracle >= 0 else np.nan, signed_thickness_error_mm=thickness_error, adequate_excess_Tf_mm=excess, adequate_excess_Tf_range_fraction=excess/(thickness[-1]-thickness[0]) if adequate and oracle >= 0 else np.nan, adequate_excess_Tf_oracle_fraction=excess/thickness[oracle] if adequate and oracle >= 0 else np.nan, selected_shortfall_kN=max(0, demand-observed[selection]) if selection >= 0 else np.nan, insufficient_shortfall_kN=demand-observed[selection] if under_strength else np.nan, insufficient_shortfall_fraction=(demand-observed[selection])/demand if under_strength else np.nan))
    decisions = pd.DataFrame(rows)
    assert np.all(decisions[['exact_adequate_selection', 'excess_adequate_selection', 'insufficient_selection', 'rejected']].sum(axis=1) == 1)
    decisions.to_csv(OUT / 'all_decisions.csv', index=False)
    return decisions


METRICS = ['adequate_selection', 'exact_adequate_selection', 'excess_adequate_selection', 'insufficient_selection', 'rejected', 'false_rejection', 'correct_rejection', 'oracle_agreement', 'exact_feasible_selection', 'signed_thickness_error_mm', 'adequate_excess_Tf_mm', 'adequate_excess_Tf_range_fraction', 'adequate_excess_Tf_oracle_fraction', 'selected_shortfall_kN', 'insufficient_shortfall_kN', 'insufficient_shortfall_fraction']


def summarize(decisions):
    blocks = []
    for domain in ['all_requests', 'truth_feasible', 'lowest_level_sufficient', 'nontrivial_feasible', 'infeasible']:
        subset = decisions if domain == 'all_requests' else decisions[decisions.truth_feasible] if domain == 'truth_feasible' else decisions[decisions.truth_domain == domain]
        d = subset.copy()
        d['evaluation_domain'] = domain
        blocks.append(d)
    expanded = pd.concat(blocks, ignore_index=True)
    group_rows = []
    keys = ['scenario', 'policy', 'evaluation_domain', 'source', 'group']
    for key, data in expanded.groupby(keys, sort=True):
        row = dict(zip(keys, key), requests=len(data))
        for metric in METRICS:
            values = pd.to_numeric(data[metric], errors='coerce')
            row[metric] = values.mean()
            row[metric + '_n'] = int(values.notna().sum())
        group_rows.append(row)
    group_summary = pd.DataFrame(group_rows)
    group_summary.to_csv(OUT / 'decision_by_group.csv', index=False)
    source_rows = []
    skeys = ['scenario', 'policy', 'evaluation_domain', 'source']
    for key, data in group_summary.groupby(skeys, sort=True):
        row = dict(zip(skeys, key), requests=int(data.requests.sum()), groups=len(data))
        for metric in METRICS:
            row[metric] = data[metric].mean()
            row[metric + '_requests'] = int(data[metric + '_n'].sum())
            row[metric + '_groups'] = int(data[metric].notna().sum())
        source_rows.append(row)
    source_summary = pd.DataFrame(source_rows)
    source_summary.to_csv(OUT / 'decision_by_source.csv', index=False)
    rows = []
    akeys = ['scenario', 'policy', 'evaluation_domain']
    for weighting, table in [('group_equal', group_summary), ('source_equal', source_summary)]:
        for key, data in table.groupby(akeys, sort=True):
            row = dict(zip(akeys, key), weighting=weighting, requests=int(data.requests.sum()), groups=len(data) if weighting == 'group_equal' else int(data.groups.sum()), sources=data.source.nunique())
            for metric in METRICS:
                row[metric] = data[metric].mean()
                row[metric + '_valid_weighting_units'] = int(data[metric].notna().sum())
                row[metric + '_requests'] = int(data[metric + ('_n' if weighting == 'group_equal' else '_requests')].sum())
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / 'decision_summary.csv', index=False)
    coverage = decisions[decisions.policy == CONFIG['models'][0]].groupby(['scenario', 'source', 'group', 'truth_domain']).agg(requests=('demand_kN', 'size'), min_demand_ratio=('demand_ratio', 'min'), max_demand_ratio=('demand_ratio', 'max')).reset_index()
    coverage.to_csv(OUT / 'demand_domain_coverage.csv', index=False)
    ratios = decisions.groupby(['scenario', 'policy', 'demand_ratio', 'source']).agg(adequate_selection=('adequate_selection', 'mean'), insufficient_selection=('insufficient_selection', 'mean'), rejected=('rejected', 'mean'), truth_feasible=('truth_feasible', 'mean'), groups=('group', 'nunique')).reset_index()
    ratios.to_csv(OUT / 'demand_curves_by_source.csv', index=False)
    ratios.groupby(['scenario', 'policy', 'demand_ratio'])[['adequate_selection', 'insufficient_selection', 'rejected', 'truth_feasible']].mean().reset_index().to_csv(OUT / 'demand_curves_source_equal.csv', index=False)
    return summary


def main():
    levels, groups = prepare_levels()
    decisions = evaluate(levels)
    summary = summarize(decisions)
    focus = summary[(summary.weighting == 'source_equal') & (summary.evaluation_domain == 'nontrivial_feasible')]
    print(focus[['scenario', 'policy', 'requests', 'groups', 'sources', 'exact_adequate_selection', 'excess_adequate_selection', 'insufficient_selection', 'rejected', 'adequate_excess_Tf_mm']].to_string(index=False))


if __name__ == '__main__':
    main()
