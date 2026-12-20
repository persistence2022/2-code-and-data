from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import math
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE
OUT = HERE / 'Results/Primary'
CONFIG = json.loads((HERE / 'Config/decision_config.json').read_text(encoding='utf-8'))


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def close(x, y, tolerance=1e-9):
    assert math.isclose(float(x), float(y), rel_tol=1e-12, abs_tol=tolerance), (x, y)


database = read_rows(PROJECT / CONFIG['database_relative_to_project'])
original = {row['UniqueID']: row for row in database}
saved = read_rows(PROJECT / CONFIG['predictions_relative_to_project'])
predictions = {(row['model'], row['UniqueID']): float(row['predicted_kN']) for row in saved if row['scheme'] == 'source'}
for model in CONFIG['models']:
    rows = [row for row in saved if row['scheme'] == 'source' and row['model'] == model]
    assert len(rows) == 115
    assert len({row['UniqueID'] for row in rows}) == 115
    assert {row['UniqueID'] for row in rows} == set(original)
groups = read_rows(OUT / 'control_groups.csv')
levels = read_rows(OUT / 'candidate_level_predictions.csv')
lookup = defaultdict(list)
for row in levels:
    lookup[(row['group'], row['model'])].append(row)
for rows in lookup.values():
    rows.sort(key=lambda item: float(item['Tf_mm']))
area_max_difference = 0.0
for row in groups:
    D, ts = float(row['D']), float(row['ts'])
    steel_area = math.pi * ts * (D - ts)
    concrete_area = math.pi * (D / 2 - ts) ** 2
    nominal = (steel_area * float(row['fy']) + concrete_area * float(row['NativeFC'])) / 1000
    close(steel_area, row['As_mm2'])
    close(concrete_area, row['Ac_mm2'])
    close(nominal, row['nominal_capacity_kN'])
    area_max_difference = max(area_max_difference, abs(steel_area-float(row['As_mm2'])))
    ids = row['ids'].split('|')
    for field in CONFIG['grouping_fields']:
        assert len({original[uid][field] for uid in ids}) == 1, (row['group'], field)
for row in levels:
    ids = row['ids'].split('|')
    observed = math.fsum(float(original[uid]['NuTest']) for uid in ids) / len(ids)
    predicted = math.fsum(predictions[(row['model'], uid)] for uid in ids) / len(ids)
    close(observed, row['observed_mean_kN'])
    close(predicted, row['predicted_mean_kN'])
    assert len(ids) == int(row['n'])
increment_comparisons = 0
for row in read_rows(PROJECT / CONFIG['published_increments_relative_to_project']):
    candidates = lookup[(row['group'], row['model'])]
    low = next(candidate for candidate in candidates if float(candidate['Tf_mm']) == float(row['Tf_low']))
    high = next(candidate for candidate in candidates if float(candidate['Tf_mm']) == float(row['Tf_high']))
    close(float(high['observed_mean_kN'])-float(low['observed_mean_kN']), row['observed_gain_kN'])
    close(float(high['predicted_mean_kN'])-float(low['predicted_mean_kN']), row['predicted_gain_kN'])
    increment_comparisons += 1
decisions = read_rows(OUT / 'all_decisions.csv')
demand_sets = defaultdict(list)
for row in decisions:
    demand_sets[(row['scenario'], row['group'], row['policy'])].append(float(row['demand_ratio']))
assert len(demand_sets) == 2 * CONFIG['expected_groups'] * (len(CONFIG['models']) + len(CONFIG['diagnostic_policies']))
for (scenario, group, policy), values in demand_sets.items():
    limits = CONFIG['primary_ratio_numerators'] if scenario == 'descriptor_only' else CONFIG['anchored_ratio_numerators']
    denominator = CONFIG['primary_ratio_denominator'] if scenario == 'descriptor_only' else CONFIG['anchored_ratio_denominator']
    expected = [num / denominator for num in range(limits[0], limits[1] + 1)]
    assert sorted(values) == expected and len(values) == len(set(values))
for row in decisions:
    model = row['policy'] if row['policy'] in CONFIG['models'] else CONFIG['models'][0]
    candidates = lookup[(row['group'], model)]
    nominal = float(candidates[0]['nominal_capacity_kN'])
    first = float(candidates[0]['observed_mean_kN'])
    demand = float(row['demand_ratio']) * nominal
    if row['scenario'] == 'known_first_level':
        demand += first
    close(demand, row['demand_kN'])
    oracle = -1
    selection = -1
    feasible_levels = 0
    for index, candidate in enumerate(candidates):
        observed = float(candidate['observed_mean_kN'])
        if observed >= demand:
            feasible_levels += 1
            if oracle < 0:
                oracle = index
        if row['policy'] in CONFIG['models']:
            predicted = float(candidate['predicted_mean_kN'])
            if row['scenario'] == 'known_first_level':
                predicted = first + predicted - float(candidates[0]['predicted_mean_kN'])
            if selection < 0 and predicted >= demand:
                selection = index
    if row['policy'] == 'Always_lowest':
        selection = 0
    elif row['policy'] == 'Always_largest':
        selection = len(candidates) - 1
    assert selection == int(row['selected_level_index'])
    assert oracle == int(row['oracle_level_index'])
    domain = 'infeasible' if feasible_levels == 0 else ('lowest_level_sufficient' if first >= demand else 'nontrivial_feasible')
    assert domain == row['truth_domain']
    rejected = selection == -1
    adequate = not rejected and float(candidates[selection]['observed_mean_kN']) >= demand
    under_strength = not rejected and not adequate
    assert (row['rejected'] == 'True') == rejected
    assert (row['adequate_selection'] == 'True') == adequate
    assert (row['insufficient_selection'] == 'True') == under_strength
    assert (row['exact_adequate_selection'] == 'True') == (adequate and selection == oracle)
    assert (row['excess_adequate_selection'] == 'True') == (adequate and selection != oracle)
    assert (row['false_rejection'] == 'True') == (rejected and oracle >= 0)
    if adequate:
        close(float(candidates[selection]['Tf_mm'])-float(candidates[oracle]['Tf_mm']), row['adequate_excess_Tf_mm'])
    else:
        assert row['adequate_excess_Tf_mm'] == ''

registry = json.loads((HERE / 'Data/source_training_membership.json').read_text(encoding='utf-8'))
source_model_checks = 0
for entry in registry:
    if entry['path'].startswith('Expanded_database/Results/formal/source_'):
        job = entry['job']
        training_sources = {database[int(index)]['SourceGroup'] for index in entry['training_indices']}
        test_sources = {database[int(index)]['SourceGroup'] for index in job['test']}
        assert len(test_sources) == 1 and not (training_sources & test_sources)
        source_model_checks += 1
assert source_model_checks == 44

table = pd.read_csv(OUT / 'all_decisions.csv')
summary = pd.read_csv(OUT / 'decision_summary.csv')
aggregate_checks = 0
for row in summary.itertuples(index=False):
    subset = table[(table.scenario == row.scenario) & (table.policy == row.policy)]
    if row.evaluation_domain == 'truth_feasible':
        subset = subset[subset.truth_feasible]
    elif row.evaluation_domain != 'all_requests':
        subset = subset[subset.truth_domain == row.evaluation_domain]
    for metric in ['adequate_selection', 'exact_adequate_selection', 'excess_adequate_selection', 'insufficient_selection', 'rejected', 'oracle_agreement', 'adequate_excess_Tf_mm']:
        per_group = subset.groupby(['source', 'group'])[metric].mean()
        result = per_group.mean() if row.weighting == 'group_equal' else per_group.groupby(level='source').mean().mean()
        stored = getattr(row, metric)
        if pd.isna(result):
            assert pd.isna(stored)
        else:
            close(result, stored)
        aggregate_checks += 1
    close(row.exact_adequate_selection + row.excess_adequate_selection + row.insufficient_selection + row.rejected, 1)
report = {'decision_rows_independently_recomputed': len(decisions), 'source_holdout_model_memberships_checked': source_model_checks, 'matched_increment_consistency_checks': increment_comparisons, 'aggregate_checks': aggregate_checks, 'max_alternative_steel_area_difference_mm2': area_max_difference, 'status': 'PASS', 'all_decisions_sha256': hashlib.sha256((OUT / 'all_decisions.csv').read_bytes()).hexdigest()}
print(json.dumps(report, indent=2))
