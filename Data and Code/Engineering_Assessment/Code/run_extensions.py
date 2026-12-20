from pathlib import Path
import hashlib
import json
import pandas as pd
import run_decisions as core

HERE = Path(__file__).resolve().parents[1]
EXT = json.loads((HERE / 'Config/scenario_config.json').read_text(encoding='utf-8'))
ORIGINAL = HERE / 'Results/Primary'
original_hash = hashlib.sha256((ORIGINAL / 'all_decisions.csv').read_bytes()).hexdigest()
levels = pd.read_csv(ORIGINAL / 'candidate_level_predictions.csv', float_precision='round_trip')
base = pd.read_csv(ORIGINAL / 'all_decisions.csv', float_precision='round_trip')
core.OUT = HERE / 'Results/Assessment'
core.OUT.mkdir(parents=True, exist_ok=True)
additional = core.evaluate(levels, [tuple(scenario) for scenario in EXT['scenarios']])
combined = pd.concat([base, additional], ignore_index=True)
core.summarize(combined)
combined.to_csv(core.OUT / 'all_scenarios_decisions.csv', index=False)
paired = base[base.scenario == 'descriptor_only'].merge(additional[additional.scenario == 'anchored_matched'], on=['policy', 'source', 'group', 'demand_ratio'], suffixes=('_direct', '_anchored'), validate='one_to_one')
assert (paired.truth_domain_direct == paired.truth_domain_anchored).all()
assert (paired.demand_kN_direct == paired.demand_kN_anchored).all()
paired.to_csv(core.OUT / 'same_demand_paired_decisions.csv', index=False)
summary = pd.read_csv(HERE / 'Results/Assessment/decision_summary.csv')
print(summary[(summary.weighting=='source_equal') & (summary.evaluation_domain=='nontrivial_feasible')][['scenario','policy','requests','exact_adequate_selection','excess_adequate_selection','insufficient_selection','rejected']].to_string(index=False))
