from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / 'Results/Assessment'
CONFIG = json.loads((HERE / 'Config/decision_config.json').read_text(encoding='utf-8'))
EXT = json.loads((HERE / 'Config/scenario_config.json').read_text(encoding='utf-8'))
SCENARIOS = EXT['all_scenario_order']
POLICIES = CONFIG['models'] + CONFIG['diagnostic_policies']
METRICS = ['exact_adequate_selection', 'excess_adequate_selection', 'insufficient_selection', 'rejected', 'adequate_selection']
table = pd.read_csv(OUT / 'decision_by_group.csv')
table = table[table.evaluation_domain == CONFIG['primary_domain']]
sources = sorted(table.source.unique())
gids = {}
values = {}
for source in sources:
    part = table[table.source == source]
    gids[source] = sorted(part.group.unique())
    values[source] = np.array([np.array([part[(part.group == group) & (part.scenario == scenario)].set_index('policy').loc[POLICIES, METRICS].to_numpy(float) for scenario in SCENARIOS]) for group in gids[source]])
    assert values[source].shape == (len(gids[source]),len(SCENARIOS),len(POLICIES),len(METRICS))
rng = np.random.default_rng(EXT['paired_resampling_seed'])
n = EXT['paired_resampling_draws']
source_indices = rng.integers(0, len(sources), size=(n, len(sources)))
boot = np.zeros((n,len(SCENARIOS),len(POLICIES),len(METRICS)))
trace = [[None] * len(sources) for _ in range(25)]
for slot in range(len(sources)):
    for index, source in enumerate(sources):
        selected = np.flatnonzero(source_indices[:,slot] == index)
        selection = rng.integers(0,len(gids[source]),size=(len(selected),len(gids[source])))
        boot[selected] += values[source][selection].mean(axis=1) / len(sources)
        for local, draw in enumerate(selected):
            if draw < len(trace):
                trace[int(draw)][slot] = {'source':source,'groups':[gids[source][k] for k in selection[local]]}
assert np.allclose(boot[:,:,:,:4].sum(axis=3),1,atol=1e-14)
np.savez_compressed(OUT / 'joint_paired_resampling.npz', draws=boot)
summary = pd.read_csv(OUT / 'decision_summary.csv')
summary = summary[(summary.weighting=='source_equal') & (summary.evaluation_domain == CONFIG['primary_domain'])].set_index(['scenario','policy'])
intervals = []
for s,scenario in enumerate(SCENARIOS):
    for p,policy in enumerate(POLICIES):
        for m,metric in enumerate(METRICS):
            low,high=np.quantile(boot[:,s,p,m],[.025,.975])
            intervals.append(dict(scenario=scenario,policy=policy,metric=metric,point=summary.loc[(scenario,policy),metric],percentile_2_5=low,percentile_97_5=high))
pd.DataFrame(intervals).to_csv(OUT / 'joint_resampling_intervals.csv',index=False)
contrasts=[]
for p,policy in enumerate(POLICIES):
    for m,metric in enumerate(METRICS):
        delta=boot[:,1,p,m]-boot[:,0,p,m]
        low,high=np.quantile(delta,[.025,.975])
        contrasts.append(dict(comparison='same_demand_anchored_minus_descriptor',policy=policy,metric=metric,point=summary.loc[('anchored_matched',policy),metric]-summary.loc[('descriptor_only',policy),metric],percentile_2_5=low,percentile_97_5=high,positive_draw_fraction=float((delta>0).mean()),zero_draw_fraction=float((delta==0).mean())))
for s,scenario in enumerate(SCENARIOS):
    for family in ['GPR','KRR']:
        raw=POLICIES.index(family+'_Raw_N')
        mem=POLICIES.index(family+'_Membrane6_N')
        for m,metric in enumerate(METRICS):
            delta=boot[:,s,raw,m]-boot[:,s,mem,m]
            low,high=np.quantile(delta,[.025,.975])
            contrasts.append(dict(comparison=scenario+'_raw_minus_membrane',policy=family,metric=metric,point=summary.loc[(scenario,POLICIES[raw]),metric]-summary.loc[(scenario,POLICIES[mem]),metric],percentile_2_5=low,percentile_97_5=high,positive_draw_fraction=float((delta>0).mean()),zero_draw_fraction=float((delta==0).mean())))
pd.DataFrame(contrasts).to_csv(OUT / 'joint_paired_contrasts.csv',index=False)
index=table.set_index(['source','group','scenario','policy'])
checks=0
for draw,slots in enumerate(trace):
    for s,scenario in enumerate(SCENARIOS):
        for p,policy in enumerate(POLICIES):
            for m,metric in enumerate(METRICS):
                independent=sum(sum(index.loc[(item['source'],group,scenario,policy),metric] for group in item['groups'])/len(item['groups']) for item in slots)/len(slots)
                assert abs(independent-boot[draw,s,p,m])<1e-13
                checks+=1
print(pd.DataFrame(contrasts).query("comparison == 'same_demand_anchored_minus_descriptor' and policy not in ['Always_lowest','Always_largest'] and metric in ['adequate_selection','insufficient_selection','rejected']").to_string(index=False))
