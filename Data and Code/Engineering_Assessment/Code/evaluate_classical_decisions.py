from pathlib import Path
import json
import numpy as np
import pandas as pd
import run_decisions as core

HERE=Path(__file__).resolve().parents[1]
INPUT=HERE/'Data/classical_capacity_predictions.csv'
OUT=HERE/'Results/Classical'
OUT.mkdir(parents=True, exist_ok=True)
predictions=pd.read_csv(INPUT,float_precision='round_trip')
groups=pd.read_csv(HERE/'Results/Primary/control_groups.csv')
base_levels=pd.read_csv(HERE/'Results/Primary/candidate_level_predictions.csv',float_precision='round_trip')
initial_models=list(core.CONFIG['models'])
summaries=[]
members=[]
full_rows=[]
for formula in sorted(predictions.Formula.unique()):
    estimates=predictions[(predictions.Formula==formula)&(predictions.Model==formula)].set_index('UniqueID')
    accepted=[]
    for group in groups.itertuples(index=False):
        ids=group.ids.split('|')
        eligible=all(uid in estimates.index for uid in ids)
        members.append(dict(formula=formula,group=group.group,source=group.source,eligible=eligible,specimens=group.specimens,levels=group.levels,ids=group.ids))
        if eligible:
            accepted.append(group.group)
    levels=base_levels[base_levels.group.isin(accepted)].copy()
    reference=levels[levels.model==initial_models[0]].copy()
    formula_rows=[]
    for row in reference.to_dict('records'):
        ids=row['ids'].split('|')
        assert np.isclose(estimates.loc[ids,'Observed_kN'].mean(),row['observed_mean_kN'],rtol=0,atol=1e-9)
        row['predicted_mean_kN']=estimates.loc[ids,'Predicted_kN'].mean()
        row['model']=formula
        formula_rows.append(row)
    levels=pd.concat([levels,pd.DataFrame(formula_rows)],ignore_index=True)
    core.CONFIG['models']=initial_models+[formula]
    core.MODEL_NAMES=core.CONFIG['models']+core.CONFIG['diagnostic_policies']
    core.OUT=OUT/formula
    core.OUT.mkdir(parents=True, exist_ok=True)
    levels.to_csv(core.OUT/'candidate_level_predictions.csv',index=False)
    cases=core.evaluate(levels,[('descriptor_only',[10,60],20,False,False),('anchored_matched',[10,60],20,True,False)])
    result=core.summarize(cases)
    result.insert(0,'formula_scope',formula)
    summaries.append(result)
    cases.insert(0,'formula_scope',formula)
    full_rows.append(cases)
pd.concat(summaries,ignore_index=True).to_csv(OUT/'matched_formula_decision_summary.csv',index=False)
pd.DataFrame(members).to_csv(OUT/'complete_control_group_eligibility.csv',index=False)
pd.concat(full_rows,ignore_index=True).to_csv(OUT/'matched_formula_all_decisions.csv',index=False)
summary=pd.concat(summaries,ignore_index=True)
print(summary[(summary.weighting=='source_equal')&(summary.evaluation_domain=='nontrivial_feasible')][['formula_scope','scenario','policy','requests','groups','sources','adequate_selection','insufficient_selection','rejected']].to_string(index=False))
