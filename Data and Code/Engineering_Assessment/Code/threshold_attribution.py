from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
OUT=HERE/'Results/Assessment'
pairs=pd.read_csv(OUT/'same_demand_paired_decisions.csv',float_precision='round_trip')
pairs=pairs[pairs.truth_domain_direct=='nontrivial_feasible'].copy()
pairs['insufficient_to_adequate']=pairs.insufficient_selection_direct & pairs.adequate_selection_anchored
pairs['rejected_to_adequate']=pairs.rejected_direct & pairs.adequate_selection_anchored
pairs['adequate_to_insufficient']=pairs.adequate_selection_direct & pairs.insufficient_selection_anchored
pairs['adequate_to_rejected']=pairs.adequate_selection_direct & pairs.rejected_anchored
pairs['net_adequacy_change']=pairs.adequate_selection_anchored.astype(int)-pairs.adequate_selection_direct.astype(int)
metrics=['insufficient_to_adequate','rejected_to_adequate','adequate_to_insufficient','adequate_to_rejected','net_adequacy_change']
assert np.array_equal(pairs.net_adequacy_change,pairs.insufficient_to_adequate.astype(int)+pairs.rejected_to_adequate.astype(int)-pairs.adequate_to_insufficient.astype(int)-pairs.adequate_to_rejected.astype(int))
groups=pairs.groupby(['policy','source','group'])[metrics].mean().reset_index()
sources=groups.groupby(['policy','source'])[metrics].mean().reset_index()
summary=sources.groupby('policy')[metrics].mean().reset_index()
pairs[['policy','source','group','demand_ratio','demand_kN_direct']+metrics].to_csv(OUT/'threshold_transitions_all_requests.csv',index=False)
groups.to_csv(OUT/'threshold_transitions_by_group.csv',index=False)
sources.to_csv(OUT/'threshold_transitions_by_source.csv',index=False)
summary.to_csv(OUT/'threshold_transitions_source_equal.csv',index=False)
levels=pd.read_csv(HERE/'Results/Primary/candidate_level_predictions.csv',float_precision='round_trip')
rows=[]
max_identity_error=0
max_increment_change=0
for (group,model),part in levels.groupby(['group','model'],sort=True):
    part=part.sort_values('Tf_mm')
    offset=part.observed_mean_kN.iloc[0]-part.predicted_mean_kN.iloc[0]
    pred=part.predicted_mean_kN.to_numpy()
    observed=part.observed_mean_kN.to_numpy()
    conditioned=pred+offset
    error=pred-observed
    condition_error=conditioned-observed
    max_identity_error=max(max_identity_error,float(np.abs(condition_error-(error-error[0])).max()))
    max_increment_change=max(max_increment_change,float(np.abs(np.diff(conditioned)-np.diff(pred)).max()))
    for index,row in enumerate(part.itertuples(index=False)):
        rows.append(dict(group=group,source=row.source,model=model,Tf_mm=row.Tf_mm,observed_kN=observed[index],descriptor_prediction_kN=pred[index],conditioned_prediction_kN=conditioned[index],first_level_offset_kN=offset,descriptor_error_kN=error[index],conditioned_error_kN=condition_error[index]))
pd.DataFrame(rows).to_csv(OUT/'conditioning_error_identity.csv',index=False)
assert max_identity_error < 1e-9 and max_increment_change < 1e-9
print(summary.to_string(index=False))
