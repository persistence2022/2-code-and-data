from pathlib import Path
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
import sys, json, numpy as np, pandas as pd, joblib
from kernel_reconstruction import independent_prediction
R = Path(__file__).resolve().parents[2]
E = R / 'Expanded_database'
O = E / 'Results/analysis'
sys.path.insert(0, str(E / 'Code'))
from learning import predict
from analyze_expanded_learning import increment_rows
d = pd.read_csv(R / 'Data/Original/Lu_material_source_alternatives.csv').set_index('UniqueID')
scenarios = ['Journal', 'Thesis steel modulus', 'Arithmetic C40 cube mean', 'Thesis steel yield', 'Combined documented alternatives']
rows = []
summaries = []
checks = []
for cohort, base in [('Comparison', R / 'Comparison'), ('Expanded', E)]:
    full = pd.read_csv(base / ('Data/main79.csv' if cohort == 'Comparison' else 'Data/experimental_database.csv'), float_precision='round_trip' if cohort == 'Expanded' else None)
    test = full[full.SourceGroup.eq('Lu')].copy()
    train = full[~full.SourceGroup.eq('Lu')].copy()
    if cohort == 'Comparison':
        paths = list((base / 'Results/formal').glob('*/GPR_Raw_N/model.joblib'))
        candidates = [p.parent.parent for p in paths if 'Lu' in p.parent.parent.name]
        assert len(candidates) == 1, candidates
        modelroot = candidates[0]
    else:
        modelroot = base / 'Results/formal/source_Lu'
    for modelname in ['GPR_Raw_N', 'GPR_Membrane6_N', 'KRR_Raw_N', 'KRR_Membrane6_N']:
        f = joblib.load(modelroot / modelname / 'model.joblib')
        assert set(f['train_ids']) == set(train.UniqueID)
        train = full.set_index('UniqueID').loc[f['train_ids']].reset_index()
        for scenario in scenarios:
            q = test.copy()
            if scenario in [scenarios[1], scenarios[4]]:
                q['Es'] = q.UniqueID.map(d.thesis_Es_MPa)
            if scenario in [scenarios[2], scenarios[4]]:
                fc = q.UniqueID.map(d.thesis_arithmetic_mean_MPa)
                q['NativeFC'] = 0.4 * fc ** (7 / 6)
            if scenario in [scenarios[3], scenarios[4]]:
                q['fy'] = q.UniqueID.map(d.thesis_fy_MPa)
            est = predict(f, q)
            ind, _, _, _ = independent_prediction(f, train, q)
            err = float(max(abs(est - ind)))
            assert err < 0.0001
            checks.append(dict(cohort=cohort, model=modelname, scenario=scenario, max_independent_difference_kN=err))
            q['predicted_kN'] = est
            q['model'] = modelname
            inc, _ = increment_rows(q, q)
            for _, a in q.iterrows():
                rows.append(dict(cohort=cohort, model=modelname, scenario=scenario, UniqueID=a.UniqueID, Es=a.Es, fy=a.fy, NativeFC=a.NativeFC, observed_kN=a.NuTest, predicted_kN=a.predicted_kN))
            summaries.append(dict(cohort=cohort, model=modelname, scenario=scenario, tests=len(q), capacity_MAPE_percent=float(100 * abs(est / q.NuTest - 1).mean()), capacity_MAE_kN=float(abs(est - q.NuTest).mean()), contrasts=len(inc), gain_MAE_kN=float(inc.absolute_gain_error_kN.mean()), correct_gain_directions=int(inc.correct_direction.sum())))
pd.DataFrame(rows).to_csv(O / 'source_input_sensitivity_predictions.csv', index=False)
pd.DataFrame(summaries).to_csv(O / 'source_input_sensitivity_summary.csv', index=False)
print(pd.DataFrame(summaries).to_string(index=False))
