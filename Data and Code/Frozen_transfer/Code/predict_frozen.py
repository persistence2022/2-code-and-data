from pathlib import Path
import sys, itertools
import numpy as np, pandas as pd, joblib
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'Comparison'
sys.path.insert(0, str(BASE / 'Code'))
from learning import predict
MODELS = ['GPR_Raw_N', 'GPR_Membrane6_N', 'KRR_Raw_N', 'KRR_Membrane6_N']
NUM = ['D', 'ts', 'L', 'Tf', 'fy', 'NativeFC', 'NativeF', 'Ef', 'Es']
KEYS = ['Campaign', 'ControlGroup'] + [c for c in NUM if c != 'Tf'] + ['FRPType', 'Loading', 'MaterialConvention']

def evaluate(t, pred):
    cap = []
    inc = []
    for model in MODELS:
        p = pred[model].set_index('UniqueID').predicted_capacity_kN
        z = t.copy()
        z['Prediction_kN'] = z.UniqueID.map(p)
        assert z.Prediction_kN.notna().all()
        z['SignedError_kN'] = z.Prediction_kN - z.NuTest
        z['AbsoluteError_kN'] = z.SignedError_kN.abs()
        z['APE_percent'] = 100 * z.AbsoluteError_kN / z.NuTest
        z['Model'] = model
        cap.append(z)
        for k, g in z.groupby(KEYS, dropna=False, sort=True):
            lev = g.groupby('Tf').agg(NuTest=('NuTest', 'mean'), Prediction_kN=('Prediction_kN', 'mean'), n=('UniqueID', 'size'), observed_sd=('NuTest', 'std'))
            if len(lev) < 2:
                continue
            for lo, hi in zip(lev.index[:-1], lev.index[1:]):
                a, b = (lev.loc[lo], lev.loc[hi])
                observed = float(b.NuTest - a.NuTest)
                estimated = float(b.Prediction_kN - a.Prediction_kN)
                sample = g.iloc[0]
                dj = 0.001 * 1.7 * np.pi * (sample.D - 2 * sample.ts) * sample.NativeF * (hi - lo)
                inc.append({'Campaign': sample.Campaign, 'ControlGroup': sample.ControlGroup, 'Model': model, 'Tf_low_mm': lo, 'Tf_high_mm': hi, 'n_low': int(a['n']), 'n_high': int(b['n']), 'observed_gain_kN': observed, 'predicted_gain_kN': estimated, 'signed_gain_error_kN': estimated - observed, 'absolute_gain_error_kN': abs(estimated - observed), 'sign_agreement': bool(np.sign(estimated) == np.sign(observed)), 'jacket_reference_gain_kN': dj, 'observed_normalized_gain': observed / dj, 'predicted_normalized_gain': estimated / dj})
    return (pd.concat(cap, ignore_index=True), pd.DataFrame(inc))

def main():
    t = pd.read_csv(ROOT / 'Data/Original/eligible_external_observations.csv')
    inp = pd.read_csv(ROOT / 'Data/Original/response_free_inputs.csv')
    assert list(t.UniqueID) == list(inp.UniqueID)
    assert set(inp.columns) == set(['UniqueID'] + NUM + ['FRPType'])
    out = Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / 'Frozen_transfer/Results'
    out.mkdir(exist_ok=True)
    predictions = {}
    for name in MODELS:
        f = joblib.load(BASE / 'Results/formal/full79' / name / 'model.joblib')
        q = inp[['UniqueID']].copy()
        q['predicted_capacity_kN'] = predict(f, inp)
        q.to_csv(out / (name + '_predictions.csv'), index=False)
        predictions[name] = q
    cap, inc = evaluate(t, predictions)
    cap.to_csv(out / 'external_capacity_errors.csv', index=False)
    inc.to_csv(out / 'external_increment_errors.csv', index=False)
    cap.groupby(['Campaign', 'Model']).agg(n=('UniqueID', 'size'), MAE_kN=('AbsoluteError_kN', 'mean'), MAPE_percent=('APE_percent', 'mean'), bias_kN=('SignedError_kN', 'mean')).reset_index().to_csv(out / 'capacity_metrics_by_source.csv', index=False)
    inc.groupby(['Campaign', 'Model']).agg(contrasts=('ControlGroup', 'size'), MAE_kN=('absolute_gain_error_kN', 'mean'), bias_kN=('signed_gain_error_kN', 'mean'), sign_agreement=('sign_agreement', 'mean')).reset_index().to_csv(out / 'increment_metrics_by_source.csv', index=False)
    inc.groupby(['Campaign', 'ControlGroup', 'Model']).absolute_gain_error_kN.mean().reset_index().to_csv(out / 'increment_metrics_by_group.csv', index=False)
    rows = []
    levels = []
    for (campaign, control), g in t.groupby(['Campaign', 'ControlGroup']):
        for tf, q in g.groupby('Tf'):
            levels.append(dict(Campaign=campaign, ControlGroup=control, Tf_mm=tf, n=len(q), mean_N_kN=q.NuTest.mean(), sd_N_kN=q.NuTest.std(), min_N_kN=q.NuTest.min(), max_N_kN=q.NuTest.max()))
        groups = [q for _, q in g.groupby('Tf')]
        if len(groups) < 2:
            continue
        for i, chosen in enumerate(itertools.product(*[q.index for q in groups])):
            selected = t.loc[list(chosen)]
            observed = np.diff(selected.NuTest)
            row = dict(Campaign=campaign, ControlGroup=control, combination=i + 1, chosen_ids='|'.join(selected.UniqueID))
            for name in MODELS:
                p = predictions[name].set_index('UniqueID').loc[selected.UniqueID].predicted_capacity_kN
                row[name + '_gain_MAE_kN'] = float(abs(np.diff(p) - observed).mean())
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / 'replicate_selection_enumeration.csv', index=False)
    pd.DataFrame(levels).to_csv(out / 'observed_thickness_levels.csv', index=False)
    print(cap.groupby(['Campaign', 'Model']).APE_percent.mean().to_string())
    print(inc.groupby('Model').absolute_gain_error_kN.mean().to_string())
if __name__ == '__main__':
    main()
