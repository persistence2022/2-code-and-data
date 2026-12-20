from pathlib import Path
import argparse
import numpy as np, pandas as pd, joblib
from route_features import NUM, features, physical
from route_learning import predict
ROOT = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--model', default='GPR_Membrane6_N')
    ap.add_argument('--cohort', choices=['Main79', 'CFRP68'], default='Main79')
    a = ap.parse_args()
    branch = ROOT / 'Extensions/membrane_reference' if a.model.endswith('_Membrane6_N') else ROOT
    file = branch / f'Results/full/{a.cohort}_full/{a.model}/model.joblib'
    f = joblib.load(file)
    t = pd.read_csv(a.input)
    train = pd.read_csv(ROOT / 'Data' / ('all_eligible_raw.csv' if a.cohort == 'Main79' else 'CFRP68_raw.csv'))
    q = physical(t)
    if f['view'] == 'Membrane6_N':
        xx, _, _ = features(t, 'Membrane6_M')
        zz = (xx[:, f['keep']] - f['mu'][f['keep']]) / f['sd'][f['keep']]
        p = q['Nref'] * np.exp(f['model'].predict(zz) * f['ys'] + f['ym'])
    else:
        p = predict(f, t)
    if not (np.isfinite(p).all() and (p > 0).all()):
        raise FloatingPointError('Nonfinite prediction')
    tr = np.log(train[NUM].to_numpy())
    x = np.log(t[NUM].to_numpy())
    sd = tr.std(0, ddof=1)
    sd = np.where(sd > 1e-12, sd, 1.0)
    dist = np.sqrt(np.mean(((x[:, None, :] - tr[None, :, :]) / sd) ** 2, axis=2))
    near = np.argmin(dist, axis=1)
    out = t.copy()
    out['predicted_capacity_kN'] = p
    for k, v in q.items():
        out[k + '_kN'] = v
    out['outside_marginal_bounds'] = [','.join((k for k in NUM if row[k] < train[k].min() or row[k] > train[k].max())) for _, row in t.iterrows()]
    out['material_absent_from_training'] = ~t.FRPType.isin(train.FRPType)
    out['nearest_training_id'] = train.UniqueID.iloc[near].to_numpy()
    out['nearest_log_descriptor_RMS_distance'] = dist[np.arange(len(t)), near]
    out['interpretation'] = 'Conditional axial capacity point prediction'
    out['reference_method'] = 'Dimensional response reference' if branch != ROOT else 'Mechanics response reference'
    out['applicability'] = 'Concentric monotonic full-section axial load; continuously hoop-wrapped carbon-steel circular CFST short columns without installation preload'
    out.to_csv(a.output, index=False)
if __name__ == '__main__':
    main()
