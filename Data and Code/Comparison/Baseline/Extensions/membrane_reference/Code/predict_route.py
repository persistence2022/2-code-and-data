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
    file = ROOT / f'Results/full/{a.cohort}_full/{a.model}/model.joblib'
    f = joblib.load(file)
    t = pd.read_csv(a.input)
    train = pd.read_csv(ROOT.parents[1] / 'Data' / ('all_eligible_raw.csv' if a.cohort == 'Main79' else 'CFRP68_raw.csv'))
    p = predict(f, t)
    q = physical(t)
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
    out['applicability'] = 'Concentric monotonic full-section axial load; continuously hoop-wrapped carbon-steel circular CFST short columns without installation preload'
    out.to_csv(a.output, index=False)
if __name__ == '__main__':
    main()
