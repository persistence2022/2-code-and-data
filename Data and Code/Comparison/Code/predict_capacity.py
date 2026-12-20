from pathlib import Path
import argparse, json, sys
import numpy as np, pandas as pd, joblib
from learning import predict
from route_features import NUM, physical, features
R = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--model', default='GPR_Membrane6_N', choices=['GPR_Membrane6_N', 'GPR_Raw_N', 'KRR_Membrane6_N', 'KRR_Raw_N'])
    a = ap.parse_args()
    t = pd.read_csv(a.input)
    train = pd.read_csv(R / 'Data/main79.csv')
    q = physical(t)
    folder = R / 'Results/formal/full79' / a.model
    f = joblib.load(folder / 'model.joblib')
    pred = predict(f, t)
    result = t.copy()
    result['predicted_capacity_kN'] = pred
    result['model'] = a.model
    result['reference_method'] = 'Series-group inner selection'
    for k, v in q.items():
        result[k + '_kN'] = v
    for v in NUM:
        result[v + '_inside_observed_range'] = t[v].between(train[v].min(), train[v].max())
    x, _, _ = features(t, f['view'])
    xtr, _, _ = features(train, f['view'])
    z = (x[:, f['keep']] - f['mu'][f['keep']]) / f['sd'][f['keep']]
    ztr = (xtr[:, f['keep']] - f['mu'][f['keep']]) / f['sd'][f['keep']]
    dist = np.sqrt(np.mean((z[:, None, :] - ztr[None, :, :]) ** 2, axis=2))
    ix = dist.argmin(1)
    result['nearest_training_id'] = train.iloc[ix].UniqueID.to_numpy()
    result['nearest_standardized_coordinate_RMS'] = dist[np.arange(len(t)), ix]
    result['output_role'] = 'Conditional capacity point prediction for compatible loading and input conventions'
    result['prediction_type'] = 'Capacity point prediction'
    result.to_csv(a.output, index=False)
    print(json.dumps(dict(status='PASS', rows=len(t), model=a.model, output=str(a.output))))
if __name__ == '__main__':
    main()
