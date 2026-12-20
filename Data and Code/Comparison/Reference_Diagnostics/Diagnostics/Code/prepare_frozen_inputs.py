from pathlib import Path
import sys, json, shutil, hashlib, datetime
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import joblib
from scipy.io import savemat
D = Path(__file__).resolve().parents[1]
W = D.parents[1]
R = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(R / 'Code'))
from learning import predict
for name in ['Inputs', 'Results']:
    (D / name).mkdir(exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
files = [R / 'Data/main79.csv', R / 'Supplementary_Data/Engineering/complete_controlled_group_parameters.csv', R / 'Supplementary_Data/Engineering/hierarchical_source_heldout_capacity_predictions.csv', R / 'Supplementary_Data/Engineering/hierarchical_strict_gain_predictions_archived.csv']
data = pd.read_csv(files[0])
groups = pd.read_csv(files[1]).sort_values('panel_order')
caps = pd.read_csv(files[2])
gains = pd.read_csv(files[3])
byid = data.set_index('UniqueID')
nums = ['D', 'ts', 'L', 'Tf', 'fy', 'NativeFC', 'NativeF', 'Ef', 'Es']
simple = data[['UniqueID', 'SourceGroup', 'FRPType'] + nums + ['NuTest']].copy()
simple.to_csv(D / 'Inputs/main79_numeric.csv', index=False)
groups.to_csv(D / 'Inputs/control_groups.csv', index=False)
gin = []
for g in groups.itertuples():
    ids = g.specimen_ids.split(';')
    rows = byid.loc[ids].sort_values('Tf')
    a = rows.iloc[0]
    for col in [c for c in nums if c != 'Tf'] + ['SourceGroup', 'FRPType']:
        assert rows[col].nunique() == 1
    gin.append(dict(strict_group=g.strict_group, panel_order=g.panel_order, source=g.SourceGroup, FRPType=g.FRPType, **{k: float(a[k]) for k in nums}, Tmin=float(rows.Tf.min()), Tmax=float(rows.Tf.max()), from_id=rows.index[0], to_id=rows.index[-1]))
pd.DataFrame(gin).to_csv(D / 'Inputs/path_inputs.csv', index=False)
models = ['GPR_Membrane6_N', 'GPR_Raw_N']
joined = []
for model in models:
    cc = caps[caps.model.eq(model)].set_index('UniqueID')
    for g in gains[gains.model.eq(model)].itertuples():
        a, b = (cc.loc[g.from_id], cc.loc[g.to_id])
        joined.append(dict(model=model, strict_group=g.strict_group, source=g.SourceGroup, from_id=g.from_id, to_id=g.to_id, observed_low=a.observed_kN, observed_high=b.observed_kN, predicted_low=a.predicted_kN, predicted_high=b.predicted_kN, archived_error=g.error_kN))
pd.DataFrame(joined).to_csv(D / 'Inputs/paired_endpoints.csv', index=False)
full = []
for model in models:
    p = R / 'Results/formal/full79' / model / 'model.joblib'
    files.append(p)
    f = joblib.load(p)
    est = f['model'].estimator
    sig = est.kernel_.k1
    base = sig.k2
    assert type(base).__name__ == 'Matern' and base.nu == 1.5
    state = dict(model=model, view=f['view'], mu=f['mu'], sd=f['sd'], keep=f['keep'].astype(np.uint8), ym=f['ym'], ys=f['ys'], Z=est.X_train_, y=est.y_train_, amplitude=sig.k1.constant_value, length_scale=np.broadcast_to(base.length_scale, est.X_train_.shape[1]), noise=est.kernel_.k2.noise_level, regularizer=float(est.alpha), native_alpha=est.alpha_)
    savemat(D / 'Inputs' / f'{model}.mat', state, do_compression=True)
    native = predict(f, data)
    full.extend((dict(model=model, UniqueID=uid, predicted_kN=float(v)) for uid, v in zip(data.UniqueID, native)))
pd.DataFrame(full).to_csv(D / 'Inputs/native_full79_predictions.csv', index=False)
print(json.dumps(dict(status='PASS', groups=len(groups), paired_rows=len(joined), models=models)))
