import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
from pathlib import Path
import sys, json
import pandas as pd, numpy as np, joblib
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT / 'Code'))
from route_learning import predict
from route_features import features
t = pd.read_csv(ROOT / 'Data/all_eligible_raw.csv').set_index('UniqueID')
old = pd.read_csv(ROOT / 'Results/analysis/elasticities.csv')
flag = old[old.difference.abs() > 0.05].copy()
rows = []
models = 0
replayerr = 0.0
for (m, source), g in flag.groupby(['model', 'SourceGroup']):
    f = joblib.load(ROOT / f'Results/core/Main79_source_{source}/{m}/model.joblib')
    models += 1
    ker = f['params'].get('kernel', 'not_applicable')
    est = f['model'].estimator
    actual = str(est.kernel_) if f['kind'] == 'GPR' else str(ker)
    for r in g.itertuples():
        q = t.loc[[r.UniqueID]].reset_index()
        base = float(np.log(predict(f, q)[0]))
        z, _, _ = features(q, f['view'])
        z = (z[:, f['keep']] - f['mu'][f['keep']]) / f['sd'][f['keep']]
        potential_kink = bool(f['kind'] == 'KRR' and ker == 'laplacian' and (np.abs(est.X_fit_ - z) < 1e-12).any())
        for h in [0.001, 0.0001, 1e-05, 1e-06]:
            hi = q.copy()
            lo = q.copy()
            hi[r.variable] *= np.exp(h)
            lo[r.variable] *= np.exp(-h)
            upper = float(np.log(predict(f, hi)[0]))
            lower = float(np.log(predict(f, lo)[0]))
            central = (upper - lower) / (2 * h)
            left = (base - lower) / h
            right = (upper - base) / h
            if h == 0.0001:
                replayerr = max(replayerr, abs(central - r.elasticity_h1e4))
            rows.append(dict(model=m, SourceGroup=source, UniqueID=r.UniqueID, variable=r.variable, h=h, central=central, left=left, right=right, abs_left_right=abs(right - left), kernel=ker, actual_kernel=actual, potential_Laplacian_kink=potential_kink, original_h1e3_h1e4_discrepancy=r.difference))
res = pd.DataFrame(rows)
res.to_csv(OUT / 'local_derivative_convergence.csv', index=False)
summ = []
for key, g in res.groupby(['model', 'SourceGroup', 'UniqueID', 'variable']):
    by = g.set_index('h')
    last = by.loc[1e-06]
    change = abs(last.central - by.loc[1e-05].central)
    summ.append(dict(model=key[0], SourceGroup=key[1], UniqueID=key[2], variable=key[3], central_h1e4=by.loc[0.0001].central, central_h1e5=by.loc[1e-05].central, central_h1e6=last.central, abs_latest_step_change=change, abs_left_right_h1e6=last.abs_left_right, potential_Laplacian_kink=bool(last.potential_Laplacian_kink), kernel=last.kernel, diagnostic_stability=change <= 0.001 and last.abs_left_right <= 0.01))
s = pd.DataFrame(summ)
s.to_csv(OUT / 'local_derivative_convergence_summary.csv', index=False)
assert replayerr < 1e-07
record = dict(status='PASS_NUMERICAL_REPLAY_DIAGNOSIS_ONLY', flagged_cases=len(flag), models_loaded=models, extra_steps=[1e-05, 1e-06], original_steps_retained=[0.001, 0.0001], selection_rule='After seeing two-step discrepancies, validate every case with |g(h1e-4)-g(h1e-3)|>0.05.', diagnostic_thresholds='Stable flag only: latest central change<=0.001 and left-right gap<=0.01. These are descriptive numerical thresholds, not hypothesis-test cutoffs.', max_original_derivative_replay_error=float(replayerr), unstable_cases=int((~s.diagnostic_stability).sum()), potential_kink_cases=int(s.potential_Laplacian_kink.sum()), maximum_latest_central_change=float(s.abs_latest_step_change.max()), maximum_left_right_gap=float(s.abs_left_right_h1e6.max()), conclusions=['Laplacian kernels can have coordinate kinks; stable symmetric differences alone do not establish a classical derivative.', 'A persistent left-right gap diagnoses local nonsmoothness or unresolved local variation.', 'Matern3/2, Matern5/2 and RBF predictive mean kernels are first differentiable; short learned scales can require smaller finite-difference steps.', 'Local fitted response derivatives are descriptive sensitivities, not causal or experimentally proven mechanics.', 'No data, models, parameters, formal result rows or original-step outputs were replaced.'])
(OUT / 'local_derivative_convergence.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
print(json.dumps(record, indent=2))
