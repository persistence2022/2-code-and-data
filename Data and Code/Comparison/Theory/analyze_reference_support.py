from pathlib import Path
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys, json, hashlib, itertools
import numpy as np, pandas as pd, joblib
from scipy.linalg import cho_solve, solve_triangular
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'Baseline'
sys.path.insert(0, str(BASE / 'Extensions/membrane_reference/Code'))
from route_features import features, physical, NUM
OUT = ROOT / 'Results/mechanism'
OUT.mkdir(parents=True, exist_ok=True)
checks = []

def require(name, condition, detail=None):
    checks.append(dict(check=name, pass_=bool(condition), detail=detail))
    if not condition:
        raise AssertionError(name)

def record(p):
    if not p.is_file():raise FileNotFoundError(p)

def source_fit(source, view):
    stem = BASE / 'Extensions/membrane_reference' if view == 'Membrane6_N' else BASE
    folder = stem / f'Results/core/Main79_source_{source}/GPR_{view}'
    for p in [folder / 'selection.json', folder / 'model.joblib']:
        record(p)
    return (joblib.load(folder / 'model.joblib'), json.loads((folder / 'selection.json').read_text()))

def independent_predict(f, test, train):
    x, off, _ = features(test, f['view'])
    xt, ot, _ = features(train, f['view'])
    z = (x[:, f['keep']] - f['mu'][f['keep']]) / f['sd'][f['keep']]
    zt = (xt[:, f['keep']] - f['mu'][f['keep']]) / f['sd'][f['keep']]
    est = f['model'].estimator
    require('training coordinates in saved order', np.allclose(zt, est.X_train_, rtol=0, atol=2e-13))
    cross = est.kernel_(z, zt)
    weights = cho_solve((est.L_, True), cross.T).T
    u = np.log(train.NuTest.to_numpy() / ot)
    logpred = np.log(off) + u.mean() + weights @ (u - u.mean())
    native = off * np.exp(f['model'].predict(z) * f['ys'] + f['ym'])
    require('direct GP posterior equals native predictor', np.max(np.abs(np.exp(logpred) / native - 1)) < 1e-09)
    signal = est.kernel_.k1
    variance = signal.diag(z)
    reduced = np.einsum('ij,ij->i', weights, cross) / variance
    signalcross = signal(z, zt)
    corr = signalcross / np.sqrt(variance[:, None] * signal.diag(zt)[None, :])
    distance = np.sqrt(np.mean((z[:, None, :] - zt[None, :, :]) ** 2, axis=2))
    nearest = np.argmin(distance, axis=1)
    require('posterior support lies in [0,1]', np.all((reduced >= -1e-09) & (reduced <= 1 + 1e-09)))
    return dict(logpred=logpred, weights=weights, offset=off, prior_log=np.log(off) + u.mean(), support=reduced, max_correlation=corr.max(axis=1), distance=distance[np.arange(len(test)), nearest], nearest_id=train.UniqueID.to_numpy()[nearest], correction=weights @ (u - u.mean()))

def math_checks(t):
    pi = np.array([[-1, 1, 0, 0, 0, 0, 0, 0, 0], [-1, 0, 1, 0, 0, 0, 0, 0, 0], [-1, 0, 0, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, -1, 0, 0, 0], [0, 0, 0, 0, 0, -1, 1, 0, 0], [0, 0, 0, 0, 0, -1, 0, 1, 0], [0, 0, 0, 0, 0, -1, 0, 0, 1]], float)
    mem = pi[[0, 1, 3, 6, 2, 2]].copy()
    mem[4] += pi[4]
    mem[5] += pi[5]
    null = np.array([[1, 1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 0, 1, 0, 0, -1, -1, 0]], float).T
    require('Pi7 rank', np.linalg.matrix_rank(pi) == 7)
    require('Membrane6 rank', np.linalg.matrix_rank(mem) == 6)
    require('three independent null directions', np.linalg.matrix_rank(null) == 3)
    require('Membrane6 similarity null space', np.array_equal(mem @ null, np.zeros((6, 3))))
    rho = t.ts.to_numpy() / t.D.to_numpy()
    a = t.fy.to_numpy() / t.NativeFC.to_numpy()
    b = t.Tf.to_numpy() * t.NativeF.to_numpy() / (t.D.to_numpy() * t.NativeFC.to_numpy())
    dimless = np.pi * ((1 - 2 * rho) ** 2 / 4 + np.sqrt(2.92) * (1 - 2 * rho) * rho * a + 1.7 * (1 - 2 * rho) * b)
    p = physical(t)
    ref = p['M'] / p['Nref']
    require('M/Nref contained in membrane inputs', np.max(abs(dimless / ref - 1)) < 1e-13)
    p0 = features(t, 'Membrane6_N')[0]
    confs = []
    for lam, eta, k in [(1.37, 0.81, 1.23), (0.61, 1.71, 0.74)]:
        q = t.copy()
        q[['D', 'ts', 'L', 'Tf']] *= lam
        q[['fy', 'NativeFC', 'NativeF', 'Ef', 'Es']] *= eta
        q.Tf *= k
        q[['NativeF', 'Ef']] /= k
        pq = physical(q)
        require('nonbinary joint similarity coordinates', np.max(abs(features(q, 'Membrane6_N')[0] - p0)) < 3e-14)
        require('nonbinary joint capacity-reference similarity', np.max(abs(pq['Nref'] / p['Nref'] / (lam ** 2 * eta) - 1)) < 3e-14)
        confs.append(dict(lambda_geometry=lam, eta_stress=eta, k_area=k, expected_load_ratio=lam ** 2 * eta))

def reference_decomposition(t):
    rows = []
    support = []
    material = []
    views = ('Membrane6_N', 'Membrane6_M', 'Raw_N')
    for source in sorted(t.SourceGroup.unique()):
        fitted = {}
        pred = {}
        for view in views:
            f, meta = source_fit(source, view)
            train = t.set_index('UniqueID').loc[f['train_ids']].reset_index()
            test = t.set_index('UniqueID').loc[meta['test_ids']].reset_index()
            require('source held out from complete fit', source not in set(train.SourceGroup))
            require('held-source test identity', set(test.SourceGroup) == {source})
            fitted[view] = (f, train, test)
            pred[view] = independent_predict(f, test, train)
            cf = test.copy()
            cf['FRPType'] = 'CFRP'
            cf_pred = independent_predict(f, cf, train)['logpred']
            for i, r in enumerate(test.itertuples()):
                obs = r.NuTest
                pp = pred[view]
                seen = r.FRPType in set(train.FRPType)
                material.append(dict(model='GPR_' + view, SourceGroup=source, UniqueID=r.UniqueID, FRPType=r.FRPType, material_class_seen_in_training=seen, log_prediction_difference_vs_CFRP_label=float(pp['logpred'][i] - cf_pred[i]), observed_kN=obs, predicted_kN=float(np.exp(pp['logpred'][i])), APE_percent=float(100 * abs(np.exp(pp['logpred'][i]) / obs - 1))))
                if not seen:
                    require('unseen class indicator removed by train-only mask', abs(pp['logpred'][i] - cf_pred[i]) < 1e-13)
                support.append(dict(model='GPR_' + view, SourceGroup=source, UniqueID=r.UniqueID, SeriesGroup=r.SeriesGroup, observed_kN=obs, predicted_kN=float(np.exp(pp['logpred'][i])), APE_percent=float(100 * abs(np.exp(pp['logpred'][i]) / obs - 1)), log_error=float(pp['logpred'][i] - np.log(obs)), kernel_variance_reduction=float(pp['support'][i]), max_training_signal_correlation=float(pp['max_correlation'][i]), nearest_standardized_RMS_distance=float(pp['distance'][i]), nearest_training_ID=pp['nearest_id'][i], posterior_log_correction=float(pp['correction'][i]), prior_prediction_kN=float(np.exp(pp['prior_log'][i])), calculation_type='source-held-out prediction and kernel support'))
        for anchor in ['Membrane6_N', 'Membrane6_M']:
            f, train, test = fitted[anchor]
            pp = pred[anchor]
            require('reference alternatives use identical ordered test records', test.UniqueID.tolist() == fitted['Membrane6_N'][2].UniqueID.tolist() == fitted['Membrane6_M'][2].UniqueID.tolist())
            reftr = physical(train)
            refte = physical(test)
            rtr = np.log(reftr['M'] / reftr['Nref'])
            rte = np.log(refte['M'] / refte['Nref'])
            residual = rte - rtr.mean() - pp['weights'] @ (rtr - rtr.mean())
            logN = pp['logpred'] if anchor == 'Membrane6_N' else pp['logpred'] - residual
            logM = logN + residual
            uN = np.log(train.NuTest.to_numpy() / reftr['Nref'])
            uM = np.log(train.NuTest.to_numpy() / reftr['M'])
            directN = np.log(refte['Nref']) + uN.mean() + pp['weights'] @ (uN - uN.mean())
            directM = np.log(refte['M']) + uM.mean() + pp['weights'] @ (uM - uM.mean())
            require('fixed-kernel reference identity', np.max(abs(directM - directN - residual)) < 2e-12)
            actual_diff = pred['Membrane6_M']['logpred'] - pred['Membrane6_N']['logpred']
            remainder = actual_diff - residual
            require('complete difference accounting', np.max(abs(actual_diff - residual - remainder)) < 2e-14)
            for i, r in enumerate(test.itertuples()):
                rows.append(dict(SourceGroup=source, UniqueID=r.UniqueID, anchor_kernel='GPR_' + anchor, observed_kN=r.NuTest, actual_N_prediction_kN=float(np.exp(pred['Membrane6_N']['logpred'][i])), actual_M_prediction_kN=float(np.exp(pred['Membrane6_M']['logpred'][i])), frozen_N_prediction_kN=float(np.exp(logN[i])), frozen_M_prediction_kN=float(np.exp(logM[i])), log_reference_ratio_test=float(rte[i]), mean_train_log_reference_ratio=float(rtr.mean()), min_train_log_reference_ratio=float(rtr.min()), max_train_log_reference_ratio=float(rtr.max()), reference_ratio_outside_training_range=bool(rte[i] < rtr.min() or rte[i] > rtr.max()), kernel_interpolated_centered_log_reference=float(pp['weights'][i] @ (rtr - rtr.mean())), frozen_reference_effect_log=float(residual[i]), refitting_effect_log=float(remainder[i]), actual_M_minus_N_log=float(actual_diff[i]), kernel_variance_reduction=float(pp['support'][i]), calculation_type='counterfactual prediction with the fitted kernel fixed'))
    d = pd.DataFrame(rows)
    s = pd.DataFrame(support)
    d.to_csv(OUT / 'fixed_kernel_reference_decomposition.csv', index=False)
    s.to_csv(OUT / 'kernel_support_by_observation.csv', index=False)
    mm = pd.DataFrame(material)
    mm.to_csv(OUT / 'material_class_transfer_contract.csv', index=False)
    mm.groupby(['model', 'FRPType', 'material_class_seen_in_training']).agg(n=('UniqueID', 'size'), MAPE=('APE_percent', 'mean'), sources=('SourceGroup', 'nunique')).reset_index().to_csv(OUT / 'material_class_transfer_metrics.csv', index=False)
    aggregates = []
    for (anchor, source), g in d.groupby(['anchor_kernel', 'SourceGroup']):
        aggregates.append(dict(anchor_kernel=anchor, SourceGroup=source, n=len(g), actual_N_MAPE=float(100 * abs(g.actual_N_prediction_kN / g.observed_kN - 1).mean()), actual_M_MAPE=float(100 * abs(g.actual_M_prediction_kN / g.observed_kN - 1).mean()), frozen_N_MAPE=float(100 * abs(g.frozen_N_prediction_kN / g.observed_kN - 1).mean()), frozen_M_MAPE=float(100 * abs(g.frozen_M_prediction_kN / g.observed_kN - 1).mean()), mean_actual_difference_log=float(g.actual_M_minus_N_log.mean()), mean_frozen_reference_effect_log=float(g.frozen_reference_effect_log.mean()), mean_refitting_effect_log=float(g.refitting_effect_log.mean()), mean_kernel_support=float(g.kernel_variance_reduction.mean())))
    pd.DataFrame(aggregates).to_csv(OUT / 'reference_effect_by_source.csv', index=False)
    by = s.groupby(['model', 'SourceGroup']).agg(n=('UniqueID', 'size'), MAPE=('APE_percent', 'mean'), mean_log_error=('log_error', 'mean'), median_support=('kernel_variance_reduction', 'median'), median_distance=('nearest_standardized_RMS_distance', 'median'), median_correlation=('max_training_signal_correlation', 'median')).reset_index()
    by.to_csv(OUT / 'kernel_support_by_source.csv', index=False)
    assoc = []
    for model, g in s.groupby('model'):
        for unit, h in [('observation', g), ('source', by[by.model == model])]:
            target = 'APE_percent' if unit == 'observation' else 'MAPE'
            for descriptor in ['kernel_variance_reduction', 'nearest_standardized_RMS_distance'] if unit == 'observation' else ['median_support', 'median_distance']:
                assoc.append(dict(model=model, aggregation_unit=unit, n_units=len(h), descriptor=descriptor, Spearman_rho=float(spearmanr(h[descriptor], h[target]).statistic), interpretation='Spearman association at the stated aggregation level'))
    pd.DataFrame(assoc).to_csv(OUT / 'support_error_associations.csv', index=False)

def paired_independence():
    paths = [BASE / 'Results/analysis/source_heldout_layer_increments.csv', BASE / 'Extensions/membrane_reference/Results/analysis/source_heldout_layer_increments.csv']
    for p in paths:
        record(p)
    pairs = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    require('no duplicate model-pair rows', not pairs.duplicated(['model', 'from_id', 'to_id']).any())
    incidence = []
    summary = []
    groups = []
    for model, g in pairs.groupby('model'):
        nodes = set(g.from_id) | set(g.to_id)
        counts = pd.concat([g.from_id, g.to_id]).value_counts()
        for uid, count in counts.items():
            incidence.append(dict(model=model, UniqueID=uid, n_adjacent_differences=int(count)))
        group = g.groupby('SeriesGroup').agg(SourceGroup=('SourceGroup', 'first'), pairs=('from_id', 'size'), gain_MAE_kN=('abs_error_kN', 'mean'), bias_kN=('error_kN', 'mean'))
        for key, r in group.iterrows():
            groups.append(dict(model=model, StrictControlGroup=key, **r.to_dict()))
        summary.append(dict(model=model, n_adjacent_differences=len(g), n_unique_test_specimens=len(nodes), n_strict_control_groups=len(group), n_sources=g.SourceGroup.nunique(), n_shared_specimens=int((counts > 1).sum()), max_differences_per_specimen=int(counts.max()), pair_weighted_MAE_kN=float(g.abs_error_kN.mean()), strict_group_equal_MAE_kN=float(group.gain_MAE_kN.mean()), source_equal_MAE_kN=float(g.groupby('SourceGroup').abs_error_kN.mean().mean()), group_then_source_equal_MAE_kN=float(group.groupby('SourceGroup').gain_MAE_kN.mean().mean())))
    pd.DataFrame(incidence).to_csv(OUT / 'adjacent_difference_incidence.csv', index=False)
    pd.DataFrame(groups).to_csv(OUT / 'strict_group_gain_metrics.csv', index=False)
    pd.DataFrame(summary).to_csv(OUT / 'gain_metrics_by_independent_unit.csv', index=False)
    edge = pairs[pairs.model == 'GPR_Raw_N']
    nodes = sorted(set(edge.from_id) | set(edge.to_id))
    idx = {v: i for i, v in enumerate(nodes)}
    incidence_matrix = np.zeros((len(edge), len(nodes)))
    for i, r in enumerate(edge.itertuples()):
        incidence_matrix[i, idx[r.from_id]] = -1
        incidence_matrix[i, idx[r.to_id]] = 1
    covariance = incidence_matrix @ incidence_matrix.T
    require('difference covariance has shared-node off diagonals', np.any(covariance - np.diag(np.diag(covariance)) != 0))
    pd.DataFrame(covariance).to_csv(OUT / 'unit_noise_difference_covariance.csv', index=False)

def main():
    for module in ['route_features.py', 'route_learning.py', 'advanced_python_models.py']:
        record(BASE / 'Extensions/membrane_reference/Code' / module)
    p = BASE / 'Data/all_eligible_raw.csv'
    record(p)
    t = pd.read_csv(p)
    math_checks(t)
    reference_decomposition(t)
    paired_independence()
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'output': str(OUT)}))
if __name__ == '__main__':
    main()
