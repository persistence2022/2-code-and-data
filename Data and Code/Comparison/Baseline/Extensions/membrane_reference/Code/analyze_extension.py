from pathlib import Path
import json, itertools
import numpy as np, pandas as pd, joblib
from route_features import NUM, physical, fit_nnls
from route_learning import predict, dump
ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parents[1]
OUT = ROOT / 'Results/analysis'

def metrics(g):
    u = g.groupby('UniqueID', sort=False).agg(ape=('APE_percent', 'mean'), signed=('signed_percent', 'mean'), mse=('sq_error', 'mean'), source=('SourceGroup', 'first'))
    return dict(N_records=len(u), N_appearances=len(g), MAPE=float(u.ape.mean()), P90_APE=float(np.quantile(u.ape, 0.9)), source_equal_MAPE=float(u.groupby('source').ape.mean().mean()), RMSE_kN=float(np.sqrt(u.mse.mean())), bias_percent=float(u.signed.mean()), max_over_percent=float(g.signed_percent.max()), max_under_percent=float(g.signed_percent.min()))

def uncertainty():
    u = pd.read_csv(ROOT / 'Results/uq/intervals.csv')
    rows = []
    sources = []
    for (c, s, m, a), g in u.groupby(['cohort', 'scheme', 'model', 'alpha']):
        by = g.groupby('UniqueID').agg(coverage=('covered', 'mean'), below=('below_lower', 'mean'), width=('relative_width', 'mean'), unbounded=('unbounded', 'mean'))
        rows.append(dict(cohort=c, scheme=s, model=m, alpha=a, records=len(by), appearances=len(g), coverage=by.coverage.mean(), below_lower=by.below.mean(), mean_relative_width=by.width.mean(), unbounded_fraction=by.unbounded.mean(), calibration_min=g.calibration_n.min(), calibration_max=g.calibration_n.max()))
    for (s, m, a), g in u[u.scheme == 'source'].groupby(['SourceGroup', 'model', 'alpha']):
        sources.append(dict(SourceGroup=s, model=m, alpha=a, coverage=g.covered.mean(), below_lower=g.below_lower.mean(), relative_width=g.relative_width.mean(), unbounded_fraction=g.unbounded.mean(), calibration_n=g.calibration_n.iloc[0], rank=g['rank'].iloc[0]))
    pd.DataFrame(rows).to_csv(OUT / 'uncertainty_summary.csv', index=False)
    pd.DataFrame(sources).to_csv(OUT / 'uncertainty_by_source.csv', index=False)

def mechanisms():
    t = pd.read_csv(ROOT / 'Data/all_eligible_raw.csv')
    elastic = []
    inv = []
    scenario = []
    pairrows = []
    strict_cols = ['SourceGroup', 'FRPType'] + [v for v in NUM if v != 'Tf']
    t['_MechanismMatchGroup'] = 'StrictControls_' + t.groupby(strict_cols, sort=True).ngroup().astype(str)
    t['_MechanismMatchKey'] = t[strict_cols].apply(lambda r: json.dumps(r.to_dict(), sort_keys=True), axis=1)
    t[['_MechanismMatchGroup', '_MechanismMatchKey', 'UniqueID', 'Tf']].to_csv(OUT / 'strict_mechanism_control_groups.csv', index=False)
    paths = sorted((ROOT / 'Results/core').glob('Main79_source_*/*/model.joblib'))
    for path in paths:
        meta = json.loads((path.parent / 'selection.json').read_text())
        ids = meta['test_ids']
        q = t.set_index('UniqueID').loc[ids].reset_index()
        f = joblib.load(path)
        lab = path.parent.name
        pred = predict(f, q)
        for variable in NUM:
            deriv = []
            for h in [0.001, 0.0001]:
                lo = q.copy()
                hi = q.copy()
                lo[variable] *= np.exp(-h)
                hi[variable] *= np.exp(h)
                deriv.append((np.log(predict(f, hi)) - np.log(predict(f, lo))) / (2 * h))
            for i, row in enumerate(q.itertuples()):
                elastic.append(dict(model=lab, UniqueID=row.UniqueID, SourceGroup=row.SourceGroup, variable=variable, elasticity_h1e3=deriv[0][i], elasticity_h1e4=deriv[1][i], difference=deriv[1][i] - deriv[0][i]))
            for delta in [-0.1, -0.05, 0.05, 0.1]:
                z = q.copy()
                z[variable] *= 1 + delta
                pv = predict(f, z)
                for i, row in enumerate(q.itertuples()):
                    scenario.append(dict(model=lab, UniqueID=row.UniqueID, SourceGroup=row.SourceGroup, variable=variable, input_fraction=delta, predicted_capacity_change_percent=100 * (pv[i] / pred[i] - 1)))
        for typ, factors in [('geometry', [0.5, 2.0]), ('stress', [0.5, 2.0]), ('membrane_area', [0.5, 2.0]), ('joint_moduli', [0.5, 2.0])]:
            for fac in factors:
                z = q.copy()
                expected = 1.0
                if typ == 'geometry':
                    z[['D', 'ts', 'L', 'Tf']] *= fac
                    expected = fac ** 2
                if typ == 'stress':
                    z[['fy', 'NativeFC', 'NativeF', 'Ef', 'Es']] *= fac
                    expected = fac
                if typ == 'membrane_area':
                    z['Tf'] *= fac
                    z[['NativeF', 'Ef']] /= fac
                if typ == 'joint_moduli':
                    z[['Ef', 'Es']] *= fac
                pv = predict(f, z)
                for i, row in enumerate(q.itertuples()):
                    inv.append(dict(model=lab, UniqueID=row.UniqueID, SourceGroup=row.SourceGroup, transformation=typ, factor=fac, prediction_ratio=pv[i] / pred[i], reference_ratio=expected, relative_identity_error=pv[i] / pred[i] / expected - 1))
        q['prediction'] = pred
        for group, g in q.groupby('_MechanismMatchGroup'):
            g = g.sort_values('Tf')
            levels = sorted(g.Tf.unique())
            for l1, l2 in zip(levels[:-1], levels[1:]):
                for (_, a), (_, b) in itertools.product(g[g.Tf == l1].iterrows(), g[g.Tf == l2].iterrows()):
                    obs = b.NuTest - a.NuTest
                    pre = b.prediction - a.prediction
                    pairrows.append(dict(model=lab, SourceGroup=a.SourceGroup, SeriesGroup=group, StrictMatchKey=a['_MechanismMatchKey'], from_id=a.UniqueID, to_id=b.UniqueID, from_Tf=a.Tf, to_Tf=b.Tf, observed_gain_kN=obs, predicted_gain_kN=pre, error_kN=pre - obs, abs_error_kN=abs(pre - obs), sign_agreement=np.sign(obs) == np.sign(pre)))
    e = pd.DataFrame(elastic)
    v = pd.DataFrame(inv)
    sc = pd.DataFrame(scenario)
    pairs = pd.DataFrame(pairrows)
    for name, data in [('elasticities', e), ('invariance_probes', v), ('deterministic_input_scenarios', sc), ('source_heldout_layer_increments', pairs)]:
        data.to_csv(OUT / (name + '.csv'), index=False)
    pairs.groupby('model').agg(n_pairs=('error_kN', 'size'), gain_MAE_kN=('abs_error_kN', 'mean'), gain_bias_kN=('error_kN', 'mean'), positive_predictions=('predicted_gain_kN', lambda x: int((x > 0).sum())), sign_agreement=('sign_agreement', 'mean')).reset_index().to_csv(OUT / 'increment_summary.csv', index=False)
    e.groupby(['model', 'variable']).agg(median_elasticity=('elasticity_h1e4', 'median'), min_elasticity=('elasticity_h1e4', 'min'), max_elasticity=('elasticity_h1e4', 'max'), negative_count=('elasticity_h1e4', lambda x: int((x < 0).sum())), max_step_difference=('difference', lambda x: float(abs(x).max()))).reset_index().to_csv(OUT / 'elasticity_summary.csv', index=False)
    v.groupby(['model', 'transformation']).agg(max_abs_identity_error=('relative_identity_error', lambda x: float(abs(x).max())), median_abs_identity_error=('relative_identity_error', lambda x: float(abs(x).median()))).reset_index().to_csv(OUT / 'invariance_summary.csv', index=False)
    h = pd.read_csv(ROOT / 'Data/all88_peak_sensitivity.csv')
    h = h[~h.UniqueID.isin(t.UniqueID)].copy()
    hr = []
    for path in sorted((ROOT / 'Results/full/Main79_full').glob('*/model.joblib')):
        f = joblib.load(path)
        p = predict(f, h)
        for i, row in enumerate(h.itertuples()):
            hr.append(dict(model=path.parent.name, UniqueID=row.UniqueID, observed_kN=row.NuTest, predicted_kN=p[i], APE_percent=100 * abs(p[i] / row.NuTest - 1), previously_exposed=True))
    pd.DataFrame(hr).to_csv(OUT / 'Hu_endpoint_sensitivity.csv', index=False)
    curves = []
    for group, g in t.groupby('_MechanismMatchGroup'):
        if g.Tf.nunique() < 2:
            continue
        for lab in ['GPR_Membrane6_N']:
            f = joblib.load(ROOT / f'Results/core/Main79_source_{g.SourceGroup.iloc[0]}/{lab}/model.joblib')
            grid = np.linspace(g.Tf.min(), g.Tf.max(), 41)
            ct = pd.concat([g.iloc[[0]]] * len(grid), ignore_index=True)
            ct['Tf'] = grid
            cp = predict(f, ct)
            for xx, yy in zip(grid, cp):
                curves.append(dict(SeriesGroup=group, StrictMatchKey=g['_MechanismMatchKey'].iloc[0], SourceGroup=g.SourceGroup.iloc[0], FRPType=g.FRPType.iloc[0], model=lab, Tf_mm=xx, predicted_kN=yy, calculation_only=True))
    pd.DataFrame(curves).to_csv(OUT / 'engineering_thickness_curves.csv', index=False)
    for cohort, file in [('Main79', 'all_eligible_raw.csv'), ('CFRP68', 'CFRP68_raw.csv')]:
        ft = pd.read_csv(ROOT / 'Data' / file)
        n = fit_nnls(ft)
        p = ROOT / f'Results/full/{cohort}_full/MechNNLS_CSJ'
        p.mkdir(exist_ok=True)
        joblib.dump(n, p / 'model.joblib', compress=3)
        dump(p / 'coefficients.json', n)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    splits = []
    sources = []
    for mode in ['core', 'sourceaware']:
        p = pd.read_csv(ROOT / f'Results/{mode}/predictions.csv')
        p['sq_error'] = (p.predicted_kN - p.observed_kN) ** 2
        for (c, s, m), g in p.groupby(['cohort', 'scheme', 'model']):
            rows.append(dict(mode=mode, cohort=c, scheme=s, model=m, **metrics(g)))
        for (c, s, m, so), g in p.groupby(['cohort', 'scheme', 'model', 'SourceGroup']):
            sources.append(dict(mode=mode, cohort=c, scheme=s, model=m, SourceGroup=so, **metrics(g)))
        for (task, c, s, m), g in p.groupby(['task', 'cohort', 'scheme', 'model']):
            splits.append(dict(mode=mode, cohort=c, scheme=s, task=task, model=m, MAPE=g.APE_percent.mean()))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / 'summary.csv', index=False)
    pd.DataFrame(splits).to_csv(OUT / 'split_metrics.csv', index=False)
    pd.DataFrame(sources).to_csv(OUT / 'source_metrics.csv', index=False)
    parent = pd.read_csv(PARENT / 'Results/analysis/summary.csv')
    a = parent[(parent['mode'] == 'core') & parent.model.str.endswith(('Raw_N', 'Pi7_N', 'Membrane6_M'))]
    s['reference_method'] = 'Dimensional response reference'
    a = a.copy()
    a['reference_method'] = 'Mechanics response reference'
    pd.concat([a, s], ignore_index=True).to_csv(OUT / 'reference_comparison.csv', index=False)
    uncertainty()
    mechanisms()
if __name__ == '__main__':
    main()
