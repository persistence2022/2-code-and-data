from pathlib import Path
import json, itertools
import numpy as np, pandas as pd, joblib
from route_features import NUM, physical, fit_nnls
from route_learning import predict, dump
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'Results/analysis'

def metrics(g):
    u = g.groupby('UniqueID', sort=False).agg(ape=('APE_percent', 'mean'), signed=('signed_percent', 'mean'), mse=('sq_error', 'mean'), source=('SourceGroup', 'first'))
    return dict(N_records=len(u), N_appearances=len(g), MAPE=float(u.ape.mean()), P90_APE=float(np.quantile(u.ape, 0.9)), source_equal_MAPE=float(u.groupby('source').ape.mean().mean()), RMSE_kN=float(np.sqrt(u.mse.mean())), bias_percent=float(u.signed.mean()), max_over_percent=float(g.signed_percent.max()), max_under_percent=float(g.signed_percent.min()))

def summarize():
    rows = []
    splits = []
    source = []
    for mode in ['core', 'sourceaware', 'quality']:
        p = pd.read_csv(ROOT / f'Results/{mode}/predictions.csv')
        p['sq_error'] = (p.predicted_kN - p.observed_kN) ** 2
        if mode == 'core':
            q = p[p.model == 'MechNNLS_CSJ'].copy()
            t = pd.read_csv(ROOT / 'Data/all_eligible_raw.csv')
            mp = dict(zip(t.UniqueID, physical(t)['M']))
            q['model'] = 'Reference_M'
            q['predicted_kN'] = q.UniqueID.map(mp)
            q['signed_percent'] = 100 * (q.predicted_kN / q.observed_kN - 1)
            q['APE_percent'] = abs(q.signed_percent)
            q['sq_error'] = (q.predicted_kN - q.observed_kN) ** 2
            p = pd.concat([p, q], ignore_index=True)
        p.to_csv(OUT / f'{mode}_predictions_with_reference.csv', index=False)
        for (c, s, m), g in p.groupby(['cohort', 'scheme', 'model']):
            rows.append(dict(mode=mode, cohort=c, scheme=s, model=m, **metrics(g)))
        for (task, c, s, m), g in p.groupby(['task', 'cohort', 'scheme', 'model']):
            splits.append(dict(mode=mode, cohort=c, scheme=s, task=task, model=m, MAPE=g.APE_percent.mean(), P90_APE=g.APE_percent.quantile(0.9), RMSE_kN=np.sqrt(g.sq_error.mean())))
        for (c, s, m, so), g in p.groupby(['cohort', 'scheme', 'model', 'SourceGroup']):
            source.append(dict(mode=mode, cohort=c, scheme=s, model=m, SourceGroup=so, **metrics(g)))
    summ = pd.DataFrame(rows)
    sp = pd.DataFrame(splits)
    summ.to_csv(OUT / 'summary.csv', index=False)
    sp.to_csv(OUT / 'split_metrics.csv', index=False)
    pd.DataFrame(source).to_csv(OUT / 'source_metrics.csv', index=False)
    ablations = [('Raw_N', 'Raw_M'), ('Raw_M', 'Pi9_M'), ('Pi9_M', 'Pi7_M'), ('Pi7_N', 'Pi7_M'), ('Pi7_M', 'Membrane6_M'), ('Membrane6_M', 'Compact5_M')]
    changes = []
    decisions = []
    for family in ['GPR', 'KRR']:
        for a, b in ablations:
            no_worse = []
            for cohort, scheme in [('Main79', 'random'), ('CFRP68', 'random'), ('Main79', 'source')]:
                sub = sp[(sp['mode'] == 'core') & (sp.cohort == cohort) & (sp.scheme == scheme)]
                piv = sub.pivot(index='task', columns='model', values='MAPE')
                diff = piv[family + '_' + b] - piv[family + '_' + a]
                sa = summ[(summ['mode'] == 'core') & (summ.cohort == cohort) & (summ.scheme == scheme)].set_index('model')
                r1, r2 = (sa.loc[family + '_' + a], sa.loc[family + '_' + b])
                delta = float(r2.MAPE - r1.MAPE)
                dp = float(r2.P90_APE - r1.P90_APE)
                ds = float(r2.source_equal_MAPE - r1.source_equal_MAPE)
                changes.append(dict(family=family, from_view=a, to_view=b, cohort=cohort, scheme=scheme, delta_MAPE=delta, delta_P90=dp, delta_source_equal=ds, paired_mean_delta=diff.mean(), paired_wins=int((diff < 0).sum()), paired_n=len(diff)))
                no_worse.append(delta <= 1e-08 and dp <= 1e-08 if scheme == 'random' else ds <= 1e-08)
            decisions.append(dict(family=family, from_view=a, to_view=b, uniformly_no_worse=all(no_worse)))
    pd.DataFrame(changes).to_csv(OUT / 'prespecified_ablation_effects.csv', index=False)
    pd.DataFrame(decisions).to_csv(OUT / 'ablation_decisions.csv', index=False)
    budget = []
    warn = []
    for mode in ['core', 'full', 'sourceaware', 'quality', 'uq']:
        for p in sorted((ROOT / 'Results' / mode).glob('*/*/trials.json')):
            tr = json.loads(p.read_text())
            meta = json.loads((p.parent / 'selection.json').read_text())
            j = meta['job']
            if not tr:
                continue
            vals = np.minimum.accumulate([r['value'] for r in tr])
            for n in [8, 16, 24, 32]:
                budget.append(dict(mode=mode, cohort=j['cohort'], scheme=j['scheme'], task=j['task'], model=j['kind'] + '_' + j['view'], trials=n, best_inner_MAPE=float(vals[n - 1])))
            warn.append(dict(mode=mode, task=j['task'], model=j['kind'] + '_' + j['view'], n_trials=len(tr), failed_trials=sum((r['outcome'] != 'complete' for r in tr)), warning_trials=sum((r['warnings'] > 0 for r in tr)), selected_warning_count=len(meta['selected_warnings'])))
    pd.DataFrame(budget).to_csv(OUT / 'optimization_budget.csv', index=False)
    pd.DataFrame(warn).to_csv(OUT / 'optimization_warnings.csv', index=False)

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
        for lab in ['GPR_Raw_N', 'GPR_Membrane6_M', 'GPR_Compact5_M']:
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

def matched_baselines():
    p = pd.read_csv(OUT / 'core_predictions_with_reference.csv')
    p = p[(p.cohort == 'Main79') & (p.scheme == 'source')]
    b = pd.read_csv(ROOT / 'Results/published_baselines/predictions_long.csv')
    out = []
    for name, g in b[b.Eligible].groupby('Model'):
        ids = set(g.UniqueID)
        g = g.copy()
        g['APE_percent'] = abs(g.RelativeError_pct)
        g['signed_percent'] = g.RelativeError_pct
        g['sq_error'] = (g.Predicted_kN - g.Observed_kN) ** 2
        out.append(dict(coverage_formula=name, model=name, **metrics(g)))
        for m, z in p[p.UniqueID.isin(ids)].groupby('model'):
            out.append(dict(coverage_formula=name, model=m, **metrics(z)))
    pd.DataFrame(out).to_csv(OUT / 'published_matched_comparisons.csv', index=False)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summarize()
    uncertainty()
    mechanisms()
    matched_baselines()
if __name__ == '__main__':
    main()
