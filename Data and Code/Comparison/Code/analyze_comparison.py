from pathlib import Path
import json, itertools, hashlib
import numpy as np, pandas as pd, joblib
from learning import predict
from route_features import NUM
R = Path(__file__).resolve().parents[1]
O = R / 'Results/analysis'
O.mkdir(parents=True, exist_ok=True)

def metrics(g):
    u = g.groupby('UniqueID', sort=False).agg(ape=('APE_percent', 'mean'), signed=('signed_percent', 'mean'), mse=('sq_error', 'mean'), source=('SourceGroup', 'first'), series=('SeriesGroup', 'first'))
    return dict(N_records=len(u), N_appearances=len(g), N_series=u.series.nunique(), N_sources=u.source.nunique(), MAPE=u.ape.mean(), P90_APE=u.ape.quantile(0.9), source_equal_MAPE=u.groupby('source').ape.mean().mean(), series_equal_MAPE=u.groupby('series').ape.mean().mean(), RMSE_kN=np.sqrt(u.mse.mean()), bias_percent=u.signed.mean(), max_over_percent=g.signed_percent.max(), max_under_percent=g.signed_percent.min())

def table_metrics(p, keys):
    return pd.DataFrame([dict(zip(keys, key if isinstance(key, tuple) else (key,)), **metrics(g)) for key, g in p.groupby(keys)])

def analyze_verified(expected_paths):
    p = pd.read_csv(R / 'Results/formal/predictions.csv')
    p['sq_error'] = (p.predicted_kN - p.observed_kN) ** 2
    assert not p.duplicated(['task', 'model', 'UniqueID']).any()
    summary = table_metrics(p, ['scheme', 'model'])
    summary.to_csv(O / 'hierarchical_summary.csv', index=False)
    table_metrics(p, ['scheme', 'model', 'SourceGroup']).to_csv(O / 'source_summary.csv', index=False)
    table_metrics(p, ['scheme', 'model', 'FRPType']).to_csv(O / 'material_summary.csv', index=False)
    table_metrics(p, ['scheme', 'model', 'material_seen']).to_csv(O / 'seen_material_summary.csv', index=False)
    table_metrics(p, ['task', 'scheme', 'model']).to_csv(O / 'split_metrics.csv', index=False)
    unique = p.groupby(['scheme', 'model', 'UniqueID']).agg(APE_percent=('APE_percent', 'mean'), signed_percent=('signed_percent', 'mean'), appearances=('task', 'size'), SourceGroup=('SourceGroup', 'first'), SeriesGroup=('SeriesGroup', 'first')).reset_index()
    unique.to_csv(O / 'record_equal_errors.csv', index=False)
    design = []
    for task, g in p[p.model == 'GPR_Raw_N'].groupby('task'):
        row = g.iloc[0]
        design.append(dict(task=task, scheme=row.scheme, train_n=row.train_n, test_n=row.test_n, train_series=row.training_series, test_series=row.test_series, seen_series_test_records=int(g.series_seen.sum()), seen_material_test_records=int(g.material_seen.sum()), seen_source_test_records=int(g.source_seen.sum())))
    pd.DataFrame(design).to_csv(O / 'split_design.csv', index=False)
    old = []
    for path in [R / 'Baseline/Results/core/predictions.csv', R / 'Baseline/Extensions/membrane_reference/Results/core/predictions.csv']:
        q = pd.read_csv(path)
        q = q[(q.cohort == 'Main79') & q.model.isin(p.model.unique())].copy()
        q['task'] = q.task.str.replace('Main79_random_', 'record_', regex=False).str.replace('Main79_source_', 'source_', regex=False)
        old.append(q)
    old = pd.concat(old, ignore_index=True)
    shared = p[p.scheme.isin(['record', 'source'])].merge(old[['task', 'model', 'UniqueID', 'observed_kN', 'predicted_kN', 'APE_percent', 'signed_percent']], on=['task', 'model', 'UniqueID'], validate='one_to_one', suffixes=('_hierarchical', '_representation'))
    assert len(shared) == len(p[p.scheme.isin(['record', 'source'])])
    assert np.max(abs(shared.observed_kN_hierarchical - shared.observed_kN_representation)) == 0
    shared['delta_APE'] = shared.APE_percent_hierarchical - shared.APE_percent_representation
    shared.to_csv(O / 'paired_inner_policy_predictions.csv', index=False)
    comparisons = []
    for (scheme, model), g in shared.groupby(['scheme', 'model']):
        u = g.groupby('UniqueID').agg(old=('APE_percent_representation', 'mean'), new=('APE_percent_hierarchical', 'mean'), SourceGroup=('SourceGroup', 'first'), SeriesGroup=('SeriesGroup', 'first'))
        split = g.groupby('task').delta_APE.mean()
        comparisons.append(dict(scheme=scheme, model=model, records=len(u), representation_MAPE=u.old.mean(), hierarchical_MAPE=u.new.mean(), delta_MAPE=(u.new - u.old).mean(), representation_P90=u.old.quantile(0.9), hierarchical_P90=u.new.quantile(0.9), representation_source_equal=u.groupby('SourceGroup').old.mean().mean(), hierarchical_source_equal=u.groupby('SourceGroup').new.mean().mean(), paired_split_wins=int((split < 0).sum()), paired_splits=len(split)))
    paired = pd.DataFrame(comparisons)
    paired.to_csv(O / 'paired_inner_policy_summary.csv', index=False)
    decisions = []
    for model, g in paired.groupby('model'):
        rec = g[g.scheme == 'record'].iloc[0]
        src = g[g.scheme == 'source'].iloc[0]
        decisions.append(dict(model=model, record_MAPE_no_worse=bool(rec.hierarchical_MAPE <= rec.representation_MAPE + 1e-08), record_P90_no_worse=bool(rec.hierarchical_P90 <= rec.representation_P90 + 1e-08), source_MAPE_no_worse=bool(src.hierarchical_MAPE <= src.representation_MAPE + 1e-08), source_P90_no_worse=bool(src.hierarchical_P90 <= src.representation_P90 + 1e-08), source_equal_no_worse=bool(src.hierarchical_source_equal <= src.representation_source_equal + 1e-08)))
    for d in decisions:
        d['uniformly_no_worse'] = all((v for k, v in d.items() if k != 'model'))
    pd.DataFrame(decisions).to_csv(O / 'inner_policy_decisions.csv', index=False)
    t = pd.read_csv(R / 'Data/main79.csv')
    cols = ['SourceGroup', 'FRPType'] + [v for v in NUM if v != 'Tf']
    t['strict_group'] = 'Strict_' + t.groupby(cols, sort=True).ngroup().astype(str)
    pairs = []
    for model, mp in p[p.scheme == 'source'].groupby('model'):
        q = t.merge(mp[['UniqueID', 'predicted_kN']], on='UniqueID', validate='one_to_one')
        for group, g in q.groupby('strict_group'):
            levels = sorted(g.Tf.unique())
            for a, b in zip(levels[:-1], levels[1:]):
                for (_, x), (_, y) in itertools.product(g[g.Tf == a].iterrows(), g[g.Tf == b].iterrows()):
                    obs = y.NuTest - x.NuTest
                    pre = y.predicted_kN - x.predicted_kN
                    pairs.append(dict(model=model, strict_group=group, SourceGroup=x.SourceGroup, from_id=x.UniqueID, to_id=y.UniqueID, observed_gain_kN=obs, predicted_gain_kN=pre, error_kN=pre - obs, abs_error_kN=abs(pre - obs), sign_correct=bool(np.sign(pre) == np.sign(obs))))
    pairs = pd.DataFrame(pairs)
    assert set(pairs.groupby('model').size()) == {37}
    pairs.to_csv(O / 'strict_gain_predictions.csv', index=False)
    gain = []
    for m, g in pairs.groupby('model'):
        gain.append(dict(model=m, pairs=len(g), physical_specimens=len(set(g.from_id) | set(g.to_id)), strict_groups=g.strict_group.nunique(), sources=g.SourceGroup.nunique(), pair_MAE_kN=g.abs_error_kN.mean(), group_equal_MAE_kN=g.groupby('strict_group').abs_error_kN.mean().mean(), source_equal_MAE_kN=g.groupby('SourceGroup').abs_error_kN.mean().mean(), bias_kN=g.error_kN.mean(), sign_correct=int(g.sign_correct.sum())))
    pd.DataFrame(gain).to_csv(O / 'strict_gain_summary.csv', index=False)
    h = pd.read_csv(R / 'Baseline/Data/all88_peak_sensitivity.csv')
    h = h[~h.UniqueID.isin(t.UniqueID)].copy()
    assert len(h) == 9
    hr = []
    full = []
    for model in sorted(p.model.unique()):
        path = R / 'Results/formal/full79' / model
        f = joblib.load(path / 'model.joblib')
        hp = predict(f, h)
        for row, pred in zip(h.itertuples(), hp):
            hr.append(dict(model=model, UniqueID=row.UniqueID, observed_kN=row.NuTest, predicted_kN=pred, APE_percent=abs(pred / row.NuTest - 1) * 100))
        meta = json.loads((path / 'selection.json').read_text())
        full.append(dict(model=model, selected_params=meta['selected_trial']['params'], inner_score=meta['selected_trial']['value'], diagnostics=f['diagnostics'], training_ids=f['train_ids']))
    pd.DataFrame(hr).to_csv(O / 'Hu9_diagnostic.csv', index=False)
    (O / 'full_model_parameters.json').write_text(json.dumps(full, indent=2), encoding='utf-8')
    coverage = []
    for scheme, g in p[p.model == 'GPR_Raw_N'].groupby('scheme'):
        ids = set(g.UniqueID)
        coverage.append(dict(scheme=scheme, records=len(ids), series=g.SeriesGroup.nunique(), appearances=len(g), not_tested=sorted(set(t.UniqueID) - ids)))
    warnings = []
    for path in sorted((Path(folder).parent / 'selection.json' for folder in expected_paths)):
        meta = json.loads(path.read_text())
        ledger = json.loads(path.with_name('trials.json').read_text())
        warnings.append(dict(task=meta['job']['task'], model=meta['job']['kind'] + '_' + meta['job']['view'], candidates=len(ledger), failed_trials=sum((r['outcome'] != 'complete' for r in ledger)), warning_trials=sum((r['warnings'] > 0 for r in ledger)), selected_warnings=len(meta['selected_warnings'])))
    warn = pd.DataFrame(warnings)
    assert len(warn) == 188
    warn.to_csv(O / 'optimization_record.csv', index=False)
    out = dict(status='PASS', data_records=79, coverage=coverage, formal_searches=188, candidate_trials=int(warn.candidates.sum()), failed_trials=int(warn.failed_trials.sum()), selected_fits_with_warnings=int((warn.selected_warnings > 0).sum()), warning_trials=int(warn.warning_trials.sum()), paired_policy_test_appearances=len(shared), strict_observed_pairs_per_model=37, contribution='Separate levels of validation and decompose mechanics-reference effects; report measured contrasts without treating dependent splits or adjacent differences as new independent experiments.')
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))
    print(json.dumps(out))

def main():
    analyze_verified(sorted((R / 'Results/formal').glob('*/*/model.joblib')))
if __name__ == '__main__':
    main()
