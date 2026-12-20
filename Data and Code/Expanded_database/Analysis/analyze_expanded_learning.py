from pathlib import Path
import sys, json, itertools
import numpy as np
import pandas as pd
R = Path(__file__).resolve().parents[2]
E = R / 'Expanded_database'
sys.path.insert(0, str(E / 'Code'))
from route_learning_reference import dump
from learning import predict
import joblib

def read_csv(*args, **kwargs):
    kwargs.setdefault('float_precision', 'round_trip')
    return pd.read_csv(*args, **kwargs)

def capacity(g):
    e = g.predicted_kN.to_numpy() - g.NuTest.to_numpy()
    a = 100 * abs(e / g.NuTest.to_numpy())
    return dict(n=len(g), MAE_kN=float(abs(e).mean()), MAPE_percent=float(a.mean()), bias_kN=float(e.mean()), P90_APE_percent=float(np.quantile(a, 0.9)), RMSE_kN=float(np.sqrt(np.mean(e ** 2))))

def increment_rows(t, p):
    keys = ['SourceGroup', 'FRPType', 'D', 'ts', 'L', 'fy', 'NativeFC', 'NativeF', 'Ef', 'Es']
    out = []
    allgroups = []
    for num, (key, g) in enumerate(t.groupby(keys, sort=True, dropna=False)):
        if g.Tf.nunique() < 2:
            continue
        levels = sorted(g.Tf.unique())
        gid = 'control_' + str(num + 1)
        allgroups.append(dict(group=gid, source=key[0], specimens=len(g), levels=len(levels), increments=len(levels) - 1, ids='|'.join(g.UniqueID)))
        for model, mp in p.groupby('model'):
            pred = mp.set_index('UniqueID').predicted_kN
            for low, high in zip(levels[:-1], levels[1:]):
                a = g[g.Tf == low]
                b = g[g.Tf == high]
                ylo = a.NuTest.mean()
                yhi = b.NuTest.mean()
                plo = pred.loc[a.UniqueID].mean()
                phi = pred.loc[b.UniqueID].mean()
                obs = yhi - ylo
                est = phi - plo
                out.append(dict(model=model, source=key[0], group=gid, FRPType=key[1], Tf_low=low, Tf_high=high, n_low=len(a), n_high=len(b), low_ids='|'.join(a.UniqueID), high_ids='|'.join(b.UniqueID), observed_low_kN=ylo, observed_high_kN=yhi, predicted_low_kN=plo, predicted_high_kN=phi, observed_gain_kN=obs, predicted_gain_kN=est, error_low_kN=plo - ylo, error_high_kN=phi - yhi, error_gain_kN=est - obs, absolute_gain_error_kN=abs(est - obs), correct_direction=bool(np.sign(obs) == np.sign(est))))
    return (pd.DataFrame(out), pd.DataFrame(allgroups))

def main():
    out = E / 'Results/analysis'
    out.mkdir(exist_ok=True)
    t = read_csv(E / 'Data/experimental_database.csv')
    p = read_csv(E / 'Results/formal/predictions.csv')
    s = p[p.scheme == 'source'].copy()
    assert all((g.UniqueID.is_unique and set(g.UniqueID) == set(t.UniqueID) for _, g in s.groupby('model')))
    metrics = []
    for (model, source), g in s.groupby(['model', 'SourceGroup']):
        metrics.append(dict(model=model, source=source, **capacity(g)))
    sm = pd.DataFrame(metrics)
    sm.to_csv(out / 'capacity_by_source.csv', index=False)
    pooled = []
    for model, g in s.groupby('model'):
        d = capacity(g)
        d['source_equal_MAPE_percent'] = sm[sm.model == model].MAPE_percent.mean()
        pooled.append(dict(model=model, **d))
    pd.DataFrame(pooled).to_csv(out / 'capacity_overall.csv', index=False)
    inc, groups = increment_rows(t, s)
    inc.to_csv(out / 'matched_increment_predictions.csv', index=False)
    groups.to_csv(out / 'matched_control_groups.csv', index=False)
    im = inc.groupby(['model', 'source']).agg(n=('error_gain_kN', 'size'), MAE_kN=('absolute_gain_error_kN', 'mean'), bias_kN=('error_gain_kN', 'mean'), direction_fraction=('correct_direction', 'mean')).reset_index()
    im.to_csv(out / 'increment_by_source.csv', index=False)
    io = inc.groupby('model').agg(n=('error_gain_kN', 'size'), MAE_kN=('absolute_gain_error_kN', 'mean'), bias_kN=('error_gain_kN', 'mean'), direction_fraction=('correct_direction', 'mean')).reset_index()
    io['source_equal_MAE_kN'] = io.model.map(im.groupby('model').MAE_kN.mean())
    io.to_csv(out / 'increment_overall.csv', index=False)
    assert np.allclose(inc.error_gain_kN, inc.error_high_kN - inc.error_low_kN, rtol=0, atol=2e-12)
    oldbase = R / 'Comparison'
    old = read_csv(oldbase / 'Results/formal/predictions.csv')
    old = old[old.scheme == 'source']
    old = old.rename(columns={'observed_kN': 'NuTest'})
    original = t[t.Cohort == 'Original experimental cohort']
    pairs = []
    sourcepairs = []
    for model, g in s.groupby('model'):
        a = g[g.UniqueID.isin(original.UniqueID)].set_index('UniqueID').sort_index()
        b = old[old.model == model].set_index('UniqueID').sort_index()
        assert list(a.index) == list(b.index)
        assert np.array_equal(a.NuTest.to_numpy(), b.NuTest.to_numpy())
        for uid in a.index:
            ar = a.loc[uid]
            br = b.loc[uid]
            pairs.append(dict(UniqueID=uid, model=model, source=ar.SourceGroup, observed_kN=ar.NuTest, original_prediction_kN=br.predicted_kN, expanded_prediction_kN=ar.predicted_kN, original_APE_percent=100 * abs(br.predicted_kN / ar.NuTest - 1), expanded_APE_percent=100 * abs(ar.predicted_kN / ar.NuTest - 1)))
        for src, gg in a.groupby('SourceGroup'):
            oldg = b.loc[gg.index]
            om = capacity(oldg)
            nm = capacity(gg)
            sourcepairs.append(dict(model=model, source=src, n=len(gg), original_MAPE_percent=om['MAPE_percent'], expanded_MAPE_percent=nm['MAPE_percent'], original_MAE_kN=om['MAE_kN'], expanded_MAE_kN=nm['MAE_kN']))
    pairs = pd.DataFrame(pairs)
    pairs['APE_reduction_pp'] = pairs.original_APE_percent - pairs.expanded_APE_percent
    pairs.to_csv(out / 'original79_paired_predictions.csv', index=False)
    sp = pd.DataFrame(sourcepairs)
    sp.to_csv(out / 'original79_capacity_by_source.csv', index=False)
    pi = pairs.groupby('model').agg(original_MAPE_percent=('original_APE_percent', 'mean'), expanded_MAPE_percent=('expanded_APE_percent', 'mean')).reset_index()
    pi['relative_reduction_percent'] = 100 * (1 - pi.expanded_MAPE_percent / pi.original_MAPE_percent)
    pi.to_csv(out / 'original79_capacity_change.csv', index=False)
    originc, _ = increment_rows(original, old)
    newinc, _ = increment_rows(original, s)
    oldma = originc.groupby('model').absolute_gain_error_kN.mean()
    newma = newinc.groupby('model').absolute_gain_error_kN.mean()
    pd.DataFrame(dict(original_MAE_kN=oldma, expanded_MAE_kN=newma, relative_reduction_percent=100 * (1 - newma / oldma))).to_csv(out / 'original37_increment_change.csv')
    rp = p[p.scheme == 'series']
    rs = rp.groupby(['model', 'UniqueID']).agg(APE_percent=('APE_percent', 'mean'), appearances=('task', 'size')).reset_index()
    rs.to_csv(out / 'series_record_errors.csv', index=False)
    rs.groupby('model').agg(tested_records=('UniqueID', 'size'), appearances=('appearances', 'sum'), MAPE_percent=('APE_percent', 'mean')).to_csv(out / 'series_overall.csv')
    dump(out / 'analysis_summary.json', dict(specimens=len(t), sources=t.SourceGroup.nunique(), series=t.SeriesGroup.nunique(), additional_specimens=int((t.Cohort != 'Original experimental cohort').sum()), increment_groups=len(groups), adjacent_increments=int(groups.increments.sum()), increment_sources=int(groups.source.nunique()), capacity=pooled, increments=io.to_dict('records'), data_expansion=pi.to_dict('records'), conditional_literature_records='Liu2009 stability-series short controls retained separately because cube dimensions were not reported'))
    print((out / 'analysis_summary.json').read_text())
if __name__ == '__main__':
    main()
