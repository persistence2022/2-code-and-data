from pathlib import Path
import os, sys, json, collections, itertools
for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
import numpy as np, pandas as pd, joblib
from materials import C, D
R = C / 'Expanded_database'
O = C / 'Comparison'
sys.path.insert(0, str(R / 'Analysis'))
from kernel_reconstruction import independent_prediction
from learning import predict

def tab(p, fmt='round_trip'):
    return pd.read_csv(p, float_precision=fmt)
data = tab(R / 'Data/experimental_database.csv').set_index('UniqueID', drop=False)
orig = tab(O / 'Data/main79.csv', None).set_index('UniqueID', drop=False)
new = data[~data.UniqueID.isin(orig.UniqueID)].copy()
assert len(new) == 36 and (not set(new.SourceGroup) & set(orig.SourceGroup))
gains = tab(C / 'Information_Assessment/Results/mechanical_training_increments.csv')
pa = tab(R / 'Results/source_addition/predictions.csv')
fixed = tab(C / 'Frozen_transfer/Results/external_capacity_errors.csv')
models = sorted(pa.model.unique())
eo = tab(R / 'Results/analysis/complete_source_addition_metrics.csv')
gt = gains[gains.source.isin(new.SourceGroup)]

def testinc(ix, z):
    a = []
    for row in ix.itertuples():
        lo = row.lower_ids.split('|')
        hi = row.upper_ids.split('|')
        q0 = z.loc[lo].mean()
        q1 = z.loc[hi].mean()
        y0 = data.loc[lo, 'NuTest'].mean()
        y1 = data.loc[hi, 'NuTest'].mean()
        assert abs(y1 - y0 - row.observed_gain_kN) < 1e-08
        a.append(dict(source=row.source, group=row.group, idx=row.adjacent_index, observed=y1 - y0, predicted=q1 - q0, difference=q1 - q0 - (y1 - y0), absolute_error=abs(q1 - q0 - (y1 - y0)), e0=q0 - y0, e1=q1 - y1))
    return pd.DataFrame(a)
out = []
inc = []
results = []
assert len(gt) == 11 and gt.group.nunique() == 6
for model in models:
    fit = joblib.load(O / 'Results/formal/full79' / model / 'model.joblib')
    assert list(fit['train_ids']) == orig.UniqueID.tolist()
    q, info, _, _ = independent_prediction(fit, orig, new)
    q2 = predict(fit, new)
    assert max(abs(q2 - q)) < 1e-05
    z = pd.Series(q2, index=new.index)
    external = fixed[(fixed.Campaign == 'Ostrowski2020') & (fixed.Model == model)].set_index('UniqueID')
    assert max(abs(z.loc[external.index] - external.Prediction_kN)) < 1e-06
    f = testinc(gt, z)
    f['model'] = model
    inc.append(f)
    a = new[['UniqueID', 'SourceGroup', 'NuTest', 'Tf', 'FRPType']].copy()
    a['model'] = model
    a['prediction_kN'] = z
    a['absolute_error'] = abs(z - a.NuTest)
    a['ape'] = 100 * a.absolute_error / a.NuTest
    out.append(a)
    for s in ['all', 'other_four'] + sorted(new.SourceGroup.unique()):
        c = a if s == 'all' else a[a.SourceGroup != 'Ostrowski2020'] if s == 'other_four' else a[a.SourceGroup == s]
        g = f if s == 'all' else f[f.source != 'Ostrowski2020'] if s == 'other_four' else f[f.source == s]
        results.append(dict(model=model, programme=s, specimens=len(c), capacity_MAE=c.absolute_error.mean(), capacity_MAPE=c.ape.mean(), source_MAPE=c.groupby('SourceGroup').ape.mean().mean(), gains=len(g), groups=g.group.nunique(), gain_MAE=g.absolute_error.mean(), source_gain_MAE=g.groupby('source').absolute_error.mean().mean(), positive=(g.predicted > 0).sum()))
summary = pd.DataFrame(results)
pd.concat(out).to_csv(D / 'fixed79_additional_predictions.csv', index=False, encoding='utf-8-sig')
pd.concat(inc).to_csv(D / 'fixed79_additional_gains.csv', index=False, encoding='utf-8-sig')
summary.to_csv(D / 'fixed79_additional_summary.csv', index=False, encoding='utf-8-sig')
ini = gains[~gains.source.isin(new.SourceGroup)]
ids = sorted(set(ini.lower_ids) | set(ini.upper_ids))
assert len(ids) == 63 and len(ini) == 37
allrows = []
pairs = []
source_names = ['DengLi', 'Hu', 'Ostrowski2020', 'Xiong', 'Zeng']
for (k, m), t in pa.groupby(['mask', 'model']):
    z = t.set_index('UniqueID').predicted_kN
    assert len(z) == 79
    f = testinc(ini, z)
    mae = f.absolute_error.mean()
    err = abs(z.loc[ids] - data.loc[ids, 'NuTest'])
    true = t.NuTest.to_numpy()
    mape = 100 * np.mean(abs(t.predicted_kN.to_numpy() / true - 1))
    row = eo[(eo['mask'] == k) & (eo.model == m)].iloc[0]
    assert abs(mae - row.gain_difference_MAE_kN) < 1e-07 and abs(mape - row.capacity_specimen_MAPE_percent) < 1e-07
    a = (f.e0 + f.e1) / 2
    b = (f.e1 - f.e0) / 2
    abs_ep = np.mean((abs(f.e0) + abs(f.e1)) / 2)
    assert abs(np.mean(np.maximum(abs(a), abs(b))) - abs_ep) < 1e-07
    allrows.append(dict(mask=k, added_sources='|'.join((s for i, s in enumerate(source_names) if k >> i & 1)), model=m, all79_MAPE=mape, matched63_MAE=err.mean(), paired74_MAE=abs_ep, gain37_MAE=mae, common_MSE_pct=100 * np.mean(a * a) / (np.mean(a * a) + np.mean(b * b)), max_gain_error=max(f.absolute_error)))
a = pd.DataFrame(allrows)
a.to_csv(D / 'training_composition.csv', index=False, encoding='utf-8-sig')
for family in ('GPR', 'KRR'):
    v = a[a.model == family + '_Membrane6_N'].set_index('mask')
    u = a[a.model == family + '_Raw_N'].set_index('mask')
    for k in v.index:
        cap = v.loc[k, 'matched63_MAE'] - u.loc[k, 'matched63_MAE']
        gain = v.loc[k, 'gain37_MAE'] - u.loc[k, 'gain37_MAE']
        pairs.append(dict(family=family, mask=k, added_sources=v.loc[k, 'added_sources'], cap_difference=cap, gain_difference=gain, membrane_better_capacity=cap < 0, membrane_better_gain=gain < 0, ranking_reversal=cap * gain < 0))
df = pd.DataFrame(pairs)
df.to_csv(D / 'ranking_reversals.csv', index=False, encoding='utf-8-sig')
eff = []
ref = tab(R / 'Results/analysis/source_addition_shapley.csv')
for model, sub in a.groupby('model'):
    for metric, stored in [('all79_MAPE', 'capacity_specimen_MAPE_percent'), ('gain37_MAE', 'gain_difference_MAE_kN'), ('matched63_MAE', '')]:
        target = sub.set_index('mask')[metric]
        for i, s in enumerate(source_names):
            res = []
            for seq in itertools.permutations(range(5)):
                idx = sum((1 << x for x in seq[:seq.index(i)]))
                res.append(target.loc[idx] - target.loc[idx | 1 << i])
            if stored:
                check = ref[(ref.model == model) & (ref.metric == stored) & (ref.added_source == s)].iloc[0]
                assert abs(np.mean(res) - check.error_reduction_contribution) < 1e-07
            eff.append(dict(model=model, metric=metric, source=s, average_reduction=np.mean(res), min_reduction=min(res), max_reduction=max(res), favourable_orders=sum(np.array(res) > 0)))
pd.DataFrame(eff).to_csv(D / 'training_effects.csv', index=False, encoding='utf-8-sig')
