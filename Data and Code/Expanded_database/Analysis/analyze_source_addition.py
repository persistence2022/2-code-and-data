from pathlib import Path
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
import sys, json, hashlib, math, itertools
import numpy as np, pandas as pd, joblib
from analyze_expanded_learning import increment_rows
from kernel_reconstruction import independent_prediction
R = Path(__file__).resolve().parents[2]
E = R / 'Expanded_database'
O = E / 'Results/analysis'

def read(p):
    return pd.read_csv(p, float_precision='round_trip')
t = read(E / 'Data/experimental_database.csv')
original = t[t.Cohort.eq('Original experimental cohort')]
p = read(E / 'Results/source_addition/predictions.csv')
old = read(R / 'Comparison/Results/formal/predictions.csv')
old = old[old.scheme.eq('source')]
full = read(E / 'Results/formal/predictions.csv')
full = full[full.scheme.eq('source') & full.UniqueID.isin(original.UniqueID)]
checks = []
for mask, ref in [(0, old), (31, full)]:
    a = p[p['mask'].eq(mask)].set_index(['model', 'UniqueID']).predicted_kN.sort_index()
    b = ref.set_index(['model', 'UniqueID']).predicted_kN.sort_index()
    assert a.index.equals(b.index)
    err = float(abs(a - b).max())
    checks.append(dict(mask=mask, max_prediction_difference_kN=err))
    assert err < 0.001 if mask == 0 else err < 1e-08, checks
rows = []
for mask, pm in p.groupby('mask'):
    inc, _ = increment_rows(original, pm)
    for model, g in pm.groupby('model'):
        ig = inc[inc.model.eq(model)]
        rows.append(dict(mask=int(mask), model=model, sources_added=int(mask).bit_count(), capacity_specimen_MAPE_percent=g.APE_percent.mean(), capacity_source_MAPE_percent=g.groupby('SourceGroup').APE_percent.mean().mean(), gain_difference_MAE_kN=ig.absolute_gain_error_kN.mean(), gain_source_MAE_kN=ig.groupby('source').absolute_gain_error_kN.mean().mean()))
m = pd.DataFrame(rows)
m.to_csv(O / 'complete_source_addition_metrics.csv', index=False)
names = ['DengLi', 'Hu', 'Ostrowski2020', 'Xiong', 'Zeng']
effects = []
metrics = ['capacity_specimen_MAPE_percent', 'capacity_source_MAPE_percent', 'gain_difference_MAE_kN', 'gain_source_MAE_kN']
permutations = list(itertools.permutations(range(5)))
max_identity = 0.0
max_independent_attribution = 0.0
for model, g in m.groupby('model'):
    g = g.set_index('mask')
    for metric in metrics:
        vals = []
        for i, name in enumerate(names):
            value = 0.0
            for mask in range(32):
                if mask & 1 << i:
                    continue
                k = mask.bit_count()
                weight = math.factorial(k) * math.factorial(4 - k) / math.factorial(5)
                value += weight * (g.loc[mask, metric] - g.loc[mask | 1 << i, metric])
            changes = []
            for order in permutations:
                mask = sum((1 << j for j in order[:order.index(i)]))
                changes.append(g.loc[mask, metric] - g.loc[mask | 1 << i, metric])
            max_independent_attribution = max(max_independent_attribution, abs(value - np.mean(changes)))
            vals.append(value)
            effects.append(dict(model=model, metric=metric, added_source=name, error_reduction_contribution=value))
        max_identity = max(max_identity, abs(sum(vals) - (g.loc[0, metric] - g.loc[31, metric])))
assert max_identity < 1e-10 and max_independent_attribution < 1e-10
pd.DataFrame(effects).to_csv(O / 'source_addition_shapley.csv', index=False)
