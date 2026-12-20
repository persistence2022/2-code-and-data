from materials import *
import numpy as np
adj = rd(C / 'Information_Assessment/Results/mechanical_training_increments.csv')
f = rd(D / 'fixed79_additional_predictions.csv')
models = sorted({p['model'] for p in f})
p = {(x['model'], x['UniqueID']): float(x['prediction_kN']) for x in f}
meas = {x['UniqueID']: float(x['NuTest']) for x in f}
sources = {x['SourceGroup'] for x in f}
sets = [r for r in adj if r['source'] in sources]
old = [r for r in adj if r['source'] not in sources]
names = ['minimum', 'excess', 'insufficient', 'rejected', 'sufficient']
s = Counter((r['source'] for r in old))
u = Counter((r['group'] for r in old))
groups = {k: len(set((r['group'] for r in old if r['source'] == k))) for k in s}
w = np.array([1 / len(s) / groups[r['source']] / u[r['group']] for r in old])
x = np.array([float(r['normalized_mechanical_gain']) for r in old])
y = np.array([float(r['normalized_observed_gain']) for r in old])
assert np.isclose(w.sum(), 1) and len(old) == 37 and (len(s) == 5)
sl = {'Mean_ratio': sum(w * y / x), 'Mechanical_calibrated': sum(w * x * y) / sum(w * x * x)}
out = []
for g in sorted(set((r['group'] for r in sets))):
    sg = sorted([r for r in sets if r['group'] == g], key=lambda v: int(v['adjacent_index']))
    ids = [sg[0]['lower_ids']] + [r['upper_ids'] for r in sg]
    j = np.cumsum([0] + [float(r['mechanical_gain_kN']) for r in sg])
    y = np.array([stats.fmean((meas[i] for i in k.split('|'))) for k in ids])
    nom = float(sg[0]['nominal_capacity_kN'])
    preds = {}
    for m in models:
        z = np.array([stats.fmean((p[m, i] for i in k.split('|'))) for k in ids])
        preds[m] = z
        preds[m + '_screen'] = np.r_[y[0], z[1:]]
        preds[m + '_additive'] = y[0] + (z - z[0])
    for m, coeff in sl.items():
        preds[m] = y[0] + coeff * j
    for m, q in preds.items():
        c = sorted(set(y.tolist() + [t for t in q.tolist() if y[0] < t < y[-1]]))
        a = np.zeros(5)
        for lo, hi in zip(c[:-1], c[1:]):
            d = (lo + hi) / 2
            if d == lo or d == hi:
                continue
            k = next((i for i, b in enumerate(q) if b >= d), -1)
            h = np.searchsorted(y, d)
            z = np.array([k == h, k > h, 0 <= k < h, k < 0, k >= h])
            a += z * (hi - lo) / (y[-1] - y[0])
        assert np.isclose(a[:4].sum(), 1)
        d = nom * (np.arange(10, 61) / 20)
        bad = d[d > max(y)]
        good = d[(d > y[0]) & (d <= max(y))]
        out.append(dict(source=sg[0]['source'], group=g, model=m, levels=len(y), **dict(zip(names, a * 100)), grid_feasible=len(good), grid_infeasible=len(bad), reject_above_max=100 * np.mean(bad > max(q)) if len(bad) else ''))
dump('transfer_group_decisions.csv', out)

def weighted(v, k):
    return stats.fmean((stats.fmean((t[k] for t in v if t['source'] == s and t[k] != '')) for s in sorted(set((t['source'] for t in v if t[k] != '')))))
res = []
for m in sorted(set((t['model'] for t in out))):
    for l in (0, 3):
        v = [t for t in out if t['model'] == m and (l == 0 or l == t['levels'])]
        row = dict(model=m, levels=l, groups=len(v), sources=len(set((t['source'] for t in v))), above_grid_n=sum((t['grid_infeasible'] for t in v)), above_grid_sources=len(set((t['source'] for t in v if t['grid_infeasible']))), **{k: weighted(v, k) for k in names + ['reject_above_max']})
        res.append(row)
dump('transfer_selection.csv', res)
