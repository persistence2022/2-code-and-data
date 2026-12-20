from materials import *
import numpy as np
adj = rd(C / 'Information_Assessment/Results/mechanical_training_increments.csv')
f = rd(C / 'Information_Assessment/Data/candidate_level_predictions.csv')
sl = {r['omitted']: r for r in rd(D / 'mechanical_slopes.csv')}
M = 'GPR_Membrane6_N'
R = 'GPR_Raw_N'
ma = M + '_additive'
ms = M + '_screen'
pop = sorted(set((p['group'] for p in f)))
labels = {}
out = []
memo = {}
freq = Counter()
metrics = ['met_below', 'undersized_below', 'false_reject_below', 'correct_reject_above', 'undersized_above']
for g in pop:
    rows = sorted([r for r in f if r['group'] == g and r['model'] == M], key=lambda r: float(r['Tf_mm']))
    s = rows[0]['source']
    labels[g] = s
    freq[s] += 1
    y = np.array([float(r['observed_mean_kN']) for r in rows])
    j = np.cumsum([0] + [float(r['mechanical_gain_kN']) for r in sorted([r for r in adj if r['group'] == g], key=lambda t: int(t['adjacent_index']))])
    preds = {}
    for m in (M, R):
        q = np.array([float(r['predicted_mean_kN']) for r in sorted([r for r in f if r['group'] == g and r['model'] == m], key=lambda r: float(r['Tf_mm']))])
        preds[m] = q
        preds[m + '_screen'] = np.r_[y[0], q[1:]]
        preds[m + '_additive'] = y[0] + (q - q[0])
    for m in ('Mean_ratio', 'Mechanical_calibrated', 'Median_ratio', 'L1_normalized'):
        preds[m] = y[0] + float(sl[s][m]) * j
    for k in (5, 10, 20):
        b = k * 0.01
        h = y[-1]
        low = max(y[0], (1 - b) * h)
        high = (1 + b) * h
        for rule, q in preds.items():
            a = np.zeros(5)
            for z in range(len(y)):
                left = max([low] + q[:z].tolist())
                right = min(h, q[z])
                a[0] += max(0, min(y[z], right) - left) / (h - low)
                a[1] += max(0, right - max(y[z], left)) / (h - low)
            a[2] = max(0, h - max(low, max(q))) / (h - low)
            a[3] = max(0, high - max(h, max(q))) / (high - h)
            a[4] = 1 - a[3]
            assert abs(sum(a[:3]) - 1) < 1e-08 and min(a) > -1e-08
            memo[g, rule, k] = a * 100
            out.append(dict(group=g, source=s, levels=len(y), rule=rule, width_pct=k, clipped_below=int(y[0] > (1 - b) * h), **dict(zip(metrics, a * 100))))
dump('local_band_by_group.csv', out)
sources = sorted(freq)
n = len(sources)
B = 50000
w = np.array([1 / (n * freq[labels[g]]) for g in pop])
draw = np.zeros((B, len(pop)))
rng = np.random.default_rng(20261217)
lab = rng.integers(0, n, (B, n))
for i, s in enumerate(sources):
    idx = np.array([j for j, g in enumerate(pop) if labels[g] == s])
    ii, jj = np.where(lab == i)
    sel = rng.choice(idx, (len(ii), len(idx)))
    np.add.at(draw, (ii[:, None], sel), 1 / (n * len(idx)))
assert np.allclose(draw.sum(axis=1), 1)
ans = []
diff = []
for k in (5, 10, 20):
    v = {r: np.array([memo[g, r, k] for g in pop]) for r in preds}
    for r, x in v.items():
        mu = w @ x
        ans.append(dict(width_pct=k, rule=r, **dict(zip(metrics, mu))))
    for r in (ms, R + '_additive', 'Mean_ratio', M):
        z = v[ma] - v[r]
        mu = w @ z
        bounds = np.quantile(draw @ z, [0.025, 0.975], axis=0)
        for i, m in enumerate(metrics):
            diff.append(dict(width_pct=k, rule=ma, minus=r, outcome=m, delta_pp=mu[i], p025=bounds[0, i], p975=bounds[1, i]))
dump('local_bands.csv', ans)
dump('local_band_contrasts.csv', diff)
