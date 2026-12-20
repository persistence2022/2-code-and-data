from materials import *
import numpy as np
A = C / 'Information_Assessment'
X = C / 'Expanded_database'
cand = rd(A / 'Data/candidate_level_predictions.csv')
models = sorted(set((r['model'] for r in cand)))
rr = {r['UniqueID']: r for r in rd(X / 'Data/experimental_database.csv')}
pp = {(r['UniqueID'], r['model']): r for r in rd(X / 'Results/formal/predictions.csv') if r['scheme'] == 'source'}
assert len(pp) == 460 and len(rr) == 115 and (len(cand) == 320)
adj = {(r['group'], int(r['adjacent_index'])): r for r in rd(A / 'Results/mechanical_training_increments.csv')}
cfit = {r['held_out_source']: r for r in rd(A / 'Results/mechanical_fit_coefficients.csv')}
original = {(r['group'], r['domain'], r['policy']): r for r in rd(S / 'group_fractions.csv') if float(r['relative_error']) == 0}
names = ['sufficient', 'insufficient', 'rejected', 'minimum', 'excess']
G = {}
subj = []
count = 0

def close(x, y):
    assert np.allclose(x, y, rtol=1e-10, atol=1e-08), (x, y)

def intensity(r):
    return 0.001 * math.pi * (float(r['D']) - 2 * float(r['ts'])) * float(r['NativeF']) * 1.7 * float(r['Tf'])

def nominal(r):
    d = float(r['D']) - 2 * float(r['ts'])
    return 0.001 * math.pi / 4 * (d * d * float(r['NativeFC']) + (float(r['D']) ** 2 - d * d) * float(r['fy']))
for g in sorted(set((r['group'] for r in cand)), key=lambda z: int(z.split('_')[-1])):
    q = {}
    for model in models:
        rows = sorted((r for r in cand if r['group'] == g and r['model'] == model), key=lambda r: float(r['Tf_mm']))
        ids = [r['ids'].split('|') for r in rows]
        src = rows[0]['source']
        nom = float(rows[0]['nominal_capacity_kN'])
        y = np.array([np.mean([float(rr[i]['NuTest']) for i in a]) for a in ids])
        j = np.array([np.mean([intensity(rr[i]) for i in a]) for a in ids])
        q[model] = np.array([np.mean([float(pp[i, model]['predicted_kN']) for i in a]) for a in ids])
        close(y, [float(r['observed_mean_kN']) for r in rows])
        close(q[model], [float(r['predicted_mean_kN']) for r in rows])
        for row, lev in zip(rows, ids):
            assert len(lev) == int(row['n'])
            for i in lev:
                assert src == rr[i]['SourceGroup'] == pp[i, model]['SourceGroup'] and pp[i, model]['task'] == 'source_' + src
                close(float(rr[i]['Tf']), float(row['Tf_mm']))
                close(nominal(rr[i]), nom)
        if model == models[0]:
            firstids = ids
        assert firstids == ids
    subj.extend(sum(ids, []))
    assert np.all(np.diff(y) > 0) and np.all(np.diff(j) > 0)
    for k in range(len(y) - 1):
        close(np.diff(y)[k], float(adj[g, k]['observed_gain_kN']))
        close(np.diff(j)[k], float(adj[g, k]['mechanical_gain_kN']))
    G[g] = (src, y, j, nom, q)
assert (len(G), len(set(subj)), len(subj), len(adj)) == (32, 92, 92, 48)
groups = list(G)
srcs = sorted(set((r[0] for r in G.values())))
assert len(srcs) == 9
ns = Counter((r[0] for r in G.values()))

def training(held):
    x = []
    y = []
    w = []
    s = []
    for g, (source, z, j, n, _) in G.items():
        if source == held:
            continue
        x.extend(np.diff(j) / n)
        y.extend(np.diff(z) / n)
        w.extend([1 / ns[source] / (len(z) - 1) / (9 - int(bool(held)))] * (len(z) - 1))
        s.extend([source] * (len(z) - 1))
    return tuple((np.array(a) for a in [x, y, w, s]))

def median(z, w):
    o = z.argsort()
    return z[o[np.searchsorted(np.cumsum(w[o]), sum(w) / 2)]]

def slopes(held):
    x, y, w, s = training(held)
    close(w.sum(), 1)
    denom = w * x * x
    co = {'Mechanical_calibrated': sum(w * x * y) / sum(denom), 'L1_normalized': median(y / x, w * x), 'Median_ratio': median(y / x, w), 'Mean_ratio': np.dot(w, y / x)}
    if held:
        close(co['Mechanical_calibrated'], float(cfit[held]['beta']))
        close(sum(denom), float(cfit[held]['weighted_xx']))
    return dict(omitted=held, **co, **{k + '_leverage': sum(denom[s == k]) / sum(denom) for k in srcs})
fits = {s: slopes(s) for s in srcs}
dump('mechanical_slopes.csv', list(fits.values()))

def predict(src, y, j, nom, q):
    pol = {}
    for m, v in q.items():
        pol[m] = v
        pol[m + '_screen'] = np.r_[y[0], v[1:]]
        pol[m + '_additive'] = y[0] + (v - v[0])
        pol[m + '_proportional'] = y[0] * (v / v[0])
    for name in ['Mechanical_calibrated', 'L1_normalized', 'Median_ratio', 'Mean_ratio']:
        pol[name] = y[0] + fits[src][name] * (j - j[0])
    pol['Mechanical_unfitted'] = y[0] + (j - j[0])
    pol['Always_largest'] = np.r_[np.zeros(len(j) - 1), y[-1]]
    pol['Next_level'] = np.r_[0.0, y[-1], np.zeros(len(j) - 2)]
    return pol

def evaluate(y, pred, nom, domain):
    if domain == 'grid':
        d = nom * np.arange(10, 61) / 20
        d = d[(d > y[0]) & (d <= y[-1])]
        w = np.ones(len(d)) / len(d)
    else:
        knots = sorted(set(y.tolist() + [v for v in pred if y[0] < v < y[-1]]))
        d = (np.array(knots[1:]) + np.array(knots[:-1])) / 2
        w = np.diff(knots) / (y[-1] - y[0])
    assert len(d) > 0
    ix = np.argmax(np.vstack([pred[:, None] >= d, np.ones((1, len(d)), bool)]), axis=0)
    oracle = np.searchsorted(y, d, side='left')
    ok = (ix >= oracle) & (ix < len(y))
    bad = ix < oracle
    none = ix == len(y)
    ans = np.asarray([ok, bad, none, ix == oracle, ok & (ix > oracle)], float) @ w
    close(ans[:3].sum(), 1)
    close(ans[0], ans[3:].sum())
    return ans
T = {}
tot = np.zeros(3, int)
verify = []
details = []
for g, r in G.items():
    src, y, j, nom, q = r
    grid = nom * np.arange(10, 61) / 20
    tot += np.array([(grid <= y[0]).sum(), ((grid > y[0]) & (grid <= y[-1])).sum(), (grid > y[-1]).sum()])
    for pol, pred in predict(*r).items():
        for domain in ['grid', 'full']:
            a = evaluate(y, pred, nom, domain)
            T[g, domain, pol] = a
            if (g, domain, pol) in original:
                b = np.array([float(original[g, domain, pol][k]) for k in names])
                close(a, b)
                verify.append(max(abs(a - b)))
            details.append(dict(group=g, source=src, levels=len(y), domain=domain, rule=pol, **dict(zip(names, a * 100))))
assert list(tot) == [713, 215, 704] and len(verify) == 960
dump('group_diagnostics.csv', details)

def weights(gs, B=50000, seed=20261217):
    sources = np.array([G[g][0] for g in gs])
    labs = sorted(set(sources))
    n = len(labs)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, n, (B, n))
    base = np.zeros(len(gs))
    draw = np.zeros((B, len(gs)))
    for l, src in enumerate(labs):
        idx = np.flatnonzero(sources == src)
        base[idx] = 1 / (len(idx) * n)
        ii, jj = np.where(samples == l)
        sel = rng.choice(idx, (len(ii), len(idx)))
        np.add.at(draw, (ii[:, None], sel), 1 / (n * len(idx)))
    close(draw.sum(axis=1), 1)
    close(base.sum(), 1)
    return (base, draw)
M = 'GPR_Membrane6_N'
R = 'GPR_Raw_N'
add = '_additive'
screen = '_screen'
ma = M + add
ra = R + add
ms = M + screen
cmps = [(ma, M), (ms, M), (ma, ms), (ma, ra), (ma, 'Always_largest'), (ma, 'Mechanical_calibrated'), (ma, 'L1_normalized'), (ma, 'Mean_ratio'), (ma, 'Median_ratio'), (ma, 'Next_level'), (ra, R), (R + screen, R), (ra, R + screen)]
out = []
contrast = []
los = []
for L in [0, 2, 3]:
    gs = [g for g in groups if not L or len(G[g][1]) == L]
    labs = sorted(set((G[g][0] for g in gs)))
    base, draw = weights(gs)
    for domain in ['full', 'grid']:
        predic = {}
        for pol in predict(*G[gs[0]]):
            arr = np.array([T[g, domain, pol] for g in gs]) * 100
            avg = base @ arr
            predic[pol] = arr
            out.append(dict(domain=domain, levels=L, sources=len(labs), groups=len(gs), rule=pol, **dict(zip(names, avg)), insufficient_given_selection=100 * avg[1] / (avg[0] + avg[1])))
        for plus, minus in cmps:
            delta = predic[plus] - predic[minus]
            pnt = base @ delta
            ci = np.percentile(draw @ delta, [2.5, 97.5], axis=0)
            deletions = []
            for h in labs:
                wt = np.array([b * (G[g][0] != h) for g, b in zip(gs, base)])
                wt /= wt.sum()
                v = wt @ delta
                deletions.append(v)
                los.append(dict(domain=domain, levels=L, rule=plus, minus=minus, drop_source=h, **dict(zip(names, v))))
            for k, key in enumerate(names):
                contrast.append(dict(domain=domain, levels=L, sources=len(labs), groups=len(gs), rule=plus, minus=minus, outcome=key, delta_pp=pnt[k], p025=ci[0, k], p975=ci[1, k], delete_min=np.min(deletions, axis=0)[k], delete_max=np.max(deletions, axis=0)[k]))
dump('diagnostic_results.csv', out)
dump('paired_deltas.csv', contrast)
dump('delete_one_source.csv', los)
