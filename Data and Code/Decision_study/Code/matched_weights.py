from materials import *
import numpy as np
A = C / 'Information_Assessment/Data/candidate_level_predictions.csv'
T = rd(A)
M = 'GPR_Membrane6_N'
R = 'GPR_Raw_N'
sets = rd(D / 'fixed79_additional_predictions.csv')
data = rd(C / 'Expanded_database/Data/experimental_database.csv')
yy = {r['UniqueID']: float(r['NuTest']) for r in data}
orig = set((r['UniqueID'] for r in data if r['Cohort'].startswith('Original')))
add = set(yy) - orig
assert len(add) == 36
groups = defaultdict(list)
source = {}
for r in T:
    if r['model'] == R:
        groups[r['group']].append((float(r['Tf_mm']), r['ids'].split('|')))
        source[r['group']] = r['source']
b = memberships()
for code, p in [('79', C / 'Comparison/Results/formal/predictions.csv'), ('115', C / 'Expanded_database/Results/formal/predictions.csv'), ('transfer', D / 'fixed79_additional_predictions.csv')]:
    for r in rd(p):
        if r.get('scheme', 'source') == 'source':
            b['original', 0, code, r['model']][r['UniqueID']] = float(r.get('predicted_kN', r.get('prediction_kN')))
out = []
av = stats.fmean
extended = []
for (arm, rep, co, m), q in sorted(b.items()):
    for pop in {'79': ['original'], '115': ['original', 'expanded'], 'transfer': ['additional']}[co]:
        use = orig if pop == 'original' else add if pop == 'additional' else set(yy)
        vals = []
        pairs = []
        src = []
        indices = []
        for g, t in groups.items():
            a = sorted(t)
            ids = [i for v in a for i in v[1]]
            if a[0][1][0] not in use:
                continue
            assert set(ids) <= use
            src.append(source[g])
            indices.append(g)
            pairs.append(len(a) - 1)
            y = np.array([av((yy[k] for k in one)) for _, one in a])
            p = np.array([av((q[k] for k in one)) for _, one in a])
            v = y[0] + (p - p[0])
            delta = np.diff(p) - np.diff(y)
            e = p - y
            pts = sorted(set(y.tolist() + [x for x in v if y[0] < x < y[-1]]))
            fra = np.zeros(4)
            for lo, hi in zip(pts, pts[1:]):
                d = lo + (hi - lo) / 2
                i = next((k for k, u in enumerate(v) if u >= d), -1)
                opt = np.searchsorted(y, d)
                fra += 100 * (hi - lo) / (y[-1] - y[0]) * np.array([i >= opt, i == opt, 0 <= i < opt, i == -1])
            ep = av((abs(e[1:]) + abs(e[:-1])) / 2)
            vals.append([ep, av(abs(delta)), *fra])
            extended.append(dict(arm=arm, rep=rep, fit=co, pop=pop, model=m, group=g, source=source[g], pairs=len(a) - 1, tests=len(ids), end_MAE=ep, gain_MAE=av(abs(delta)), suff=fra[0], minimum=fra[1], bad=fra[2], reject=fra[3]))
        freq = Counter(src)
        n = len(freq)
        for name, w in [('pair', np.array(pairs) / sum(pairs)), ('group', np.full(len(src), 1 / len(src))), ('source', np.array([1 / (n * freq[s]) for s in src]))]:
            z = w @ np.array(vals)
            out.append(dict(fit=co, pop=pop, model=m, arm=arm, rep=rep, weight=name, groups=len(src), sources=n, pairs=sum(pairs), endpoint_MAE=z[0], gain_MAE=z[1], sufficient=z[2], minimum=z[3], insufficient=z[4], rejected=z[5]))
dump('aligned_by_group.csv', extended)
dump('aligned_metrics.csv', out)
idx = {(r['fit'], r['pop'], r['model'], r['arm'], r['rep'], r['weight']): r for r in out}
ranks = []
for key, m in idx.items():
    f, p, model, a, j, w = key
    if 'Membrane' not in model:
        continue
    fam = model.split('_')[0]
    r = idx[f, p, fam + '_Raw_N', a, j, w]
    z = {k: m[k] - r[k] for k in ('endpoint_MAE', 'gain_MAE', 'sufficient', 'minimum', 'insufficient', 'rejected')}
    ranks.append(dict(fit=f, pop=p, family=fam, arm=a, rep=j, weight=w, **z, mae_reversal=int(z['endpoint_MAE'] * z['gain_MAE'] < 0), gain_suff_reversal=int(z['sufficient'] * z['gain_MAE'] > 0)))
dump('aligned_rankings.csv', ranks)
