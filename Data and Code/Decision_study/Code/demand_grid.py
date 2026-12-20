from materials import *
import numpy as np

def close(a, b):
    assert abs(a - b) < 1e-07, (a, b)
A = C / 'Information_Assessment'
X = C / 'Expanded_database'
M = 'GPR_Membrane6_N'
R = 'GPR_Raw_N'
ma = M + '_additive'
ms = M + '_screen'
ra = R + '_additive'
cand = rd(A / 'Data/candidate_level_predictions.csv')
adj = rd(A / 'Results/mechanical_training_increments.csv')
sl = {r['omitted']: r for r in rd(D / 'mechanical_slopes.csv')}
allchecks = rd(C / 'Engineering_Assessment/Results/Assessment/decision_summary.csv')
logs = []
ctr = []
info = []
grp = sorted(set((r['group'] for r in cand)))
labels = {}
levels = {}
pols = [M, ms, ma, R, R + '_screen', ra, 'Mechanical_calibrated', 'L1_normalized', 'Median_ratio', 'Mean_ratio', 'Mechanical_unfitted']
for g in grp:
    a = sorted([r for r in cand if r['group'] == g and r['model'] == M], key=lambda x: float(x['Tf_mm']))
    b = sorted([r for r in cand if r['group'] == g and r['model'] == R], key=lambda x: float(x['Tf_mm']))
    s = a[0]['source']
    labels[g] = s
    levels[g] = len(a)
    y = np.array([float(x['observed_mean_kN']) for x in a])
    j = np.cumsum([0] + [float(k['mechanical_gain_kN']) for k in sorted([q for q in adj if q['group'] == g], key=lambda x: int(x['adjacent_index']))])
    cp = {}
    for m, tab in [(M, a), (R, b)]:
        v = np.array([float(x['predicted_mean_kN']) for x in tab])
        cp[m] = v
        cp[m + '_screen'] = np.r_[y[0], v[1:]]
        cp[m + '_additive'] = y[0] + (v - v[0])
    for rule in pols[6:]:
        cp[rule] = y[0] + (1 if rule == 'Mechanical_unfitted' else float(sl[s][rule])) * j
    for h in range(10, 61):
        demand = float(a[0]['nominal_capacity_kN']) * (h / 20)
        truth = next((k for k, t in enumerate(y) if t >= demand), len(y))
        domain = 'infeasible' if truth == len(y) else 'lowest_level_sufficient' if not truth else 'nontrivial_feasible'
        for rule, z in cp.items():
            i = next((k for k, t in enumerate(z) if t >= demand), len(z))
            logs.append((g, rule, domain, i == len(y), i < min(truth, len(y)), truth <= i < len(y), i == truth, truth < i < len(y), i == len(y) and truth < len(y)))
rows = []
metric = ['reject', 'insufficient', 'sufficient', 'exact_or_correct_reject', 'excess', 'false_reject']
for L in [0, 2, 3]:
    for dom in ['nontrivial_feasible', 'infeasible', 'above_first', 'all_requests', 'lowest_level_sufficient']:
        by = defaultdict(list)
        for g, rule, domain, *val in logs:
            if L and levels[g] != L:
                continue
            if dom == domain or dom == 'all_requests' or (dom == 'above_first' and domain != 'lowest_level_sufficient'):
                by[rule, g].append(val)
        gs = sorted((k for r, k in by if r == M))
        labs = sorted(set((labels[g] for g in gs)))
        n = len(labs)
        w = np.zeros(len(gs))
        B = 50000
        draw = np.zeros((B, len(gs)))
        rng = np.random.default_rng(20261217)
        samples = rng.integers(0, n, (B, n))
        for i, s in enumerate(labs):
            ix = np.array([t for t, g in enumerate(gs) if labels[g] == s])
            ii, _ = np.where(samples == i)
            choice = rng.choice(ix, (len(ii), len(ix)))
            np.add.at(draw, (ii[:, None], choice), 1 / (n * len(ix)))
            w[ix] = 1 / (n * len(ix))
        arr = {r: np.array([np.mean(by[r, g], axis=0) for g in gs]) * 100 for r in pols}
        for r in pols:
            mu = w @ arr[r]
            close(sum(mu[:3]), 100)
            rows.append(dict(levels=L, domain=dom, rule=r, sources=n, groups=len(gs), requests=sum((len(by[r, g]) for g in gs)), **dict(zip(metric, mu))))
            if L == 0 and dom != 'above_first' and (r in [M, R, ma, ra]):
                ref = next((u for u in allchecks if u['weighting'] == 'source_equal' and u['policy'] == r.replace('_additive', '') and (u['scenario'] == ('anchored_matched' if r.endswith('additive') else 'descriptor_only')) and (u['evaluation_domain'] == dom)))
                for k, v in enumerate(['rejected', 'insufficient_selection', 'adequate_selection']):
                    close(mu[k], float(ref[v]) * 100)
                close(mu[3], 100 * (float(ref['exact_adequate_selection']) + float(ref['correct_rejection'])))
        for one, two in [(ma, ms), (ma, 'Mean_ratio'), (ma, 'Median_ratio'), (ma, ra), (ma, M), (ma, 'Mechanical_calibrated')]:
            a = arr[one] - arr[two]
            delta = w @ a
            ci = np.percentile(draw @ a, [2.5, 97.5], axis=0)
            for k, m in enumerate(metric):
                ctr.append(dict(levels=L, domain=dom, rule=one, minus=two, outcome=m, delta_pp=delta[k], p025=ci[0, k], p975=ci[1, k]))
dump('grid_domains.csv', rows)
dump('grid_domain_contrasts.csv', ctr)
