from materials import *
import numpy as np

def eq(a, b, tol=1e-07):
    assert math.isclose(float(a), float(b), abs_tol=tol, rel_tol=1e-11), (a, b)
orig = rd(D / 'seed_metrics.csv')
al = rd(D / 'aligned_metrics.csv')
idx = {(r['arm'], r['rep'], r['fit'], r['pop'], r['model'], r['weight']): r for r in al}
for r in orig:
    k = tuple((r[s] for s in ('arm', 'rep', 'fit', 'pop', 'model')))
    eq(idx[k + ('pair',)]['gain_MAE'], r['gain_MAE'])
    eq(idx[k + ('source',)]['gain_MAE'], r['gain_MAE_source'])
    for v, p in [('sufficient', 'sufficient'), ('minimum', 'minimum'), ('insufficient', 'insufficient'), ('reject', 'rejected')]:
        eq(idx[k + ('source',)][p], r['additive_' + v])
assert len(orig) == 208
ps = rd(D / 'seed_rankings.csv')
a = [z for z in orig if z['fit'] == '115' and z['pop'] == 'expanded']
mods = sorted(set((t['model'] for t in a)))
w = []
for key in ['MAPE', 'gain_MAE', 'gain_MAE_source', 'additive_sufficient', 'additive_minimum', 'additive_insufficient', 'additive_reject', 'additive_infeasible_reject']:
    fn = max if key in ('additive_sufficient', 'additive_minimum', 'additive_infeasible_reject') else min
    wins = Counter()
    for arm in ['search_only', 'fold_only', 'both']:
        for j in ['1', '2', '3', '4']:
            b = [t for t in a if t['arm'] == arm and t['rep'] == j]
            assert len(b) == 4
            win = fn(b, key=lambda x: float(x[key]))
            wins[win['model']] += 1
    w.append(dict(metric=key, original=fn([t for t in a if t['arm'] == 'original'], key=lambda x: float(x[key]))['model'], **{m: wins[m] for m in mods}))
dump('metric_rank_counts.csv', w)
for m in mods:
    for co, pop in [('79', 'original'), ('115', 'expanded'), ('115', 'original')]:
        r = next((x for x in orig if x['arm'] == 'original' and x['model'] == m and (x['fit'] == co) and (x['pop'] == pop)))
        old = next((x for x in rd(D / 'gain_estimands.csv') if x['model'] == m and x['fit'] == co and (x['population'] == pop)))
        eq(r['capacity_MAE'], old['capacity_MAE_kN'])
        eq(r['gain_MAE'], old['gain_MAE_kN'])
        eq(r['gain_MAE_source'], old['source_gain_MAE_kN'])
    q = next((x for x in orig if x['arm'] == 'original' and x['model'] == m and (x['fit'] == 'transfer')))
    u = next((x for x in rd(D / 'transfer_selection.csv') if x['model'] == m + '_additive' and x['levels'] == '0'))
    v = next((x for x in rd(D / 'fixed79_additional_summary.csv') if x['model'] == m and x['programme'] == 'all'))
    eq(q['MAPE'], v['capacity_MAPE'])
    eq(q['additive_sufficient'], u['sufficient'])
    eq(q['gain_MAE'], v['gain_MAE'])
g = {(r['arm'], r['rep'], r['fit']): float(r['gain_m_minus_r']) for r in ps if r['family'] == 'GPR' and r['pop'] == 'original' and (r['arm'] != 'original')}
group = rd(D / 'group_diagnostics.csv')
official = rd(S / 'source_weighted.csv')
for z in rd(D / 'diagnostic_results.csv'):
    obs = [x for x in group if x['domain'] == z['domain'] and x['rule'] == z['rule'] and (z['levels'] == '0' or x['levels'] == z['levels'])]
    s = set((x['source'] for x in obs))
    ref = [x for x in official if x['domain'] == z['domain'] and x['policy'] == z['rule'] and (x['levels'] == z['levels']) and (float(x['relative_error']) == 0)]
    for key in ['sufficient', 'minimum', 'excess', 'insufficient', 'rejected']:
        eq(stats.fmean((stats.fmean((float(a[key]) for a in obs if a['source'] == b)) for b in sorted(s))), z[key])
        if ref:
            eq(100 * float(ref[0][key]), z[key])
bands = rd(D / 'local_band_by_group.csv')
tb = rd(C / 'Information_Assessment/Data/candidate_level_predictions.csv')
for r in bands:
    m = r['rule']
    if not m.startswith('GPR'):
        continue
    model = '_'.join(m.split('_')[:3])
    g = r['group']
    pct = float(r['width_pct']) / 100
    obs = sorted([t for t in tb if t['model'] == model and t['group'] == g], key=lambda a: float(a['Tf_mm']))
    y = np.array([float(t['observed_mean_kN']) for t in obs])
    p = np.array([float(t['predicted_mean_kN']) for t in obs])
    if m.endswith('additive'):
        p = y[0] + (p - p[0])
    if m.endswith('screen'):
        p[0] = y[0]
    hi = y[-1]
    lo = max(y[0], hi * (1 - pct))
    top = hi * (1 + pct)
    pts = sorted({lo, hi, top, *[v for v in list(y) + list(p) if lo < v < top]})
    hits = 0
    bad = 0
    rej = 0
    safe = 0
    for a, b in zip(pts, pts[1:]):
        d = (a + b) / 2
        i = next((t for t, q in enumerate(p) if q >= d), -1)
        if d > hi:
            safe += (b - a) * (i < 0)
        elif i < 0:
            rej += b - a
        elif y[i] >= d:
            hits += b - a
        else:
            bad += b - a
    for key, num in [('met_below', hits), ('undersized_below', bad), ('false_reject_below', rej)]:
        eq(100 * num / (hi - lo), r[key])
    eq(100 * safe / (top - hi), r['correct_reject_above'])
