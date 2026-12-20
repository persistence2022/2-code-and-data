from materials import *
import numpy as np
plan = json.loads((B / 'Config/design.json').read_text(encoding='utf-8-sig'))
db = {r['UniqueID']: r for r in rd(C / 'Expanded_database/Data/experimental_database.csv')}
orig = set((i for i, r in db.items() if r['Cohort'].startswith('Original')))
G = defaultdict(list)
group_source = {}
for t in rd(C / 'Information_Assessment/Data/candidate_level_predictions.csv'):
    if t['model'] != 'GPR_Raw_N':
        continue
    G[t['group']].append((float(t['Tf_mm']), t['ids'].split('|'), float(t['observed_mean_kN']), float(t['nominal_capacity_kN'])))
    group_source[t['group']] = t['source']
G = {g: sorted(q) for g, q in G.items()}
sets = {'original': orig, 'expanded': set(db), 'additional': set(db) - orig}
members = {pop: [g for g, v in G.items() if v[0][1][0] in ids] for pop, ids in sets.items()}
buckets = memberships()
for co, f in [('79', C / 'Comparison/Results/formal/predictions.csv'), ('115', C / 'Expanded_database/Results/formal/predictions.csv'), ('transfer', D / 'fixed79_additional_predictions.csv')]:
    for row in rd(f):
        if row.get('scheme', 'source') != 'source':
            continue
        buckets['original', 0, co, row['model']][row['UniqueID']] = float(row.get('predicted_kN', row.get('prediction_kN')))

def integral(q, y):
    level = len(y)
    lo = y[0]
    hi = y[-1]
    b = lo
    tot = hi - lo
    th = 0
    ok = 0
    bad = 0
    for i, u in enumerate(q):
        nxt = min(hi, max(b, u))
        width = max(0, min(nxt, y[i]) - b)
        ok += width
        th += max(0, min(nxt, y[i]) - max(b, y[i - 1] if i else lo))
        bad += nxt - b - width
        b = nxt
    return {'sufficient': ok / tot * 100, 'minimum': th / tot * 100, 'insufficient': bad / tot * 100, 'reject': (hi - b) / tot * 100}
mean = stats.fmean

def weighted(p):
    out = defaultdict(list)
    for g, v in p.items():
        out[group_source[g]].append(v)
    return mean((mean(v) for v in out.values()))
rows = []
allby = []
for (arm, rep, co, m), est in buckets.items():
    assert set(est) == sets[{'79': 'original', '115': 'expanded', 'transfer': 'additional'}[co]]
    for pop in {'79': ['original'], '115': ['original', 'expanded'], 'transfer': ['additional']}[co]:
        ids = sets[pop]
        gs = members[pop]
        e = {k: est[k] - float(db[k]['NuTest']) for k in ids}
        gain = []
        used = set()
        deltas = {}
        se = defaultdict(list)
        cr = {}
        badgrid = {}
        for g in gs:
            a = G[g]
            s = group_source[g]
            y = np.array([v[2] for v in a])
            nom = a[0][3]
            z = np.array([mean((est[k] for k in v[1])) for v in a])
            used.update((i for v in a for i in v[1]))
            err = abs(np.diff(z) - np.diff(y))
            gain.extend(err)
            se[s].append(mean(err))
            cr[g] = {}
            for rule, w in [('descriptor', z), ('screen', np.r_[y[0], z[1:]]), ('additive', y[0] + (z - z[0]))]:
                cr[g][rule] = integral(w, y)
                hi = nom * (np.arange(10, 61) / 20)
                hi = hi[hi > y[-1]]
                if len(hi):
                    badgrid[g, rule] = 100 * np.mean(hi > max(w))
        c = mean((abs(e[i]) for i in used))
        mae = mean(gain)
        out = dict(arm=arm, rep=rep, fit=co, pop=pop, model=m, tests=len(ids), matches=len(used), pairs=len(gain), MAPE=100 * mean((abs(e[k]) / float(db[k]['NuTest']) for k in ids)), capacity_MAE=c, gain_MAE=mae, gain_MAE_source=mean((mean(zz) for zz in se.values())))
        for rule in ('descriptor', 'screen', 'additive'):
            for k in ('sufficient', 'insufficient', 'minimum', 'reject'):
                out[rule + '_' + k] = weighted({g: cr[g][rule][k] for g in gs})
                if pop == 'expanded':
                    out['three_' + rule + '_' + k] = weighted({g: cr[g][rule][k] for g in gs if len(G[g]) == 3})
                else:
                    out['three_' + rule + '_' + k] = ''
            out[rule + '_infeasible_reject'] = weighted({g: badgrid[g, rule] for g in gs if (g, rule) in badgrid})
        out['net'] = out['additive_sufficient'] - out['descriptor_sufficient']
        out['screen_change'] = out['screen_sufficient'] - out['descriptor_sufficient']
        out['additional'] = out['additive_sufficient'] - out['screen_sufficient']
        out['extra_rejection'] = out['additive_infeasible_reject'] - out['screen_infeasible_reject']
        out['three_additional'] = out['three_additive_sufficient'] - out['three_screen_sufficient'] if pop == 'expanded' else ''
        for src in sorted(se):
            allby.append(dict(arm=arm, rep=rep, fit=co, pop=pop, model=m, source=src, mean_gain_error=mean(se[src]), ngain=sum((len(G[g]) - 1 for g in gs if group_source[g] == src))))
        rows.append(out)
dump('seed_metrics.csv', rows)
dump('seed_by_source.csv', allby)
ref = rd(D / 'diagnostic_results.csv')
for r in rows:
    if r['arm'] == 'original' and r['pop'] == 'expanded':
        for met in ['minimum', 'sufficient', 'insufficient']:
            x = next((z for z in ref if z['domain'] == 'full' and z['levels'] == '0' and (z['rule'] == r['model'] + '_additive')))
            assert abs(r['additive_' + met] - float(x[met])) < 1e-08
Ds = []
for arm, rep, co, pop in sorted(set(((r['arm'], r['rep'], r['fit'], r['pop']) for r in rows))):
    for fam in ('GPR', 'KRR'):
        p = [r for r in rows if (r['arm'], r['rep'], r['fit'], r['pop']) == (arm, rep, co, pop) and r['model'].startswith(fam)]
        m = next((r for r in p if 'Membrane' in r['model']))
        r = next((r for r in p if 'Raw' in r['model']))
        dc = m['capacity_MAE'] - r['capacity_MAE']
        dg = m['gain_MAE'] - r['gain_MAE']
        Ds.append(dict(arm=arm, rep=rep, fit=co, pop=pop, family=fam, cap_m_minus_r=dc, gain_m_minus_r=dg, opposite_ranks=int(dc * dg < 0), gain_source_m_minus_r=m['gain_MAE_source'] - r['gain_MAE_source'], membrane_minus_raw_sufficient=m['additive_sufficient'] - r['additive_sufficient'], membrane_minus_raw_insufficient=m['additive_insufficient'] - r['additive_insufficient']))
dump('seed_rankings.csv', Ds)
sums = []
for co, pop in [('79', 'original'), ('115', 'original'), ('115', 'expanded'), ('transfer', 'additional')]:
    for fam in ['GPR', 'KRR']:
        group = [v for v in Ds if v['fit'] == co and v['pop'] == pop and (v['family'] == fam)]
        ref = next((v for v in group if v['arm'] == 'original'))
        for cat in ['all', 'search_only', 'fold_only', 'both']:
            run = [v for v in group if v['arm'] != 'original' and (cat == 'all' or v['arm'] == cat)]
            across = {'fit': co, 'pop': pop, 'family': fam, 'perturbation': cat, 'repeats': len(run), 'opposite_ranks': sum((v['opposite_ranks'] for v in run))}
            for k in ['cap_m_minus_r', 'gain_m_minus_r', 'gain_source_m_minus_r', 'membrane_minus_raw_sufficient']:
                vals = [v[k] for v in run]
                across[k + '_baseline'] = ref[k]
                across[k + '_min'] = min(vals)
                across[k + '_median'] = stats.median(vals)
                across[k + '_max'] = max(vals)
                across[k + '_negative_n'] = sum((x < 0 for x in vals))
            sums.append(across)
dump('seed_summary.csv', sums)
