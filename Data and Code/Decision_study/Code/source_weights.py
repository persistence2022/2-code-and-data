from materials import *
import numpy as np
m = 'GPR_Membrane6_N'
a = rd(C / 'Engineering_Assessment/Results/Assessment/all_scenarios_decisions.csv')
g = rd(C / 'Information_Assessment/Data/candidate_level_predictions.csv')
select = [r for r in a if r['policy'] == m and r['scenario'] in ('anchored_matched', 'descriptor_only') and (r['truth_domain'] == 'infeasible')]
v = defaultdict(list)
group = {}
spec = {}
for r in select:
    s = r['source']
    k = r['group']
    rr = r['scenario']
    grp = sorted([x for x in g if x['model'] == m and x['group'] == k], key=lambda z: float(z['Tf_mm']))
    y0 = float(grp[0]['observed_mean_kN'])
    p0 = float(grp[0]['predicted_mean_kN'])
    demand = float(r['demand_kN'])
    ph = max((float(x['predicted_mean_kN']) for x in grp[1:]))
    assert demand > max((float(x['observed_mean_kN']) for x in grp))
    rej = ph < demand if rr == 'descriptor_only' else y0 + ph - p0 < demand
    if rr=='descriptor_only':assert (max(ph,p0)<demand)==rej
    assert rej == (r['rejected'] == 'True')
    v[s, k, rr].append(int(rej))
    group[k] = s
res = []
rows = []
for s in sorted(set(group.values())):
    out = dict(source=s, groups=sum((n == s for n in group.values())), requests=sum((len(t) for (h, k, rr), t in v.items() if h == s and rr == 'anchored_matched')))
    for choice, tag in [('descriptor_only', 'screen'), ('anchored_matched', 'additive')]:
        xx = [np.mean(t) * 100 for (h, k, rr), t in v.items() if h == s and rr == choice]
        out[tag] = np.mean(xx)
    out['delta'] = out['additive'] - out['screen']
    rows.append(out)
for r in rows:
    r['delta_without_this_source'] = stats.mean((k['delta'] for k in rows if k['source'] != r['source']))
dump('infeasible_by_source.csv', rows)
res = []
for wt in ['source', 'group', 'request']:
    ans = dict(weight=wt)
    for choice, tag in [('descriptor_only', 'screen'), ('anchored_matched', 'additive')]:
        if wt == 'source':
            y = stats.mean((t[tag] for t in rows))
        if wt == 'group':
            y = 100 * stats.mean((stats.mean(t) for (h, k, rr), t in v.items() if rr == choice))
        if wt == 'request':
            y = 100 * stats.mean((x for (h, k, rr), t in v.items() if rr == choice for x in t))
        ans[tag] = y
    ans['delta'] = ans['additive'] - ans['screen']
    res.append(ans)
dump('infeasible_weights.csv', res)
