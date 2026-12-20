from materials import *
from itertools import product
import numpy as np
X = C / 'Expanded_database'
U = C / 'Comparison/Results'
I = C / 'Information_Assessment'
data = {r['UniqueID']: r for r in rd(X / 'Data/experimental_database.csv')}
pred = {}
errors = []
gainsout = []
gainby = []
mae = stats.fmean
M = 'GPR_Membrane6_N'
R = 'GPR_Raw_N'

def close(a, b):
    assert abs(a - b) < 1e-07, (a, b)
for coh, path in [(79, U / 'formal/predictions.csv'), (115, X / 'Results/formal/predictions.csv')]:
    a = rd(path)
    mods = sorted(set((r['model'] for r in a)))
    for p in a:
        obs = float(p.get('observed_kN', p.get('NuTest')))
        close(float(data[p['UniqueID']]['NuTest']), obs)
        close(abs(float(p['predicted_kN']) / obs - 1) * 100, float(p['APE_percent']))
        if p['scheme'] == 'source':
            assert p['task'] == 'source_' + p['SourceGroup']
            pred[coh, p['model'], p['UniqueID']] = float(p['predicted_kN'])
    for model in mods:
        for scheme in ['record', 'series', 'source']:
            v = [x for x in a if x['scheme'] == scheme and x['model'] == model]
            if not v:
                continue
            ex = defaultdict(list)
            src = defaultdict(list)
            for z in v:
                ex[z['UniqueID']].append(float(z['APE_percent']))
            for key, arr in ex.items():
                src[data[key]['SourceGroup']].append(mae(arr))
            ps = [mae(vec) for vec in ex.values()]
            ss = {k: mae(z) for k, z in src.items()}
            errors.append(dict(cohort=coh, scheme=scheme, model=model, n=len(ex), appearances=len(v), by_test_MAPE=mae(ps), p90=float(np.quantile(ps, 0.9)), by_source_MAPE=mae(ss.values()), worst=max(ss, key=ss.get), max_MAPE=max(ss.values())))
dump('prediction_errors.csv', errors)
assert len(pred) == (79 + 115) * 4

def logm(r):
    d, t, f, y, j, frp = [float(r[k]) for k in ('D', 'ts', 'NativeFC', 'fy', 'Tf', 'NativeF')]
    diam = d - 2 * t
    return math.log(math.pi * (diam ** 2 * f / 4 + math.sqrt(2.92) * diam * t * y + 1.7 * diam * j * frp) / (d * d * f))
lr = {k: logm(v) for k, v in data.items() if v['Cohort'].startswith('Original')}
fixed = {(r['UniqueID'], r['anchor_kernel']): r for r in rd(U / 'mechanism/fixed_kernel_reference_decomposition.csv')}
bounds = rd(U / 'mechanism/reference_limits.csv')
positive = Counter()
for b in bounds:
    uid = b['UniqueID']
    s = b['source']
    model = b['model']
    z = fixed[uid, model]
    shift = lr[uid] - mae((v for k, v in lr.items() if data[k]['SourceGroup'] != s))
    close(shift, float(b['log_ratio_shift']))
    width = math.sqrt(float(b['variance_reduction']) * float(b['prior_signal_variance']) * float(b['squared_training_norm']))
    close(width, float(b['maximum_abs_correction']))
    c = float(b['actual_correction'])
    assert abs(c) <= width + 1e-10
    close(shift - c, float(b['fixed_kernel_log_contrast']))
    close(shift - c, math.log(float(z['frozen_M_prediction_kN']) / float(z['frozen_N_prediction_kN'])))
    close(shift - c + float(z['refitting_effect_log']), math.log(float(z['actual_M_prediction_kN']) / float(z['actual_N_prediction_kN'])))
    flag = int(shift > width) - int(shift < -width)
    assert flag == int(b['guaranteed_sign'])
    if flag:
        positive[s, model, flag] += 1
for r in rd(U / 'analysis/strict_gain_predictions.csv'):
    a, b = (r['from_id'], r['to_id'])
    m = r['model']
    close(pred[79, m, b] - pred[79, m, a], float(r['predicted_gain_kN']))
    close(float(data[b]['NuTest']) - float(data[a]['NuTest']), float(r['observed_gain_kN']))
incr = rd(I / 'Results/mechanical_training_increments.csv')
slopes = {r['omitted']: r for r in rd(D / 'mechanical_slopes.csv')}

def avgpred(c, m, seq):
    return mae((pred[c, m, k] for k in seq.split('|')))
for n, subset in [(79, 'original'), (115, 'original'), (115, 'expanded')]:
    for mod in mods + (['Mechanical_calibrated', 'Mean_ratio', 'Median_ratio', 'L1_normalized'] if subset == 'expanded' else []):
        u = defaultdict(lambda: defaultdict(list))
        zlist = []
        ests = []
        real = []
        absreal = []
        ids = set()
        for v in incr:
            src = v['source']
            g = v['group']
            a, b = (v['lower_ids'], v['upper_ids'])
            if subset == 'original' and (not data[a.split('|')[0]]['Cohort'].startswith('Original')):
                continue
            if mod in mods:
                y = avgpred(n, mod, b) - avgpred(n, mod, a)
            else:
                y = float(slopes[src][mod]) * float(v['mechanical_gain_kN'])
            y0 = float(v['observed_gain_kN'])
            e = abs(y - y0)
            u[src][g].append(e)
            zlist.append(e)
            ests.append(y)
            real.append(y0)
            ids.update((a + '|' + b).split('|'))
            gainsout.append(dict(fit=n, population=subset, model=mod, source=src, group=g, observed_kN=y0, predicted_kN=y, abs_error_kN=e))
        bysrc = {s: mae((mae(j) for j in v.values())) for s, v in u.items()}
        e1 = mae(zlist)
        e2 = mae(bysrc.values())
        cc = mae((abs(pred[n, mod, k] - float(data[k]['NuTest'])) for k in ids)) if mod in mods else ''
        gainby.append(dict(fit=n, population=subset, model=mod, adjacent=len(real), positive=sum((a > 0 for a in real)), pred_positive=sum((a > 0 for a in ests)), matched_specimens=len(ids), capacity_MAE_kN=cc, gain_MAE_kN=e1, source_gain_MAE_kN=e2))
dump('gain_endpoints.csv', gainsout)
dump('gain_estimands.csv', gainby)
forms = rd(C / 'Classical_Benchmarks/Results/controlled_gain_predictions.csv')
out = []
for f in sorted(set((r['Formula'] for r in forms))):
    v = [r for r in forms if r['Formula'] == f and r['Model'] == f]
    for h in [''] + sorted(set((r['SourceGroup'] for r in v))):
        sub = [r for r in v if r['SourceGroup'] != h]
        a = [float(r['AbsGainError_kN']) for r in sub]
        b = [abs(avgpred(115, R, r['HighIDs']) - avgpred(115, R, r['LowIDs']) - float(r['ObservedGain_kN'])) for r in sub]
        out.append(dict(formula=f, omit_from_mean=h or 'none', n=len(a), formula_MAE=mae(a), raw_MAE=mae(b), raw_minus_formula=mae(b) - mae(a)))
dump('formula_by_omission.csv', out)
frozen = rd(C / 'Frozen_transfer/Results/external_capacity_errors.csv')
fr = [r for r in frozen if r['Campaign'] == 'Ostrowski2020']
assert len(fr) == 36
lev = sorted(set((float(r['Tf']) for r in fr)))
obs = []
fpr = {}
for m in mods:
    a = [r for r in fr if r['Model'] == m]
    for z in a:
        close(float(z['NuTest']), float(z['OriginalPeakStress_MPa']) * math.pi * float(z['D']) ** 2 / 4000)
    fpr[m] = np.array([mae((float(z['Prediction_kN']) for z in a if float(z['Tf']) == l)) for l in lev])
    if not obs:
        obs = [[float(z['NuTest']) for z in a if float(z['Tf']) == l] for l in lev]
    close(np.mean(abs(np.diff(fpr[m]) - np.diff(np.mean(obs, axis=1)))), next((float(t['absolute_gain_error_kN']) for t in rd(C / 'Frozen_transfer/Results/increment_metrics_by_group.csv') if t['Model'] == m)))
combos = []
for ix, arr in enumerate(product(*obs)):
    rec = {m: float(np.mean(abs(np.diff(fpr[m]) - np.diff(arr)))) for m in mods}
    combos.append(dict(combination=ix + 1, thinnest_kN=arr[0], middle_kN=arr[1], largest_kN=arr[2], **rec))
for m in mods:
    close(max((abs(x - y) for x, y in zip(sorted((t[m] for t in combos)), sorted((float(z[m + '_gain_MAE_kN']) for z in rd(C / 'Frozen_transfer/Results/replicate_selection_enumeration.csv')))))), 0)
dump('individual_sensitivity.csv', combos)
