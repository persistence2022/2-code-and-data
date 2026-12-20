from pathlib import Path
import csv, json, math, statistics, hashlib, datetime, platform, itertools
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data'
OUT = ROOT / 'Results'
FORMULAS = ('Ding2018', 'Hassanein2023', 'Tao2007')
MODELS = ('GPR_Raw_N', 'GPR_Membrane6_N', 'KRR_Raw_N', 'KRR_Membrane6_N')

def read(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def f(r, k):
    return float(r[k]) if r[k] else float('nan')

def truth(v):
    return str(v).lower() in ('1', 'true')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def native(a, name):
    cube = f(a, 'ReportedCube_MPa')
    cyl = f(a, 'ReportedCylinder_MPa')
    if name == 'Ding2018':
        fc = 0.4 * cube ** (7 / 6)
    elif name == 'Tao2007':
        fc = cyl
    else:
        fc = cyl if math.isfinite(cyl) else (0.76 + 0.2 * math.log10(cube / 19.6)) * cube
    D, t, T, L, fy, F = [f(a, k) for k in ('D', 'ts', 'Tf', 'L', 'fy', 'NativeF')]
    fam = a['FRPType'] in (('CFRP', 'GFRP') if name == 'Hassanein2023' else ('CFRP',))
    ok = fam and D > 2 * t > 0 and (T > 0) and (0 < L / D <= 5) and all((math.isfinite(x) and x > 0 for x in (fc, fy, F, D, t, T, L)))
    if not ok:
        return (ok, fc, float('nan'), float('nan'))
    Ac = math.pi * (D / 2 - t) ** 2
    As = math.pi * t * (D - t)
    Af = math.pi * T * (D + T)
    ps = As * fy / (Ac * fc)
    pf = Af * F / (Ac * fc)
    if name == 'Ding2018':
        N = Ac * fc * (1 + 1.7 * ps + 1.7 * pf) / 1000
        lit = float('nan')
    elif name == 'Tao2007':
        N = ((1 + 1.02 * ps) * fc * (Ac + As) + 1.15 * pf * fc * Ac) / 1000
        lit = float('nan')
    else:
        c, p = (2.1253, 0.929) if a['FRPType'] == 'CFRP' else (1.2022, 0.85)
        g = max(0.85, min(1, 1.85 * (D - 2 * t) ** (-0.135)))
        pressure = c * math.sqrt(fy * F) * (t * T / D ** 2) ** (p / 2)
        fcc = g * fc + 2.86 * pressure
        N = (As * fy + Ac * fcc) / 1000
        lit = (As * fy + Ac * (g * fcc + 2.86 * pressure)) / 1000
    return (ok, fc, N, lit)

def overlap(name, source):
    return source in {'Ding2018': ('Ding', 'Tao', 'Wei2014'), 'Hassanein2023': ('Che', 'Ding', 'Lu', 'Tao', 'Wei2014'), 'Tao2007': ('Tao',)}[name]

def quant(v, p):
    v = sorted(v)
    h = (len(v) - 1) * p
    i = int(h)
    return v[i] + (h - i) * (v[min(i + 1, len(v) - 1)] - v[i])

def metrics(z):
    e = [100 * (r['Predicted_kN'] / r['Observed_kN'] - 1) for r in z]
    d = [r['Predicted_kN'] - r['Observed_kN'] for r in z]
    sources = sorted(set((r['SourceGroup'] for r in z)))
    return dict(N=len(z), SourceCount=len(sources), KnownFormulaSourceOverlapN=sum((r['KnownFormulaSourceOverlap'] for r in z)), MAPE_pct=statistics.mean(map(abs, e)), P90_APE_pct=quant(list(map(abs, e)), 0.9), SourceEqualMAPE_pct=statistics.mean((statistics.mean((abs(e[i]) for i, r in enumerate(z) if r['SourceGroup'] == s)) for s in sources)), MAE_kN=statistics.mean(map(abs, d)), RMSE_kN=math.sqrt(statistics.mean((v * v for v in d))), Bias_pct=statistics.mean(e), MaxOver_pct=max(0, max(e)), MinSigned_pct=min(e))
checks = []
numcomp = 0
maxdelta = 0

def eq(a, b, where, tol=1e-07):
    global numcomp, maxdelta
    numcomp += 1
    if isinstance(a, bool):
        assert a == truth(b), (where, a, b)
        return
    b = float(b) if b != '' else float('nan')
    if not math.isfinite(a):
        assert not math.isfinite(b), (where, a, b)
        return
    delta = abs(a - b)
    maxdelta = max(maxdelta, delta)
    assert delta < tol, (where, a, b, delta)

def main():
    A = read(DATA / 'main79.csv')
    V = read(DATA / 'hierarchical_source_heldout_capacity_predictions.csv')
    R = read(DATA / 'native_formula_eligibility.csv')
    H = read(DATA / 'native_formula_predictions_archived.csv')
    assert len(A) == 79 and len({a['UniqueID'] for a in A}) == 79 and (len(V) == 316)
    adb = {a['UniqueID']: a for a in A}
    vdb = {(v['model'], v['UniqueID']): v for v in V}
    rdb = {(r['Model'], r['UniqueID']): r for r in R}
    hdb = {(r['Model'], r['UniqueID']): r for r in H}
    tasks = json.loads((DATA / 'hierarchical_tasks.json').read_text(encoding='utf-8-sig'))
    source_tasks = {t['task']: t for t in tasks if t['scheme'] == 'source'}
    for v in V:
        a = adb[v['UniqueID']]
        t = source_tasks[v['task']]
        assert v['model'] in MODELS and v['scheme'] == 'source' and (not truth(v['source_seen'])) and (not truth(v['series_seen']))
        assert v['SourceGroup'] == a['SourceGroup'] and v['UniqueID'] in t['test_ids']
        assert all((A[ix]['SourceGroup'] != v['SourceGroup'] for ix in t['train']))
        eq(f(a, 'NuTest'), v['observed_kN'], 'source_capacity_observed')
    checks.append('316 frozen hierarchical predictions have unique model/specimen keys and truly omit each test source in copied task memberships')
    ledger = {}
    pred = {}
    literals = {}
    for name in FORMULAS:
        for a in A:
            uid = a['UniqueID']
            s = a['SourceGroup']
            ok, fc, n, lit = native(a, name)
            r = rdb[name, uid]
            h = hdb[name, uid]
            assert ok == truth(r['native_input_available']) == truth(h['Eligible'])
            eq(fc, r['native_fc_MPa'], f'{name}:{uid}:fc', 1e-10)
            eq(n, h['Predicted_kN'], f'{name}:{uid}:archived_capacity')
            ledger[name, uid] = dict(Formula=name, UniqueID=uid, SourceGroup=s, FRPType=a['FRPType'], Eligible=ok, NativeConcrete_MPa=fc, FormulaPrediction_kN=n, Observed_kN=f(a, 'NuTest'), KnownFormulaSourceOverlap=overlap(name, s), NominalAreaBasisUnresolved=s == 'Mohammed2025')
            if not ok:
                continue
            for model in (name, *MODELS):
                p = n if model == name else f(vdb[model, uid], 'predicted_kN')
                obs = f(a, 'NuTest')
                pred[name, model, uid] = dict(Formula=name, Model=model, UniqueID=uid, SourceGroup=s, Observed_kN=obs, Predicted_kN=p, SignedError_pct=100 * (p / obs - 1), AbsError_kN=abs(p - obs), KnownFormulaSourceOverlap=overlap(name, s), NominalAreaBasisUnresolved=s == 'Mohammed2025')
            if name == 'Hassanein2023':
                literals[uid] = (n, lit)
    assert len(pred) == 715
    counts = {n: sum((x['Eligible'] for (fn, uid), x in ledger.items() if fn == n)) for n in FORMULAS}
    assert counts == dict(zip(FORMULAS, (33, 71, 39)))
    actual = read(OUT / 'formula_eligibility_recomputed.csv')
    assert len(actual) == 237
    for r in actual:
        x = ledger[r['Formula'], r['UniqueID']]
        for k in ('Eligible', 'NativeConcrete_MPa', 'FormulaPrediction_kN', 'Observed_kN', 'KnownFormulaSourceOverlap', 'NominalAreaBasisUnresolved'):
            eq(x[k], r[k], f'eligibility:{k}')
    actual = read(OUT / 'matched_predictions.csv')
    assert len(actual) == 715 and len({(r['Formula'], r['Model'], r['UniqueID']) for r in actual}) == 715
    for r in actual:
        x = pred[r['Formula'], r['Model'], r['UniqueID']]
        assert x['SourceGroup'] == r['SourceGroup']
        for k in ('Observed_kN', 'Predicted_kN', 'SignedError_pct', 'AbsError_kN', 'KnownFormulaSourceOverlap', 'NominalAreaBasisUnresolved'):
            eq(x[k], r[k], f'matched:{k}')
    checks.append('237 native-input/material eligibility cases and 715 matched model/formula rows reconstructed independently from raw inputs')
    eligible = {name: {uid for (n, uid), r in ledger.items() if n == name and r['Eligible']} for name in FORMULAS}
    common = set.intersection(*eligible.values())
    assert len(common) == 4
    allrows = list(pred.values())
    indmetrics = {}
    for name in FORMULAS:
        for model in (name, *MODELS):
            z = [r for r in allrows if r['Formula'] == name and r['Model'] == model]
            for sub in ('NativeEligible', 'KnownFormulaSourceOverlap', 'NoListedFormulaSourceOverlap', 'AllThreeCommon'):
                q = z if sub == 'NativeEligible' else [r for r in z if (r['KnownFormulaSourceOverlap'] if sub == 'KnownFormulaSourceOverlap' else not r['KnownFormulaSourceOverlap'] if sub == 'NoListedFormulaSourceOverlap' else r['UniqueID'] in common)]
                if q:
                    indmetrics[name, model, sub] = metrics(q)
    for file in ('matched_metrics_all_subsets.csv', 'TableS13_hierarchical_native_matched_comparison.csv'):
        actual = read(OUT / file)
        assert len(actual) == (60 if file.startswith('matched_') else 15)
        for r in actual:
            m = indmetrics[r['Formula'], r['Model'], r['Subset']]
            for k, x in m.items():
                eq(x, r[k], f'{file}:{k}')
    actual = read(OUT / 'matched_metrics_by_source.csv')
    assert len(actual) == 65
    for r in actual:
        q = [x for x in allrows if x['Formula'] == r['Formula'] and x['Model'] == r['Model'] and (x['SourceGroup'] == r['SourceGroup'])]
        for k, x in metrics(q).items():
            eq(x, r[k], f'by_source:{k}')
    for r in read(OUT / 'paired_model_minus_formula.csv'):
        z = [x for x in allrows if x['Formula'] == r['Formula'] and x['Model'] == r['Model']]
        b = [pred[r['Formula'], r['Formula'], x['UniqueID']] for x in z]
        m = metrics(z)
        mb = metrics(b)
        eq(m['MAPE_pct'] - mb['MAPE_pct'], r['MAPE_Model_minus_Formula_pp'], 'paired_mape')
        eq(m['SourceEqualMAPE_pct'] - mb['SourceEqualMAPE_pct'], r['SourceEqual_MAPE_Model_minus_Formula_pp'], 'paired_source_mape')
        eq(m['MAE_kN'] - mb['MAE_kN'], r['MAE_Model_minus_Formula_kN'], 'paired_mae')
        eq(sum((abs(x['SignedError_pct']) < abs(y['SignedError_pct']) for x, y in zip(z, b))), r['ModelLowerAPE_N'], 'paired_wins')
    checks.append('All 60 population-specific, 15 display, 65 source-specific and 12 paired-comparison metric rows independently reconstructed')
    for r in read(OUT / 'hassanein_eq37_notation_sensitivity.csv'):
        n, lit = literals[r['UniqueID']]
        eq(n, r['Primary_Eq30plus33_kN'], 'hassanein_primary')
        eq(lit, r['Literal_Eq37_substitution_kN'], 'hassanein_literal')
    for r in read(OUT / 'hassanein_notation_metrics.csv'):
        q = [dict(x) for x in allrows if x['Formula'] == 'Hassanein2023' and x['Model'] == 'Hassanein2023']
        for x in q:
            x['Predicted_kN'] = literals[x['UniqueID']][r['Model'] == 'Literal_Eq37_substitution']
        for k, v in metrics(q).items():
            eq(v, r[k], f'hassanein_metric:{k}')
    overlap_counts = {name: sum((overlap(name, adb[uid]['SourceGroup']) for uid in eligible[name])) for name in FORMULAS}
    assert overlap_counts == dict(zip(FORMULAS, (16, 44, 4)))
    checks.append('Fixed Hassanein Eq30+Eq33 and separate literal Eq37 sensitivity both checked; no accuracy-based interpretation selection')
    sources = json.loads((ROOT / 'Config/input_sources.json').read_text(encoding='utf8'))
    for name, expected in sources.items():
        assert sha(DATA / name) == expected, name
    g0 = {r['model']: r for r in read(DATA / 'archived_gain_metrics_by_weighting.csv')}
    g1 = {r['model']: r for r in read(DATA / 'hierarchical_increment_metrics_recomputed.csv')}
    for r in read(OUT / 'training_policy_gain_comparison.csv'):
        old = r['TrainingPolicy'] == 'dimensional_reference'
        base = (g0 if old else g1)[r['Model']]
        for output, original in zip(('Difference_MAE_kN', 'Group_MAE_kN', 'Source_MAE_kN'), ('pair_weighted_MAE_kN', 'strict_group_equal_MAE_kN', 'source_equal_MAE_kN') if old else ('difference_MAE_kN', 'group_MAE_kN', 'source_MAE_kN')):
            eq(f(base, original), r[output], 'tuning_policy')
    print(json.dumps(dict(eligible=counts, historical_overlap=overlap_counts,
                          common_ids=sorted(common), numeric_comparisons=numcomp,
                          max_absolute_difference=maxdelta), indent=2))
if __name__ == '__main__':
    main()
