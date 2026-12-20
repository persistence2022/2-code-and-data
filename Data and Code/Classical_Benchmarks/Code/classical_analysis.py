from pathlib import Path
import csv, json, math, statistics, hashlib, argparse, sys, platform
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
FORMULAS = ('Ding2018', 'Hassanein2023', 'Tao2007')
MODELS = ('GPR_Raw_N', 'GPR_Membrane6_N', 'KRR_Raw_N', 'KRR_Membrane6_N')
CONTROL_KEYS = ('SourceGroup', 'FRPType', 'D', 'ts', 'L', 'fy', 'NativeFC', 'NativeF', 'Ef', 'Es')
OVERLAP = {'Ding2018': ('Ding', 'Tao', 'Wei2014'),
           'Hassanein2023': ('Che', 'Ding', 'Lu', 'Tao', 'Wei2014', 'DengLi', 'Hu', 'Zeng', 'Xiong'),
           'Tao2007': ('Tao',)}
DOI = {'Ding2018': '10.1016/j.tws.2018.01.015',
       'Hassanein2023': '10.1016/j.tws.2023.111207',
       'Tao2007': '10.1260/136943307780150814'}

def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fields is None:
        raise ValueError('No rows or columns for ' + str(path))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def num(r, k):
    return float(r[k]) if str(r.get(k, '')).strip() else float('nan')

def truth(v):
    return str(v).lower() in ('true', '1')

def finitepositive(v):
    return math.isfinite(v) and v > 0

def concrete(r, formula):
    cube, cylinder = num(r, 'MeasuredCube_MPa'), num(r, 'MeasuredCylinder_MPa')
    if formula == 'Ding2018':
        return (0.4 * cube ** (7 / 6) if finitepositive(cube) else float('nan'), 'Measured cube with published 0.4 fcu^(7/6) conversion')
    if formula == 'Tao2007':
        return cylinder, 'Direct measured cylinder'
    if finitepositive(cylinder):
        return cylinder, 'Direct measured cylinder'
    return ((0.76 + 0.2 * math.log10(cube / 19.6)) * cube if finitepositive(cube) else float('nan'), 'Measured cube with published Hassanein conversion')

def domain_descriptor(r, formula, fc):
    if formula == 'Ding2018':
        ranges = {'D': (127, 305), 'ts': (1.5, 6.6), 'L': (400, 900),
                  'Tf': (0, 5.6), 'fy': (250, 657), 'MeasuredCube_MPa': (35.5, 58.5),
                  'NativeF': (897, 4470)}
        outside = [k for k, (lo, hi) in ranges.items() if not lo <= num(r, k) <= hi]
        detail = 'Printed p9 range paragraph. Its Table2 includes values outside those ranges, including steel yield 230 MPa.'
    elif formula == 'Hassanein2023':
        ranges = {'D': (85, 305), 'ts': (1, 7.5), 'L': (200, 900),
                  'fy': (226, 466.5), 'NativeF': (1260, 4900)}
        outside = [k for k, (lo, hi) in ranges.items() if not lo <= num(r, k) <= hi]
        if not 14.15 <= fc <= 140.3:
            outside.append('native_concrete')
        if not 1.96 <= num(r, 'L') / num(r, 'D') <= 4.50:
            outside.append('L_over_D')
        detail = 'Table1 reported database envelope. Thickness-per-ply ranges are not total-jacket-thickness restrictions.'
    else:
        outside = []
        detail = 'No universal numerical validity envelope claimed. Four original wrapped circular specimens have D156/250, ts3, L470/750 and one/two 0.17-mm plies.'
    return '|'.join(outside), detail

def eligibility(r, formula):
    fc, basis = concrete(r, formula)
    reasons = []
    if r['FRPType'] not in (('CFRP', 'GFRP') if formula == 'Hassanein2023' else ('CFRP',)):
        reasons.append('Fibre family outside published formula scope')
    if not finitepositive(fc):
        reasons.append('Measured cube strength unavailable' if formula == 'Ding2018' else 'Direct measured cylinder strength unavailable' if formula == 'Tao2007' else 'Native concrete input unavailable')
    D, t, T, L, fy, ff = [num(r, k) for k in ('D', 'ts', 'Tf', 'L', 'fy', 'NativeF')]
    if not all(finitepositive(v) for v in (D, t, T, L, fy, ff)):
        reasons.append('Nonpositive or nonfinite geometry/material value')
    if not (D > 2 * t > 0):
        reasons.append('Invalid solid-core annular geometry')
    if not (D > 0 and 0 < L / D <= 5):
        reasons.append('Outside declared short-column loading contract')
    if not r.get('LoadingContract', '').startswith('Concentric monotonic full-section'):
        reasons.append('Required loading evidence absent')
    outside, detail = domain_descriptor(r, formula, fc)
    return dict(Formula=formula, UniqueID=r['UniqueID'], SourceGroup=r['SourceGroup'],
                FRPType=r['FRPType'], Eligible=not reasons,
                EligibilityReason=' | '.join(reasons) if reasons else 'Published fibre, native-input and loading contract satisfied',
                MeasuredCube_MPa=r['MeasuredCube_MPa'], MeasuredCylinder_MPa=r['MeasuredCylinder_MPa'],
                FormulaConcrete_MPa=fc if math.isfinite(fc) else '', ConcreteBasis=basis,
                ConcreteMeasurementBasis=r['ConcreteMeasurementBasis'],
                KnownFormulaSourceOverlap=r['SourceGroup'] in OVERLAP[formula],
                OutsideReportedRangeVariables=outside, ReportedRangeInterpretation=detail,
                FRPPropertyDefinition=r['FRPPropertyDefinition'], SourceLocator=r['SourceLocator'],
                FormulaDOI=DOI[formula])

def formula_values(r, formula):
    e = eligibility(r, formula)
    if not e['Eligible']:
        return None
    fc = float(e['FormulaConcrete_MPa'])
    D, t, T, fy, ff = [num(r, k) for k in ('D', 'ts', 'Tf', 'fy', 'NativeF')]
    d = D - 2 * t
    Ac = math.pi * d * d / 4
    As = math.pi * (D * D - d * d) / 4
    Af = math.pi * ((D + 2 * T) ** 2 - D * D) / 4
    g, p, lit = float('nan'), float('nan'), float('nan')
    if formula == 'Ding2018':
        N = (Ac * fc + 1.7 * As * fy + 1.7 * Af * ff) / 1000
    elif formula == 'Tao2007':
        N = (fc * (Ac + As) + 1.02 * As * fy * (Ac + As) / Ac + 1.15 * Af * ff) / 1000
    else:
        c, q = (2.1253, 0.929) if r['FRPType'] == 'CFRP' else (1.2022, 0.85)
        g = min(1, max(0.85, 1.85 * d ** (-0.135)))
        p = c * math.sqrt(fy * ff) * (D / math.sqrt(t * T)) ** (-q)
        fcc = g * fc + 2.86 * p
        N = (As * fy + Ac * fcc) / 1000
        lit = (As * fy + Ac * (g * fcc + 2.86 * p)) / 1000
    return dict(Ac_mm2=Ac, As_mm2=As, Af_mm2=Af, fc_MPa=fc, Gamma=g, Pressure_MPa=p,
                Predicted_kN=N, LiteralEq37_kN=lit)

def independent_value(r, formula):
    fc, _ = concrete(r, formula)
    D, t, T, fy, ff = [num(r, k) for k in ('D', 'ts', 'Tf', 'fy', 'NativeF')]
    Ac = math.pi * (D / 2 - t) ** 2
    As, Af = math.pi * t * (D - t), math.pi * T * (D + T)
    xs, xf = As * fy / (Ac * fc), Af * ff / (Ac * fc)
    if formula == 'Ding2018':
        return Ac * fc * (1 + 1.7 * xs + 1.7 * xf) / 1000
    if formula == 'Tao2007':
        return ((1 + 1.02 * xs) * fc * (Ac + As) + 1.15 * xf * fc * Ac) / 1000
    c, q = (2.1253, 0.929) if r['FRPType'] == 'CFRP' else (1.2022, 0.85)
    gamma = max(0.85, min(1, 1.85 * (D - 2 * t) ** (-0.135)))
    pressure = c * math.sqrt(fy * ff) * (t * T / D ** 2) ** (q / 2)
    return (As * fy + Ac * (gamma * fc + 2.86 * pressure)) / 1000

def quant(values, p):
    a = sorted(values)
    k = (len(a) - 1) * p
    i = int(k)
    return a[i] + (k - i) * (a[min(i + 1, len(a) - 1)] - a[i])

def grouped_mean(rows, value, key):
    g = defaultdict(list)
    for r in rows:
        g[r[key]].append(value(r))
    return statistics.mean(statistics.mean(x) for x in g.values())

def capmetrics(rows):
    e = [r['Predicted_kN'] - r['Observed_kN'] for r in rows]
    ape = [abs(100 * v / r['Observed_kN']) for v, r in zip(e, rows)]
    return dict(N=len(rows), Sources=len({r['SourceGroup'] for r in rows}),
                MAPE_percent=statistics.mean(ape), MAE_kN=statistics.mean(map(abs, e)),
                RMSE_kN=math.sqrt(statistics.mean(v*v for v in e)), Bias_kN=statistics.mean(e),
                Bias_percent=statistics.mean(100*v/r['Observed_kN'] for v,r in zip(e,rows)),
                P90_APE_percent=quant(ape, .9),
                SourceEqualMAPE_percent=grouped_mean(rows, lambda r:100*abs(r['Predicted_kN']/r['Observed_kN']-1), 'SourceGroup'),
                SourceEqualMAE_kN=grouped_mean(rows, lambda r:abs(r['Predicted_kN']-r['Observed_kN']), 'SourceGroup'),
                SourceEqualRMSE_kN=math.sqrt(grouped_mean(rows, lambda r:(r['Predicted_kN']-r['Observed_kN'])**2, 'SourceGroup')),
                SourceEqualBias_kN=grouped_mean(rows, lambda r:r['Predicted_kN']-r['Observed_kN'], 'SourceGroup'),
                OverlapN=sum(r['KnownFormulaSourceOverlap'] for r in rows))

def gainmetrics(rows):
    return dict(Contrasts=len(rows), Groups=len({r['Group'] for r in rows}),
                Sources=len({r['SourceGroup'] for r in rows}),
                EndpointSpecimens=len(set().union(*(set(r['LowIDs'].split('|')+r['HighIDs'].split('|')) for r in rows))),
                MAE_kN=statistics.mean(r['AbsGainError_kN'] for r in rows),
                RMSE_kN=math.sqrt(statistics.mean(r['GainError_kN']**2 for r in rows)),
                Bias_kN=statistics.mean(r['GainError_kN'] for r in rows),
                CorrectDirection_fraction=statistics.mean(r['CorrectDirection'] for r in rows),
                GroupEqualMAE_kN=grouped_mean(rows, lambda r:r['AbsGainError_kN'], 'Group'),
                SourceEqualMAE_kN=grouped_mean(rows, lambda r:r['AbsGainError_kN'], 'SourceGroup'),
                GroupEqualBias_kN=grouped_mean(rows, lambda r:r['GainError_kN'], 'Group'),
                SourceEqualBias_kN=grouped_mean(rows, lambda r:r['GainError_kN'], 'SourceGroup'))

def controlled_groups(rows):
    groups = defaultdict(list)
    for r in rows:
        key = tuple(r[k] if k in ('SourceGroup','FRPType') else num(r,k) for k in CONTROL_KEYS)
        groups[key].append(r)
    out = []
    for j, (key, group) in enumerate(sorted(groups.items())):
        levels = sorted({num(r,'Tf') for r in group if num(r,'Tf') > 0})
        if len(levels) < 2:
            continue
        for low,high in zip(levels[:-1],levels[1:]):
            a,b = ([r for r in group if num(r,'Tf') == t] for t in (low,high))
            out.append(dict(Group='control_'+str(j+1), SourceGroup=key[0], FRPType=key[1],
                            Tf_low=low,Tf_high=high, low=a,high=b))
    return out

def check_close(a,b,label,tolerance=1e-7):
    if not math.isclose(a,b,rel_tol=0,abs_tol=tolerance):
        raise AssertionError((label,a,b,a-b))

def run(verification_dir=None, output_dir=None):
    out = Path(output_dir) if output_dir is not None else ROOT / 'Results'
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT/'Config/input_manifest.json').read_text())
    for rel, expected in manifest.items():
        actual=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
        assert actual==expected, ('Input changed',rel)
    rows=read(ROOT/'Data/experimental_inputs.csv')
    preds=read(ROOT/'Data/source_heldout_predictions.csv')
    decisions=read(ROOT/'Data/formula_eligibility.csv')
    tasks={t['task']:t for t in json.loads((ROOT/'Config/source_heldout_tasks.json').read_text())}
    assert len(rows)==115 and len({r['UniqueID'] for r in rows})==115
    adb={r['UniqueID']:r for r in rows}
    pdb={(r['model'],r['UniqueID']):r for r in preds}
    assert len(preds)==len(pdb)==460
    for r in preds:
        a=adb[r['UniqueID']]
        t=tasks[r['task']]
        assert r['scheme']=='source' and r['model'] in MODELS
        assert r['UniqueID'] in t['test_ids']
        assert r['SourceGroup']==a['SourceGroup']==t['source']
        assert all(rows[i]['SourceGroup']!=r['SourceGroup'] for i in t['train'])
        check_close(num(r,'NuTest'),num(a,'NuTest'),'Observed target',1e-10)
    edb={(d['Formula'],d['UniqueID']):d for d in decisions}
    assert len(edb)==len(decisions)==345
    for f in FORMULAS:
        for r in rows:
            fresh=eligibility(r,f)
            saved=edb[f,r['UniqueID']]
            for k,v in fresh.items():
                if isinstance(v,bool):
                    assert v==truth(saved[k]), (f,r['UniqueID'],k)
                elif isinstance(v,float):
                    check_close(v,float(saved[k]),'Eligibility '+k,1e-12)
                else:
                    assert str(v)==saved[k], (f,r['UniqueID'],k)
    fvals={}
    max_algebra=0
    for f in FORMULAS:
        for r in rows:
            v=formula_values(r,f)
            if v is not None:
                fvals[f,r['UniqueID']]=v
                independent=independent_value(r,f)
                max_algebra=max(max_algebra,abs(v['Predicted_kN']-independent))
                check_close(v['Predicted_kN'],independent,'Independent formula algebra')
                check_close(v['As_mm2']+v['Ac_mm2'],math.pi*num(r,'D')**2/4,'Area partition',1e-8)
    reference=read(ROOT/'Data/reference_classical_capacities.csv')
    max_replay=0
    for r in reference:
        key=r['Model'],r['UniqueID']
        assert truth(r['Eligible'])==(key in fvals)
        if key in fvals:
            delta=abs(fvals[key]['Predicted_kN']-num(r,'Predicted_kN'))
            max_replay=max(max_replay,delta)
            check_close(fvals[key]['Predicted_kN'],num(r,'Predicted_kN'),'Existing formula replay')
    assert len(reference)==237
    cap=[]
    for f in FORMULAS:
        for a in rows:
            uid=a['UniqueID']
            if (f,uid) not in fvals: continue
            for m in (f,*MODELS):
                value=fvals[f,uid]['Predicted_kN'] if m==f else num(pdb[m,uid],'predicted_kN')
                cap.append(dict(Formula=f,Model=m,UniqueID=uid,SourceGroup=a['SourceGroup'],FRPType=a['FRPType'],
                    Observed_kN=num(a,'NuTest'),Predicted_kN=value,
                    KnownFormulaSourceOverlap=a['SourceGroup'] in OVERLAP[f],
                    AbsError_kN=abs(value-num(a,'NuTest')),APE_percent=100*abs(value/num(a,'NuTest')-1)))
    write(out/'capacity_predictions.csv',cap)
    allcommon={r['UniqueID'] for r in rows if all((f,r['UniqueID']) in fvals for f in FORMULAS)}
    cm=[]; cs=[]
    for f in FORMULAS:
        for m in (f,*MODELS):
            z=[r for r in cap if r['Formula']==f and r['Model']==m]
            for subset in ('NativeEligible','KnownFormulaSourceOverlap','NoListedFormulaSourceOverlap','AllThreeCommon'):
                q=z if subset=='NativeEligible' else [r for r in z if r['KnownFormulaSourceOverlap']] if subset=='KnownFormulaSourceOverlap' else [r for r in z if not r['KnownFormulaSourceOverlap']] if subset=='NoListedFormulaSourceOverlap' else [r for r in z if r['UniqueID'] in allcommon]
                if q: cm.append(dict(Formula=f,Model=m,Subset=subset,**capmetrics(q)))
            for source in sorted({r['SourceGroup'] for r in z}):
                cs.append(dict(Formula=f,Model=m,SourceGroup=source,**capmetrics([r for r in z if r['SourceGroup']==source])))
    write(out/'capacity_metrics.csv',cm)
    write(out/'capacity_by_source.csv',cs)
    contrasts=controlled_groups(rows)
    assert len(contrasts)==48
    original_gain=read(ROOT/'Data/reference_controlled_increments.csv')
    gainref={(r['model'],r['group'],float(r['Tf_low']),float(r['Tf_high'])):r for r in original_gain}
    assert len(gainref)==192
    max_gain_reconstruction=0
    for c in contrasts:
        for m in MODELS:
            ref=gainref[m,c['Group'],c['Tf_low'],c['Tf_high']]
            for level,label in [('low','low'),('high','high')]:
                assert set(r['UniqueID'] for r in c[level])==set(ref[label+'_ids'].split('|'))
                obs=statistics.mean(num(r,'NuTest') for r in c[level])
                est=statistics.mean(num(pdb[m,r['UniqueID']],'predicted_kN') for r in c[level])
                max_gain_reconstruction=max(max_gain_reconstruction,abs(est-num(ref,'predicted_'+label+'_kN')))
                check_close(obs,num(ref,'observed_'+label+'_kN'),'Control observed means')
                check_close(est,num(ref,'predicted_'+label+'_kN'),'Control prediction means')
    gain=[]; gainelig=[]
    for f in FORMULAS:
        for c in contrasts:
            ok=all((f,r['UniqueID']) in fvals for r in c['low']+c['high'])
            gainelig.append(dict(Formula=f,Group=c['Group'],SourceGroup=c['SourceGroup'],FRPType=c['FRPType'],Tf_low=c['Tf_low'],Tf_high=c['Tf_high'],
                Eligible=ok,LowIDs='|'.join(r['UniqueID'] for r in c['low']),HighIDs='|'.join(r['UniqueID'] for r in c['high']),
                Reason='Both adjacent observed positive-thickness levels satisfy native formula contract' if ok else 'At least one endpoint fails native formula contract'))
            if not ok: continue
            for m in (f,*MODELS):
                vals={}
                for level in ('low','high'):
                    obs=statistics.mean(num(r,'NuTest') for r in c[level])
                    est=statistics.mean(fvals[f,r['UniqueID']]['Predicted_kN'] if m==f else num(pdb[m,r['UniqueID']],'predicted_kN') for r in c[level])
                    vals[level]=(obs,est)
                ylo,plo=vals['low']; yhi,phi=vals['high']
                observed,predicted=yhi-ylo,phi-plo
                gain.append(dict(Formula=f,Model=m,Group=c['Group'],SourceGroup=c['SourceGroup'],FRPType=c['FRPType'],
                    Tf_low=c['Tf_low'],Tf_high=c['Tf_high'],N_low=len(c['low']),N_high=len(c['high']),
                    LowIDs='|'.join(r['UniqueID'] for r in c['low']),HighIDs='|'.join(r['UniqueID'] for r in c['high']),
                    ObservedLow_kN=ylo,ObservedHigh_kN=yhi,PredictedLow_kN=plo,PredictedHigh_kN=phi,
                    ObservedGain_kN=observed,PredictedGain_kN=predicted,GainError_kN=predicted-observed,
                    AbsGainError_kN=abs(predicted-observed),CorrectDirection=(predicted>0)-(predicted<0)==(observed>0)-(observed<0),
                    KnownFormulaSourceOverlap=c['SourceGroup'] in OVERLAP[f]))
    write(out/'gain_eligibility.csv',gainelig)
    write(out/'controlled_gain_predictions.csv',gain)
    gm=[];gs=[]
    for f in FORMULAS:
        for m in (f,*MODELS):
            z=[r for r in gain if r['Formula']==f and r['Model']==m]
            for subset in ('NativeEligible','KnownFormulaSourceOverlap','NoListedFormulaSourceOverlap'):
                q=z if subset=='NativeEligible' else [r for r in z if r['KnownFormulaSourceOverlap']] if subset=='KnownFormulaSourceOverlap' else [r for r in z if not r['KnownFormulaSourceOverlap']]
                if q:gm.append(dict(Formula=f,Model=m,Subset=subset,**gainmetrics(q)))
            for source in sorted({r['SourceGroup'] for r in z}):
                gs.append(dict(Formula=f,Model=m,SourceGroup=source,**gainmetrics([r for r in z if r['SourceGroup']==source])))
    write(out/'gain_metrics.csv',gm)
    write(out/'gain_by_source.csv',gs)
    main_table=[]
    for f in FORMULAS:
        subset={r['Model']:r for r in gm if r['Formula']==f and r['Subset']=='NativeEligible'}
        b=subset[f]
        main_table.append(dict(Formula=f,Contrasts=b['Contrasts'],Groups=b['Groups'],Sources=b['Sources'],
            EndpointSpecimens=b['EndpointSpecimens'],Formula_MAE_kN=b['MAE_kN'],
            Raw_GPR_MAE_kN=subset['GPR_Raw_N']['MAE_kN'],Membrane_GPR_MAE_kN=subset['GPR_Membrane6_N']['MAE_kN']))
    write(out/'main_gain_comparison_table.csv',main_table)
    differences=[]
    for f in FORMULAS:
        for subset in ('NativeEligible','KnownFormulaSourceOverlap','NoListedFormulaSourceOverlap'):
            baseline_c=next((r for r in cm if (r['Formula'],r['Model'],r['Subset'])==(f,f,subset)),None)
            baseline_g=next((r for r in gm if (r['Formula'],r['Model'],r['Subset'])==(f,f,subset)),None)
            if baseline_c is None:continue
            for m in MODELS:
                mc=next(r for r in cm if (r['Formula'],r['Model'],r['Subset'])==(f,m,subset))
                mg=next((r for r in gm if (r['Formula'],r['Model'],r['Subset'])==(f,m,subset)),None)
                d=dict(Formula=f,Model=m,Subset=subset,N=mc['N'],Sources=mc['Sources'],
                    MAPE_difference_pp=mc['MAPE_percent']-baseline_c['MAPE_percent'],
                    SourceEqualMAPE_difference_pp=mc['SourceEqualMAPE_percent']-baseline_c['SourceEqualMAPE_percent'],
                    CapacityMAE_difference_kN=mc['MAE_kN']-baseline_c['MAE_kN'])
                d.update(dict(Contrasts=mg['Contrasts'] if mg else 0,
                    GainMAE_difference_kN=mg['MAE_kN']-baseline_g['MAE_kN'] if mg else '',
                    GroupEqualGainMAE_difference_kN=mg['GroupEqualMAE_kN']-baseline_g['GroupEqualMAE_kN'] if mg else '',
                    SourceEqualGainMAE_difference_kN=mg['SourceEqualMAE_kN']-baseline_g['SourceEqualMAE_kN'] if mg else ''))
                differences.append(d)
    write(out/'paired_model_minus_formula.csv',differences)
    literal=[]
    for r in rows:
        key='Hassanein2023',r['UniqueID']
        if key not in fvals:continue
        v=fvals[key]
        literal.append(dict(UniqueID=r['UniqueID'],SourceGroup=r['SourceGroup'],Observed_kN=num(r,'NuTest'),
            PrimaryEqs30_33_kN=v['Predicted_kN'],LiteralEq37_kN=v['LiteralEq37_kN'],
            Difference_kN=v['LiteralEq37_kN']-v['Predicted_kN']))
    write(out/'hassanein_notation_sensitivity.csv',literal)
    arithmetic=[dict(Formula=f,UniqueID=uid,**v) for (f,uid),v in fvals.items()]
    write(out/'formula_components.csv',arithmetic)
    summary=dict(specimens=115,sources=len({r['SourceGroup'] for r in rows}),
        eligible_specimens={f:sum((f,r['UniqueID']) in fvals for r in rows) for f in FORMULAS},
        all_three_common_specimens=len(allcommon),original_controlled_contrasts=len(contrasts),
        capacity=[r for r in cm if r['Subset']=='NativeEligible'],
        gains=[r for r in gm if r['Subset']=='NativeEligible'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    checks=dict(status='PASS',Python=platform.python_version(),InputHashes=manifest,
        SourceHeldoutPredictions=460,SourceTasks=len(tasks),EligibilityCases=345,
        OldFormulaEligibilityReplays=len(reference),IndependentFormulaChecks=len(fvals),
        MaxAlgebraDifference_kN=max_algebra,MaxArchivedFormulaDifference_kN=max_replay,
        ReconstructedControlledContrasts=48,ReconstructedKernelGains=192,
        MaxArchivedControlMeanDifference_kN=max_gain_reconstruction)
    if verification_dir:
        verification_dir=Path(verification_dir);verification_dir.mkdir(parents=True,exist_ok=True)
        (verification_dir/'python_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(json.dumps(dict(checks=checks,eligible_specimens=summary['eligible_specimens']),indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verification-dir',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args();run(args.verification_dir,args.output)
