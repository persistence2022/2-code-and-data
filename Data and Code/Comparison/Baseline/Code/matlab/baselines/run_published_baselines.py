from pathlib import Path
import datetime, hashlib, json, math
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'Results/published_baselines'
VAL = ROOT / 'Validation/baselines'
MODELS = ['Ding2018', 'Hassanein2023', 'Tao2007']
DOI = {'Ding2018': '10.1016/j.tws.2018.01.015', 'Hassanein2023': '10.1016/j.tws.2023.111207', 'Tao2007': '10.1260/136943307780150814'}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    return o

def write(o, p):
    p.write_text(json.dumps(clean(o), indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def native(a, model):
    cube = float(a.ReportedCube_MPa)
    cyl = float(a.ReportedCylinder_MPa)
    if model == 'Ding2018':
        return (0.4 * cube ** (7 / 6), 'measured cube: fc=0.4*fcu^(7/6)') if np.isfinite(cube) else (np.nan, 'measured cube unavailable; no back-conversion')
    if model == 'Tao2007':
        return (cyl, 'direct measured cylinder fc_prime') if np.isfinite(cyl) else (np.nan, 'measured cylinder unavailable; no universal conversion')
    if np.isfinite(cyl):
        return (cyl, 'direct measured cylinder')
    if np.isfinite(cube):
        return ((0.76 + 0.2 * math.log10(cube / 19.6)) * cube, 'measured cube: fc=(0.76+0.2*log10(fcu/19.6))*fcu')
    return (np.nan, 'no original concrete measurement available')

def original(a, model, fc):
    D, t, T, fy, ff = map(float, [a.D, a.ts, a.Tf, a.fy, a.NativeF])
    di = D - 2 * t
    Ac = math.pi * (di / 2) ** 2
    As = math.pi * t * (D - t)
    Af = math.pi * T * (D + T)
    if model == 'Ding2018':
        phi_s = As * fy / (Ac * fc)
        phi_f = Af * ff / (Ac * fc)
        return Ac * fc * (1 + 1.7 * phi_s + 1.7 * phi_f) / 1000
    if model == 'Tao2007':
        xi_s = As * fy / (Ac * fc)
        xi_f = Af * ff / (Ac * fc)
        return ((1 + 1.02 * xi_s) * fc * (Ac + As) + 1.15 * xi_f * fc * Ac) / 1000
    C, p = (2.1253, 0.929) if a.FRPType == 'CFRP' else (1.2022, 0.85)
    gamma = max(0.85, min(1, 1.85 * di ** (-0.135)))
    fl = C * math.sqrt(fy * ff) * (t * T / D ** 2) ** (p / 2)
    return (As * fy + Ac * (gamma * fc + 2.86 * fl)) / 1000

def metrics(g):
    e = (g.Predicted_kN / g.Observed_kN - 1) * 100
    src = g.assign(APE=e.abs()).groupby('SourceGroup').APE.mean()
    return {'N': len(g), 'SourceCount': g.SourceGroup.nunique(), 'MAPE_pct': e.abs().mean(), 'SourceEqualMAPE_pct': src.mean(), 'Bias_pct': e.mean(), 'RMSE_kN': np.sqrt(((g.Predicted_kN - g.Observed_kN) ** 2).mean()), 'MaximumOverprediction_pct': max(0, e.max()), 'OverpredictionFraction': (e > 0).mean()}

def main():
    OUT.mkdir(exist_ok=True, parents=True)
    VAL.mkdir(exist_ok=True, parents=True)
    input_path = ROOT / 'Data/all_eligible_raw.csv'
    A = pd.read_csv(input_path)
    before = sha(input_path)
    registry = pd.read_csv(ROOT / 'Data/baseline_native_applicability.csv')
    rows = []
    for a in A.itertuples(index=False):
        for model in MODELS:
            fc, basis = native(a, model)
            family_ok = a.FRPType in (['CFRP', 'GFRP'] if model == 'Hassanein2023' else ['CFRP'])
            geometry_ok = a.D > 2 * a.ts > 0 and a.Tf > 0 and (a.L / a.D <= 5)
            material_ok = all((np.isfinite(x) and x > 0 for x in [a.NativeF, a.fy, fc]))
            eligible = family_ok and geometry_ok and material_ok
            why = []
            if not family_ok:
                why.append('FRP family outside original equation scope')
            if not geometry_ok:
                why.append('Geometry outside admitted short-column scope')
            if not material_ok:
                why.append('Native concrete/material input unavailable')
            pred = original(a, model, fc) if eligible else np.nan
            reg = registry[(registry.UniqueID == a.UniqueID) & (registry.Model == model)].iloc[0]
            assert bool(reg.native_input_available) == eligible
            if eligible:
                assert abs(float(reg.native_fc_MPa) - fc) < 1e-10 and np.isfinite(pred) and (pred > 0)
            rows.append({'UniqueID': a.UniqueID, 'SourceGroup': a.SourceGroup, 'SpecimenID': a.SpecimenID, 'Model': model, 'Eligible': eligible, 'EligibilityReason': '; '.join(why) if why else 'Within declared loading/material and native concrete-input contract', 'Observed_kN': a.NuTest, 'Predicted_kN': pred, 'RelativeError_pct': 100 * (pred / a.NuTest - 1) if eligible else np.nan, 'D_mm': a.D, 'ts_mm': a.ts, 'TotalFRPThickness_mm': a.Tf, 'FRPType': a.FRPType, 'SteelYield_MPa': a.fy, 'CouponFRPStrength_MPa': a.NativeF, 'NativeConcrete_MPa': fc, 'InputBasis': basis, 'FRPInputBasis': a.FRPStrengthContract, 'EquationDOI': DOI[model], 'OriginalDataLocator': a.SourceLocator, 'SourceQualityFlag': a.SourceQualityFlags, 'Quality52Member': a.SourceGroup != 'Mohammed2025', 'PreviouslyExposed': True, 'FitToCurrentData': False})
    P = pd.DataFrame(rows)
    P.to_csv(OUT / 'predictions_long.csv', index=False)
    assert len(P) == 237 and P.Eligible.sum() == 143
    coverage = P.groupby('Model').agg(TotalRows=('UniqueID', 'size'), EligibleRows=('Eligible', 'sum')).reset_index()
    coverage.to_csv(OUT / 'coverage.csv', index=False)
    cohorts = {'Main79': set(A.UniqueID), 'CFRP68': set(A[A.FRPType == 'CFRP'].UniqueID), 'NoMohammed52': set(A[A.SourceGroup != 'Mohammed2025'].UniqueID)}
    elig = {m: set(P[(P.Model == m) & P.Eligible].UniqueID) for m in MODELS}
    subsets = {'NativeSupport': None, 'AllThreeCommon': set.intersection(*elig.values())}
    for j, m in enumerate(MODELS):
        for n in MODELS[j + 1:]:
            subsets[m + '__' + n + '__Common'] = elig[m] & elig[n]
    summary = []
    member = []
    for cohort, IDs in cohorts.items():
        for sub, common in subsets.items():
            ms = MODELS if sub in ['NativeSupport', 'AllThreeCommon'] else sub.split('__')[:2]
            for model in ms:
                selected = IDs & elig[model] if common is None else IDs & common
                g = P[(P.Model == model) & P.UniqueID.isin(selected)]
                if not len(g):
                    continue
                for source, sg in [('ALL', g), *list(g.groupby('SourceGroup'))]:
                    summary.append({'Cohort': cohort, 'Subset': sub, 'Model': model, 'SourceGroup': source, **metrics(sg)})
                for uid in sorted(selected):
                    member.append({'Cohort': cohort, 'Subset': sub, 'Model': model, 'UniqueID': uid})
    pd.DataFrame(summary).to_csv(OUT / 'metrics.csv', index=False)
    pd.DataFrame(member).to_csv(OUT / 'metric_membership.csv', index=False)
    assert len(subsets['AllThreeCommon']) == 4
    assert sha(input_path) == before
    print(coverage.to_string(index=False))
    print('All-three common physical specimens:', sorted(subsets['AllThreeCommon']))
if __name__ == '__main__':
    main()
