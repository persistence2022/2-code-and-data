from pathlib import Path
import json
import numpy as np, pandas as pd, joblib
from route_learning import predict, dump
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'Results/analysis'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    u = pd.read_csv(ROOT / 'Results/uq/intervals.csv')
    rows = []
    sources = []
    for (c, s, m, a), g in u.groupby(['cohort', 'scheme', 'model', 'alpha']):
        by = g.groupby('UniqueID').agg(coverage=('covered', 'mean'), below=('below_lower', 'mean'), width=('relative_width', 'mean'), unbounded=('unbounded', 'mean'))
        rows.append(dict(cohort=c, scheme=s, model=m, alpha=a, records=len(by), appearances=len(g), coverage=by.coverage.mean(), below_lower=by.below.mean(), mean_relative_width=by.width.mean(), unbounded_fraction=by.unbounded.mean(), calibration_min=g.calibration_n.min(), calibration_max=g.calibration_n.max()))
    for (s, m, a), g in u[u.scheme == 'source'].groupby(['SourceGroup', 'model', 'alpha']):
        sources.append(dict(SourceGroup=s, model=m, alpha=a, coverage=g.covered.mean(), below_lower=g.below_lower.mean(), relative_width=g.relative_width.mean(), unbounded_fraction=g.unbounded.mean(), calibration_n=g.calibration_n.iloc[0], rank=g['rank'].iloc[0]))
    pd.DataFrame(rows).to_csv(OUT / 'uncertainty_summary.csv', index=False)
    pd.DataFrame(sources).to_csv(OUT / 'uncertainty_by_source.csv', index=False)
    p = pd.read_csv(ROOT / 'Results/sourceaware/predictions.csv')
    p.groupby('model').apply(lambda g: pd.Series(dict(MAPE=g.APE_percent.mean(), source_equal_MAPE=g.groupby('SourceGroup').APE_percent.mean().mean(), N_records=len(g))), include_groups=False).reset_index().to_csv(OUT / 'sourceaware_summary.csv', index=False)
    inv = []
    t = pd.read_csv(ROOT / 'Data/all_eligible_raw.csv').set_index('UniqueID')
    for path in (ROOT / 'Results/sourceaware').glob('*/*/model.joblib'):
        meta = json.loads((path.parent / 'selection.json').read_text())
        f = joblib.load(path)
        q = t.loc[meta['test_ids']].reset_index()
        base = predict(f, q)
        for typ, cols, ratio in [('geometry', ['D', 'ts', 'L', 'Tf'], 4), ('stress', ['fy', 'NativeFC', 'NativeF', 'Ef', 'Es'], 2)]:
            z = q.copy()
            z[cols] *= 2
            v = predict(f, z)
            inv.append(dict(model='GPR_Pi7_N', transformation=typ, max_abs_identity_error=float(np.max(abs(v / base / ratio - 1)))))
    pd.DataFrame(inv).groupby(['model', 'transformation']).max().reset_index().to_csv(OUT / 'invariance_summary.csv', index=False)
if __name__ == '__main__':
    main()
