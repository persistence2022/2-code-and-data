from pathlib import Path
import numpy as np, pandas as pd, json
R = Path(__file__).resolve().parents[2] / 'Expanded_database/Results/analysis'

def read_csv(*args, **kwargs):
    kwargs.setdefault('float_precision', 'round_trip')
    return pd.read_csv(*args, **kwargs)
inc = read_csv(R / 'matched_increment_predictions.csv')
cap = read_csv(R / 'capacity_by_source.csv')
rows = []
draws = 50000
for fi, fam in enumerate(['GPR', 'KRR']):
    raw = inc[inc.model == fam + '_Raw_N'].set_index(['source', 'group', 'Tf_low', 'Tf_high'])
    mem = inc[inc.model == fam + '_Membrane6_N'].set_index(['source', 'group', 'Tf_low', 'Tf_high'])
    assert raw.index.equals(mem.index)
    effects = pd.DataFrame({'raw': raw.absolute_gain_error_kN, 'membrane': mem.absolute_gain_error_kN}).reset_index()
    sources = sorted(effects.source.unique())
    blocks = []
    for src in sources:
        g = effects[effects.source == src]
        blocks.append([a[['raw', 'membrane']].to_numpy(float) for _, a in g.groupby('group')])
    rng = np.random.default_rng(2026110791 + fi)
    vals = []
    for d in range(draws):
        sr = []
        sm = []
        allr = []
        allm = []
        for sid in rng.integers(0, len(blocks), len(blocks)):
            gs = blocks[sid]
            b = np.concatenate([gs[j] for j in rng.integers(0, len(gs), len(gs))])
            sr.append(b[:, 0].mean())
            sm.append(b[:, 1].mean())
            allr.extend(b[:, 0])
            allm.extend(b[:, 1])
        vals.append([np.mean(sr) - np.mean(sm), 100 * (1 - np.mean(sm) / np.mean(sr)), np.mean(allr) - np.mean(allm), 100 * (1 - np.mean(allm) / np.mean(allr))])
    a = np.asarray(vals)
    np.save(R / (fam + '_paired_resampling.npy'), a)
    for i, name in enumerate(['source_equal_gain_MAE_difference_kN', 'source_equal_gain_relative_reduction_percent', 'difference_equal_gain_MAE_difference_kN', 'difference_equal_gain_relative_reduction_percent']):
        lo, hi = np.quantile(a[:, i], [0.025, 0.975])
        rows.append(dict(family=fam, metric=name, draws=draws, q025=lo, q975=hi, positive_fraction=float((a[:, i] > 0).mean())))
    c = cap.pivot(index='source', columns='model', values='MAPE_percent')
    delta = (c[fam + '_Raw_N'] - c[fam + '_Membrane6_N']).to_numpy()
    b = delta[rng.integers(0, len(delta), (draws, len(delta)))].mean(1)
    lo, hi = np.quantile(b, [0.025, 0.975])
    rows.append(dict(family=fam, metric='source_equal_capacity_MAPE_difference_pp', draws=draws, q025=lo, q975=hi, positive_fraction=float((b > 0).mean())))
pd.DataFrame(rows).to_csv(R / 'fixed_prediction_uncertainty.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))

def read_csv(*args, **kwargs):
    kwargs.setdefault('float_precision', 'round_trip')
    return pd.read_csv(*args, **kwargs)
