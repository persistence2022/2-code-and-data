from __future__ import annotations
import csv
import hashlib
import itertools
import json
import math
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys
import numpy as np
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT, VAL = (ROOT / 'Results', ROOT / 'Resampling')
checks = []

def check(name, actual, expected, atol=2e-09):
    a, b = (np.asarray(actual), np.asarray(expected))
    assert a.shape == b.shape, (name, a.shape, b.shape)
    delta = float(np.max(np.abs(a - b))) if a.size else 0.0
    assert np.allclose(a, b, rtol=0, atol=atol), (name, delta)
    checks.append({'check': name, 'n_values': int(a.size), 'max_absolute_difference': delta, 'status': 'PASS'})

def readcsv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def numeric_csv(path):
    return np.loadtxt(path, delimiter=',', skiprows=1)

def metrics(r, m):
    return np.column_stack([r, m, m - r, 100 * (r - m) / r])

def scores(C, gn, gr, gm, gs, ns):
    ans = np.empty((len(C), 12))
    ans[:, :4] = metrics(C @ gr / (C @ gn), C @ gm / (C @ gn))
    ans[:, 4:8] = metrics(C @ (gr / gn) / C.sum(1), C @ (gm / gn) / C.sum(1))
    ra, ma, active = (np.zeros((len(C), ns)), np.zeros((len(C), ns)), np.zeros((len(C), ns)))
    for s in range(ns):
        ix = gs == s
        den = C[:, ix] @ gn[ix]
        active[:, s] = den > 0
        ra[:, s] = C[:, ix] @ gr[ix] / np.maximum(den, np.finfo(float).eps)
        ma[:, s] = C[:, ix] @ gm[ix] / np.maximum(den, np.finfo(float).eps)
    ans[:, 8:] = metrics(ra.sum(1) / active.sum(1), ma.sum(1) / active.sum(1))
    return ans
protocol = json.loads((ROOT / 'Config/analysis_protocol.json').read_text(encoding='utf-8'))
source = ROOT / protocol['input_relative_path']
assert hashlib.sha256(source.read_bytes()).hexdigest() == protocol['input_sha256']
rows = readcsv(source)
selected = {}
for model in [protocol['comparison']['reference'], protocol['comparison']['candidate']]:
    x = [r for r in rows if r['model'] == model]
    selected[model] = {tuple((r[k] for k in ['SourceGroup', 'strict_group', 'from_id', 'to_id'])): r for r in x}
    assert len(x) == len(selected[model]) == 37
raw = selected[protocol['comparison']['reference']]
mem = selected[protocol['comparison']['candidate']]
assert raw.keys() == mem.keys()
keys = sorted(raw)
sources = sorted({k[0] for k in keys})
groups = sorted({k[0] + '|' + k[1] for k in keys})
ei = np.array([groups.index(k[0] + '|' + k[1]) for k in keys])
ns, ng = (len(sources), len(groups))
gs = np.array([sources.index(g.split('|')[0]) for g in groups])
rerr = np.array([abs(float(raw[k]['predicted_gain_kN']) - float(raw[k]['observed_gain_kN'])) for k in keys])
merr = np.array([abs(float(mem[k]['predicted_gain_kN']) - float(mem[k]['observed_gain_kN'])) for k in keys])
gn = np.bincount(ei, minlength=ng).astype(float)
gr = np.bincount(ei, weights=rerr, minlength=ng)
gm = np.bincount(ei, weights=merr, minlength=ng)
endpoint_groups = {}
for k in keys:
    for endpoint in k[2:]:
        endpoint_groups.setdefault(endpoint, set()).add(k[:2])
assert all((len(v) == 1 for v in endpoint_groups.values()))
endpoint_degrees = Counter((v for k in keys for v in k[2:]))
assert (len(keys), ng, ns, len(endpoint_degrees), sum((n > 1 for n in endpoint_degrees.values()))) == (37, 26, 5, 63, 11)
for k in keys:
    for f in ['observed_gain_kN', 'from_Tf_mm', 'to_Tf_mm']:
        assert float(raw[k][f]) == float(mem[k][f])
check('point_estimates', scores(np.ones((1, ng)), gn, gr, gm, gs, ns).reshape(3, 4), np.array([[float(v) for k, v in r.items() if k != 'estimand'] for r in readcsv(OUT / 'point_estimates.csv')]))
estimands = protocol['estimands']
suffixes = ['raw_MAE_kN', 'membrane_MAE_kN', 'delta_mem_minus_raw_kN', 'relative_MAE_reduction_pct']
for filename, category in [('leave_one_source_out_fixed_predictions.csv', 'source'), ('leave_one_group_out_fixed_predictions.csv', 'group')]:
    expected = []
    for i in range(ns if category == 'source' else ng):
        C = np.ones((1, ng))
        C[0, gs == i if category == 'source' else np.arange(ng) == i] = 0
        expected.extend(scores(C, gn, gr, gm, gs, ns).reshape(3, 4))
    got = np.array([[float(r[k]) for k in suffixes] for r in readcsv(OUT / filename)])
    check(filename, expected, got)
sn = np.bincount(gs, weights=gn, minlength=ns)
sr = np.bincount(gs, weights=gr, minlength=ns)
sm = np.bincount(gs, weights=gm, minlength=ns)

def exact_from_counts(sc):
    C = sc[:, gs]
    return np.column_stack([metrics(C @ gr / (C @ gn), C @ gm / (C @ gn)), metrics(C @ (gr / gn) / C.sum(1), C @ (gm / gn) / C.sum(1)), metrics(sc @ (sr / sn) / ns, sc @ (sm / sn) / ns)])
sc = np.array([np.bincount(seq, minlength=ns) for seq in itertools.product(range(ns), repeat=ns)])
exact = exact_from_counts(sc)
mat_exact = numeric_csv(OUT / 'source_block_exact_replicates.csv')
check('all_3125_ordered_distributions', np.sort(exact, axis=0), np.sort(mat_exact, axis=0))
multisets = np.array([c for c in itertools.product(range(ns + 1), repeat=ns) if sum(c) == ns])
assert len(multisets) == 126
weights = np.array([math.factorial(ns) // math.prod((math.factorial(int(v)) for v in row)) for row in multisets])
assert weights.sum() == ns ** ns
expanded = np.repeat(exact_from_counts(multisets), weights, axis=0)
check('126_multiset_weighted_distributions', np.sort(exact, axis=0), np.sort(expanded, axis=0))
with (VAL / 'source_multiset_weights.csv').open('w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow([f'count_{s}' for s in sources] + ['ordered_multiplicity', 'probability'])
    for row, weight in zip(multisets, weights):
        w.writerow(row.tolist() + [int(weight), float(weight) / 3125])
C = np.loadtxt(VAL / 'conditional_group_counts.csv', delimiter=',', dtype=int)
assert C.shape == (50000, 26) and (C >= 0).all()
for s in range(ns):
    assert (C[:, gs == s].sum(1) == sum(gs == s)).all()
conditional = scores(C, gn, gr, gm, gs, ns)
check('all_conditional_replicates', conditional, numeric_csv(OUT / 'conditional_group_replicates.csv'))
HS = np.loadtxt(VAL / 'hierarchical_source_slots.csv', delimiter=',', dtype=int) - 1
HC = np.loadtxt(VAL / 'hierarchical_group_slot_counts.csv', delimiter=',', dtype=int)
assert HS.shape == (50000, 5) and HC.shape == (50000, 130) and (HC >= 0).all()
total = np.zeros((len(HS), ng))
slot_r = []
slot_m = []
for j in range(ns):
    cc = HC[:, j * ng:(j + 1) * ng]
    total += cc
    for s in range(ns):
        r = HS[:, j] == s
        assert (cc[r][:, gs != s] == 0).all()
        assert (cc[r].sum(1) == sum(gs == s)).all()
    slot_r.append(cc @ gr / (cc @ gn))
    slot_m.append(cc @ gm / (cc @ gn))
hier = np.column_stack([metrics(total @ gr / (total @ gn), total @ gm / (total @ gn)), metrics(total @ (gr / gn) / total.sum(1), total @ (gm / gn) / total.sum(1)), metrics(np.mean(slot_r, axis=0), np.mean(slot_m, axis=0))])
check('all_hierarchical_replicates', hier, numeric_csv(OUT / 'hierarchical_replicates.csv'))
ensembles = {'source_block_exact': exact, 'conditional_group': conditional, 'source_group_hierarchical': hier}
ranges = readcsv(OUT / 'resampling_sensitivity_ranges.csv')
for r in ranges:
    x = ensembles[r['method']][:, estimands.index(r['estimand']) * 4 + suffixes.index(r['metric'])]
    check('percentiles_' + r['method'] + '_' + r['estimand'] + '_' + r['metric'], np.quantile(x, [0.025, 0.5, 0.975], method='linear'), [float(r[k]) for k in ['q025', 'median', 'q975']])
mc = []
for method in ['conditional_group', 'source_group_hierarchical']:
    z = ensembles[method]
    for e, est in enumerate(estimands):
        for k in [2, 3]:
            x = z[:, 4 * e + k]
            full = np.quantile(x, [0.025, 0.975], method='linear')
            for block in range(5):
                q = np.quantile(x[block * 10000:(block + 1) * 10000], [0.025, 0.975], method='linear')
                mc.append({'method': method, 'estimand': est, 'metric': suffixes[k], 'block': block + 1, 'n': 10000, 'q025': q[0], 'q975': q[1], 'full_q025': full[0], 'full_q975': full[1], 'max_abs_endpoint_deviation': float(np.max(np.abs(q - full)))})
with (VAL / 'monte_carlo_block_diagnostic.csv').open('w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(mc[0]))
    w.writeheader()
    w.writerows(mc)
report = {'status': 'PASS', 'utc_completed': datetime.now(timezone.utc).isoformat(), 'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(), 'interpretation': protocol['interpretation'], 'independently_recomputed_from': 'raw predicted gains and observed gains; not MATLAB aggregated effects', 'n_checks': len(checks), 'n_numeric_comparisons': sum((c['n_values'] for c in checks)), 'max_absolute_difference': max((c['max_absolute_difference'] for c in checks)), 'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'validator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'checks': checks, 'monte_carlo_diagnostic': 'Five disjoint blocks of 10000 draws; endpoint differences quantify simulation precision, not scientific uncertainty.'}
text = f"PASS: {len(checks)} independent checks, {report['n_numeric_comparisons']} numeric comparisons; max absolute difference {report['max_absolute_difference']:.3g}.\n"
print(text)
