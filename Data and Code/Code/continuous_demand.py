from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INFO = ROOT / 'Information_Assessment'
OUT = ROOT / 'Continuous_demand' / 'Results'
MEM = 'GPR_Membrane6_N'
A = MEM + '_additive'
B = 'GPR_Raw_N_additive'
FIT = 'Mechanical_calibrated'
MAX = 'Always_largest'
METRICS = ['sufficient', 'insufficient', 'rejected', 'minimum', 'excess']
PAIRS = [(A, MEM), (A, FIT), (A, MAX), (B, FIT), (A, B), (B, 'GPR_Raw_N')]
DRAWS, SEED = 50000, 2026110715


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def fractions(y, q, low, high):
    if not (len(y) == len(q) > 0 and low < high <= max(y)
            and np.all(np.isfinite(np.r_[y, q, low, high]))):
        raise ValueError('Check loads and bounds')
    boundary = first_possible = low
    sufficient = insufficient = minimum = 0.
    for observed, estimate in zip(y, q):
        upper = min(high, estimate)
        accepted = max(0., upper - boundary)
        met = max(0., min(upper, observed) - boundary)
        minimum += max(0., min(upper, observed) - max(boundary, first_possible))
        insufficient += accepted - met
        sufficient += met
        boundary = max(boundary, estimate)
        first_possible = max(first_possible, observed)
    rejected = max(0., high - boundary)
    rates = np.array([sufficient, insufficient, rejected, minimum,
                      sufficient - minimum]) / (high - low)
    assert np.min(rates) >= -1e-12 and abs(rates[:3].sum() - 1.) < 1e-12
    return rates


def classify(y, q, d):
    oracle = next(i for i, obs in enumerate(y) if obs >= d)
    j = next((i for i, val in enumerate(q) if val >= d), -1)
    met = j >= 0 and y[j] >= d
    return j, oracle, np.array([met, j >= 0 and not met, j < 0,
                                met and j == oracle, met and j > oracle], int)


def independent(y, q, low, high):
    knots = sorted({low, high} | {x for x in [*q, *y] if low < x < high})
    total = np.zeros(5)
    for lft, rgt in zip(knots, knots[1:]):
        total += (rgt - lft) * classify(y, q, (lft + rgt) / 2.)[2]
    return total / (high - low)


def fixtures():
    for y, q, low, high, expected in [
        ([2., 3., 6.], [2., 4., 5.], 2., 6., [.5, .25, .25, .5, 0.]),
        ([1., 4., 3.], [1., 2., 5.], 1., 4., [2/3, 1/3, 0., 1/3, 1/3]),
        ([1., 5., 6.], [1., 3., 2.], 1., 6., [.4, 0., .6, .4, 0.]),
        ([1., 2., 2.], [1., 2., 2.], 1., 2., [1., 0., 0., 1., 0.]),
        ([1., 2., 3.], [0., 0., 0.], 1.5, 2.5, [0., 0., 1., 0., 0.]),
    ]:
        for fn in (fractions, independent):
            np.testing.assert_allclose(fn(y, q, low, high), expected, rtol=0., atol=1e-13)
    assert classify([1., 2., 2.], [1., 2., 2.], 2.)[:2] == (1, 1)


def grid_input():
    base = read(ROOT / 'Engineering_Assessment/Results/Primary/all_decisions.csv')
    common = read(INFO / 'Results/policy_decisions.csv')
    x = pd.concat([common[(common.scope == 'all') & (common.policy != 'Always_lowest')],
                   base[(base.scenario == 'descriptor_only') &
                        ~base.policy.isin([MAX, 'Always_lowest'])]], ignore_index=True)
    data = x[x.truth_domain == 'nontrivial_feasible']
    assert len(data) == 15 * 215 and not data.duplicated(['group', 'policy', 'demand_ratio']).any()
    return {(g, p): v for (g, p), v in data.groupby(['group', 'policy'])}


def cases():
    same = read(INFO / 'Results/policy_levels.csv')
    same = same[same.scope == 'all']
    raw = read(INFO / 'Data/candidate_level_predictions.csv')
    assert same.group.nunique() == 32 and same.source.nunique() == 9
    for gid, group in same.groupby('group'):
        base = group[group.policy == A].sort_values('Tf_mm')
        y = base.observed_mean_kN.to_numpy()
        nom = base.nominal_capacity_kN.iloc[0]
        assert base.Tf_mm.is_unique and (base.Tf_mm > 0).all()
        assert len(y) in (2, 3) and y.max() > y[0] and nom > 0
        check = ['group', 'source', 'Tf_mm', 'n', 'ids', 'observed_mean_kN', 'nominal_capacity_kN']
        modes = {}
        for policy, frame in group.groupby('policy'):
            frame = frame.sort_values('Tf_mm')
            assert frame[check].reset_index(drop=True).equals(base[check].reset_index(drop=True))
            q = frame.prediction_at_zero_kN.to_numpy()
            assert abs(q[0] - y[0]) < 1e-9
            modes[policy] = q, frame.anchor_sensitivity.to_numpy()
        for model, frame in raw[raw.group == gid].groupby('model'):
            frame = frame.sort_values('Tf_mm')
            assert frame[check].reset_index(drop=True).equals(base[check].reset_index(drop=True))
            q = frame.predicted_mean_kN.to_numpy()
            modes[model] = q, np.zeros(len(q))
            np.testing.assert_allclose(modes[model + '_additive'][0], y[0] + (q - q[0]))
            np.testing.assert_allclose(modes[model + '_proportional'][0], y[0] * q / q[0])
            np.testing.assert_allclose(modes[model + '_proportional'][1], q / q[0])
        modes[MAX] = np.r_[np.zeros(len(y) - 1), y.max()], np.zeros(len(y))
        assert len(modes) == 15
        yield gid, base.source.iloc[0], y, nom, modes


def integrate():
    finite = grid_input()
    results, maxdiff, calls = [], 0., 0
    convergence = {n: 0. for n in (64, 1024, 16384)}
    for gid, source, y, nom, modes in cases():
        low, high = y[0], max(y)
        bounded = max(low, .5*nom), min(high, 3.*nom)
        for policy, (q, slope) in modes.items():
            requests = finite[gid, policy]
            totals = np.zeros(5)
            for r in requests.itertuples():
                decision, oracle, values = classify(y, q, r.demand_kN)
                assert (decision, oracle) == (r.selected_level_index, r.oracle_level_index)
                assert list(values) == [r.adequate_selection, r.insufficient_selection, r.rejected,
                                        r.exact_adequate_selection, r.excess_adequate_selection]
                totals += values
            meta = dict(source=source, group=gid, policy=policy, levels=len(y),
                        grid_requests=len(requests))
            results.append(dict(**meta, domain='grid', relative_error=0.,
                                **dict(zip(METRICS, totals / len(requests)))))
            for domain, lo, hi in [('full', low, high), ('bounded', *bounded)]:
                for r in [0., -.02, .02]:
                    u = q + r * low * slope
                    value = fractions(y, u, lo, hi)
                    other = independent(y, u, lo, hi)
                    maxdiff = max(maxdiff, float(max(abs(value - other))))
                    assert maxdiff < 1e-11
                    calls += 1
                    results.append(dict(**meta, domain=domain, relative_error=r,
                                        **dict(zip(METRICS, value))))
                    if r == 0 and domain == 'full':
                        for n in convergence:
                            demands = lo + (hi - lo) * ((np.arange(n) + .5) / n)
                            choice = np.where(u[:, None] >= demands[None, :],
                                              np.arange(len(y))[:, None], len(y)).min(0)
                            oracle = (y[:, None] >= demands[None, :]).argmax(0)
                            rejected = choice == len(y)
                            met = np.r_[y, -np.inf][choice] >= demands
                            numeric = np.array([x.mean() for x in
                                [met, ~(rejected | met), rejected, met & (choice == oracle),
                                 met & (choice > oracle)]])
                            convergence[n] = max(convergence[n], float(max(abs(numeric - value))))
                            assert max(abs(numeric - value)) <= 2*len(y)/n
    print('Grid decisions:', sum(map(len, finite.values())), 'continuous intervals:', calls,
          'breakpoint maximum absolute difference:', maxdiff, 'midpoint errors:', convergence)
    return pd.DataFrame(results)


def intermediate(groups):
    data = groups[(groups.domain == 'full') & (groups.relative_error == 0.)]
    rows = []
    for gid, source, y, nom, modes in cases():
        assert np.all(np.diff(y) > 0)
        if len(y) == 2:
            continue
        width = y[2] - y[0]
        z = (y[1] - y[0]) / width
        for policy, (q, slope) in modes.items():
            if not slope[0]:
                continue
            assert abs(q[0] - y[0]) < 1e-9
            u, v = np.clip((q[1:] - y[0]) / width, 0., 1.)
            covered = max(u, v)
            wrong = max(0., u - z)
            extra = max(0., min(covered, z) - u)
            rejected = 1. - covered
            sufficient = covered - wrong
            check = data[(data.group == gid) & (data.policy == policy)]
            assert len(check) == 1
            np.testing.assert_allclose([sufficient, wrong, rejected, sufficient - extra, extra],
                                       check[METRICS].to_numpy()[0], rtol=0., atol=2e-12)
            rows.append(dict(group=gid, source=source, policy=policy, width_kN=width,
                             intermediate_error_kN=q[1] - y[1], upper_error_kN=q[2] - y[2],
                             true_fraction=z, intermediate_fraction=u, covered=covered,
                             sufficient_intermediate=min(z, u), sufficient_largest=max(0., covered-u),
                             insufficient=wrong, excess=extra, rejected=rejected))
    table = pd.DataFrame(rows)
    assert len(table) == 16*10 and table.source.nunique() == 5
    return table


def summarize(groups):
    rows, details = [], []
    for (domain, err), frame in groups.groupby(['domain', 'relative_error']):
        for n, sub in [(0, frame), (2, frame[frame.levels == 2]), (3, frame[frame.levels == 3])]:
            units = sub.groupby(['source', 'policy'])[METRICS].mean()
            for (s, p), tab in units.iterrows():
                details.append(dict(domain=domain, relative_error=err, levels=n, source=s,
                                    policy=p, **tab.to_dict()))
            for policy, tab in units.groupby('policy').mean().iterrows():
                x = sub[sub.policy == policy]
                rows.append(dict(domain=domain, relative_error=err, levels=n, policy=policy,
                                 sources=x.source.nunique(), groups=len(x),
                                 grid_requests=x.grid_requests.sum(), **tab.to_dict()))
    return pd.DataFrame(rows), pd.DataFrame(details)


def paired(groups):
    rows, deleted = [], []
    for domain in ['grid', 'bounded', 'full']:
        sub = groups[(groups.domain == domain) & (groups.relative_error == 0.)]
        sources = sorted(sub.source.unique())
        n = len(sources)
        values = []
        for s in sources:
            f = sub[sub.source == s].set_index(['group', 'policy']).sort_index()
            values.append(np.stack([(f.xs(left, level='policy')[METRICS] -
                                     f.xs(right, level='policy')[METRICS]).to_numpy()
                                    for left, right in PAIRS], axis=1))
        means = np.array([v.mean(0) for v in values])
        delta = means.mean(0)
        rng = np.random.default_rng(SEED)
        idx = rng.integers(n, size=(DRAWS, n))
        boot = np.zeros((DRAWS, len(PAIRS), len(METRICS)))
        for k in range(n):
            for j, v in enumerate(values):
                sel = np.flatnonzero(idx[:, k] == j)
                draws = rng.integers(len(v), size=(len(sel), len(v)))
                boot[sel] += v[draws].mean(axis=1) / n
        lower, upper = np.quantile(boot, [.025, .975], axis=0)
        leave = (means.sum(0)[None, :, :] - means) / (n - 1)
        for i, (left, right) in enumerate(PAIRS):
            joint = bool(lower[i, 0] > 0 and upper[i, 1] <= 0)
            for j, label in enumerate(METRICS):
                rows.append(dict(domain=domain, left=left, right=right, metric=label,
                                 difference=delta[i, j], lower=lower[i, j], upper=upper[i, j],
                                 deletion_min=leave[:, i, j].min(), deletion_max=leave[:, i, j].max(),
                                 joint=joint))
                for k, s in enumerate(sources):
                    deleted.append(dict(domain=domain, left=left, right=right, metric=label,
                                        omitted=s, difference=leave[k, i, j]))
    return pd.DataFrame(rows), pd.DataFrame(deleted)


def main(action):
    fixtures()
    if action == 'smoke':
        gid, source, y, nom, modes = next(cases())
        for q, _ in modes.values():
            np.testing.assert_allclose(fractions(y, q, y[0], max(y)),
                                       independent(y, q, y[0], max(y)), atol=1e-12)
        print('Five analytical cases and all policies for', gid, source)
        return
    groups = integrate()
    summary, detail = summarize(groups)
    contrasts, deletion = paired(groups)
    tables = dict(group_fractions=groups, source_weighted=summary, source_fractions=detail,
                  paired_comparisons=contrasts, source_deletion=deletion,
                  intermediate_levels=intermediate(groups))
    for name, frame in tables.items():
        file = OUT / (name + '.csv')
        if action == 'analyze':
            OUT.mkdir(exist_ok=True, parents=True)
            frame.to_csv(file, index=False)
        else:
            pd.testing.assert_frame_equal(read(file), frame, check_dtype=False,
                                          check_exact=False, rtol=1e-12, atol=1e-12)
        print(name, len(frame))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['smoke', 'analyze', 'verify'])
    main(parser.parse_args().action)
