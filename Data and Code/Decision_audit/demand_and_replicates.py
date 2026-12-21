"""Demand domains, penalty thresholds and repeated tests for Tables S77–S79."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import isclose, isfinite
from statistics import mean

from choice_tradeoffs import (
    MEMBRANE, OUTCOMES, RULES, average, classify, matched_groups,
    minimum_loss_intervals, read, write,
)


DOMAINS = ("original_51", "continuous_nominal", "midpoint_50", "attainable")
CANDIDATES = (*RULES, "unit_slope")


def inputs():
    rows = read("Expanded_database/Data/experimental_database.csv")
    db = {row["UniqueID"]: row for row in rows}
    assert len(db) == len(rows) == 115
    predictions = {}
    for row in read("Expanded_database/Results/formal/predictions.csv"):
        if row["model"] != MEMBRANE or row["scheme"] != "source":
            continue
        key = row["UniqueID"]
        assert key not in predictions
        assert db[key]["SourceGroup"] == row["SourceGroup"]
        assert row["task"] == "source_" + db[key]["SourceGroup"]
        assert isclose(float(db[key]["NuTest"]), float(row["NuTest"]))
        predictions[key] = float(row["predicted_kN"])
        assert isfinite(predictions[key]) and predictions[key] > 0
    assert set(predictions) == set(db)
    groups = matched_groups(db)
    assert sum(len(batch) for g in groups for batch in g.ids) == 92
    return db, groups, predictions


def rules(group, predictions, beta):
    b, j = group.measured[0], group.jacket
    p = group.estimate(predictions)
    levels = tuple(range(len(p)))
    # Each entry gives the decision thresholds and the permitted indices.
    return {
        "descriptors": (p, levels),
        "skip_first": (p, levels[1:]),
        "screen": ((b, *p[1:]), levels),
        "shift": ((b, *(b + z - p[0] for z in p[1:])), levels),
        "proportional": ((b, *(b * z / p[0] for z in p[1:])), levels),
        "ratio": (tuple(b + beta * (z - j[0]) for z in j), levels),
        "unit_slope": (tuple(b + (z - j[0]) for z in j), levels),
        "first_only": ((b,), (0,)),
        "always_thickest": ((float("inf"),) * len(p), (len(p) - 1,)),
    }


def score(y, q, indices, domain, nominal=None):
    """Use counts on grids and lengths between breakpoints on intervals."""
    totals = Counter()
    if domain in ("original_51", "midpoint_50"):
        factors = (range(10, 61) if domain == "original_51" else range(21, 120, 2))
        divisor = 20 if domain == "original_51" else 40
        for k in factors:
            totals[classify(nominal * k / divisor, y, q, indices)] += 1
        scale = len(factors)
    else:
        assert domain in ("continuous_nominal", "attainable")
        lo, hi = (y[0], y[-1]) if domain == "attainable" else (nominal / 2, 3 * nominal)
        cuts = sorted({lo, hi} | {z for z in y + q if lo < z < hi})
        # Each open segment has a constant choice and outcome. The upper
        # endpoint gives the same outcome because the rule accepts equality.
        for left, right in zip(cuts, cuts[1:]):
            totals[classify(right, y, q, indices)] += Fraction(right) - Fraction(left)
        scale = Fraction(hi) - Fraction(lo)
    assert sum(totals.values()) == scale and scale > 0
    return {k: Fraction(100 * totals[k], scale) for k in OUTCOMES}


def programme_means(groups, predictions):
    slopes = defaultdict(list)
    for group in groups:
        slopes[group.source].append(group.gain_ratio())
    assert len(slopes) == 9
    results = {}
    for domain in DOMAINS:
        by_rule = defaultdict(lambda: defaultdict(list))
        for group in groups:
            beta = mean(mean(v) for s, v in slopes.items() if s != group.source)
            for rule, (q, indices) in rules(group, predictions, beta).items():
                values = score(group.measured, q, indices, domain, group.nominal)
                by_rule[rule][group.source].append((len(group.ids), values))
        if domain == "attainable":
            assert by_rule["screen"] == by_rule["skip_first"]
        for rule, by_source in by_rule.items():
            for levels in (0, 2, 3):
                batches = [[row for n, row in items if not levels or n == levels]
                           for items in by_source.values()]
                means = [average(batch) for batch in batches if batch]
                assert len(means) == {0: 9, 2: 4, 3: 5}[levels]
                assert sum(map(len, batches)) == (16 if levels else 32)
                rates = average(means)
                rates["correct"] = rates["minimum"] + rates["correct_reject"]
                rates["met"] = rates["minimum"] + rates["excess"]
                results[domain, levels, rule] = rates
    return results


def export_rates(results):
    rows = []
    for (domain, levels, rule), rates in results.items():
        info = dict(domain=domain, levels=levels, rule=rule,
                    sources={0: 9, 2: 4, 3: 5}[levels], groups=16 if levels else 32)
        rows.append({**info, **{k + "_pct": float(v) for k, v in rates.items()}})
    write("demand_outcomes.csv", rows)


def export_penalties(results):
    rows = []
    for domain in DOMAINS:
        if domain == "attainable":
            continue
        for count in (4, 5, 6):
            lines = {}
            for rule in CANDIDATES[:count]:
                rates = results[domain, 0, rule]
                lines[rule] = rates["excess"] + rates["false_reject"], rates["insufficient"]
            segments = list(minimum_loss_intervals(lines))
            for i, (lo, winner) in enumerate(segments):
                hi = segments[i + 1][0] if i + 1 < len(segments) else None
                a, b = lines[winner]
                assert all(a + b * lo <= c + d * lo for c, d in lines.values())
                rows.append(dict(domain=domain, rules=count, minimum_loss_rule=winner,
                                 lower_penalty=float(lo), upper_penalty="" if hi is None else float(hi),
                                 intercept_per_100=float(a), slope_per_100=float(b)))
    write("penalty_intervals.csv", rows)


def performance(y, p):
    """Evaluate a revised set of thickness means with the original predictions."""
    ordered = all(a < b for a, b in zip(y, y[1:]))
    data = dict(first_kN=y[0], middle_kN=y[1] if len(y) == 3 else "", last_kN=y[-1],
                measured_final_gain_kN=y[-1] - y[-2], predicted_final_gain_kN=p[-1] - p[-2],
                increasing=int(ordered), bound_pct="", unmet_pct="", gap_pp="", at_bound="")
    if not ordered:
        return data
    indices = tuple(range(len(y)))
    q = (y[0], *(y[0] + z - p[0] for z in p[1:]))
    pct = score(y, q, indices, "attainable")
    actual = float(pct["insufficient"] + pct["false_reject"])
    data["unmet_pct"] = actual
    if len(y) == 3:
        deficit = max(0, y[2] - y[1] - max(0, p[2] - p[1]))
        bound = 100 * deficit / (y[2] - y[0])
        # Only the upper thresholds move. The covered length is piecewise
        # linear in the shift, with knots where a threshold meets a mean.
        errors = []
        for shift in {v - z for v in y for z in p[1:]}:
            thresholds = (y[0], p[1] + shift, p[2] + shift)
            rates = score(y, thresholds, indices, "attainable")
            errors.append(rates["insufficient"] + rates["false_reject"])
        assert isclose(float(min(errors)), bound, abs_tol=1e-8)
        assert actual >= bound - 1e-8
        data.update(bound_pct=bound, gap_pp=max(0, actual - bound),
                    at_bound=int(abs(actual - bound) < 1e-8))
    return data


def replicate_analysis(db, groups, predictions):
    bounds, omissions, sequences = [], [], []
    for g in groups:
        p, y = g.estimate(predictions), g.measured
        label = dict(source=g.source, levels=len(y), group_ids=" | ".join(
            ", ".join(batch) for batch in g.ids))
        if len(y) == 3:
            bounds.append({**label, **performance(y, p)})
        if not any(len(batch) > 1 for batch in g.ids):
            continue
        # All replicates within a level share their complete set of model inputs.
        for i, batch in enumerate(g.ids):
            assert all(isclose(predictions[k], p[i]) for k in batch)
        omissions.append(dict(**label, omitted_level="", omitted_id="", revised_mean_kN="",
                              **performance(y, p)))
        for i, batch in enumerate(g.ids):
            if len(batch) == 1:
                continue
            for omitted in batch:
                value = mean(float(db[k]["NuTest"]) for k in batch if k != omitted)
                changed = (*y[:i], value, *y[i + 1:])
                omissions.append(dict(**label, omitted_level=i + 1, omitted_id=omitted,
                                      revised_mean_kN=value, **performance(changed, p)))
        if len(y) == 3 and all(len(batch) > 1 for batch in g.ids):
            for keys in product(*g.ids):
                measured = tuple(float(db[k]["NuTest"]) for k in keys)
                sequences.append(dict(source=g.source, first_id=keys[0], middle_id=keys[1],
                                      last_id=keys[2], **performance(measured, p)))
    assert (len(bounds), len(omissions), len(sequences)) == (16, 19, 27)
    write("upper_gain_bounds.csv", bounds)
    write("replicate_omissions.csv", omissions)
    write("replicate_sequences.csv", sequences)


def main():
    db, groups, predictions = inputs()
    rates = programme_means(groups, predictions)
    export_rates(rates)
    export_penalties(rates)
    replicate_analysis(db, groups, predictions)


if __name__ == "__main__":
    main()
