from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import isclose, isfinite, pi
from pathlib import Path
from statistics import mean
import csv


OUT = Path(__file__).resolve().parent
DATA = OUT.parent
MODELS = ("GPR_Raw_N", "GPR_Membrane6_N", "KRR_Raw_N", "KRR_Membrane6_N")
MEMBRANE = "GPR_Membrane6_N"
RULES = ("ratio", "shift", "proportional", "always_thickest", "first_only")
OUTCOMES = ("minimum", "excess", "insufficient", "false_reject", "correct_reject")


@dataclass(frozen=True)
class Group:
    source: str
    ids: tuple
    measured: tuple
    jacket: tuple
    nominal: float

    def estimate(self, model):
        return tuple(mean(model[k] for k in batch) for batch in self.ids)

    def gain_ratio(self):
        y, j = self.measured, self.jacket
        return mean((y[i] - y[i-1]) / (j[i] - j[i-1]) for i in range(1, len(y)))


def read(path):
    with (DATA / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matched_groups(db):
    records = defaultdict(lambda: defaultdict(list))
    for key, row in db.items():
        terms = tuple(float(row[k]) for k in ("D", "ts", "L", "fy", "NativeFC", "NativeF", "Ef", "Es"))
        signature = (row["SourceGroup"], row["FRPType"], *terms)
        records[signature][float(row["Tf"])].append(key)
    groups = []
    for signature, levels in records.items():
        if len(levels) < 2:
            continue
        source, _, diameter, wall, _, fy, fc, ff, _, _ = signature
        thicknesses = sorted(levels)
        ids = tuple(tuple(levels[t]) for t in thicknesses)
        measured = tuple(mean(float(db[i]["NuTest"]) for i in batch) for batch in ids)
        assert all(a < b for a, b in zip(measured, measured[1:]))
        core = diameter - 2 * wall
        jacket = tuple(1.7 * pi * core * ff * t / 1000 for t in thicknesses)
        nominal = pi / 4000 * (core**2 * fc + (diameter**2 - core**2) * fy)
        groups.append(Group(source, ids, measured, jacket, nominal))
    assert Counter(len(g.ids) for g in groups) == {2: 16, 3: 16}
    return groups


def estimates(db):
    result = defaultdict(dict)
    for path, formal in (("Expanded_database/Results/formal/predictions.csv", True),
                         ("Extended_validation/gpr_predictions.csv", False)):
        for row in read(path):
            model, key = row["model"], row["UniqueID"]
            source = db[key]["SourceGroup"]
            if formal:
                if row["scheme"] != "source":
                    continue
                assert row["task"] == "source_" + source
                observed = row["NuTest"]
            else:
                if not model.startswith("Membrane6_N_"):
                    continue
                assert row["source"] == source
                observed = row["observed_kN"]
            number = float(row["predicted_kN"])
            assert key not in result[model] and number > 0 and isfinite(number)
            assert isclose(float(observed), float(db[key]["NuTest"]))
            result[model][key] = number
    for model in (*MODELS, "Membrane6_N_full", "Membrane6_N_Xiong_1800"):
        assert set(result[model]) == set(db)
    for model, predictions in result.items():
        available = {db[k]["SourceGroup"] for k in predictions}
        assert set(predictions) == {k for k, v in db.items() if v["SourceGroup"] in available}
    return result


def classify(demand, measured, predictions, choices):
    target = next((i for i, v in enumerate(measured) if v >= demand), None)
    selected = next((i for i in choices if predictions[i] >= demand), None)
    if selected is None:
        return "correct_reject" if target is None else "false_reject"
    if measured[selected] < demand:
        return "insufficient"
    return "minimum" if selected == target else "excess"


def uniform_rates(y, q, choices):
    low, high = y[0], y[-1]
    cuts = sorted({low, high} | {v for v in y + q if low < v < high})
    rates = Counter()
    for left, right in zip(cuts, cuts[1:]):
        result = classify((left + right) / 2, y, q, choices)
        rates[result] += (right - left) * 100 / (high - low)
    assert isclose(sum(rates.values()), 100) and rates["correct_reject"] == 0
    return {k: rates[k] for k in OUTCOMES[:-1]}


def average(rows):
    return {key: mean(row[key] for row in rows) for key in rows[0]}


def three_level_results(groups, forecasts):
    absolute, choices, contributions = [], [], []
    for model, predictions in forecasts.items():
        by_source = defaultdict(list)
        for group in groups:
            if len(group.ids) != 3 or group.ids[0][0] not in predictions:
                continue
            y, p = group.measured, group.estimate(predictions)
            screen = (y[0], p[1], p[2])
            shift = (y[0], y[0] + p[1] - p[0], y[0] + p[2] - p[0])
            metrics = {}
            for rule, q in (("screen", screen), ("shift", shift)):
                for options, indices in (("ends", (0, 2)), ("three", (0, 1, 2))):
                    values = uniform_rates(y, q, indices)
                    values["met"] = values["minimum"] + values["excess"]
                    for outcome, pct in values.items():
                        metrics[rule, options, outcome] = pct
            by_source[group.source].append(metrics)

        means = {k: average(v) for k, v in by_source.items()}
        pooled = average(list(means.values()))
        count = len(means)
        total = sum(len(v) for v in by_source.values())
        if model in MODELS:
            assert count == 5 and total == 16

        def contrast(stats):
            return ((stats["shift", "three", "met"] - stats["screen", "three", "met"])
                    - (stats["shift", "ends", "met"] - stats["screen", "ends", "met"]))

        for options in ("three", "ends"):
            a, b = (pooled[r, options, "met"] for r in ("screen", "shift"))
            absolute.append(dict(model=model, candidates=options, sources=count, groups=total,
                                 screen_pct=a, shift_pct=b, shift_minus_screen_pp=b - a))

        if model not in MODELS:
            continue
        for src, stats in [("ALL", pooled), *sorted(means.items())]:
            size = total if src == "ALL" else len(by_source[src])
            for rule in ("screen", "shift"):
                for options in ("ends", "three"):
                    row = dict(model=model, source=src, groups=size, rule=rule, candidates=options)
                    for key in (*OUTCOMES[:-1], "met"):
                        row[key + "_pct"] = stats[rule, options, key]
                    choices.append(row)
            if src != "ALL":
                direct = contrast(stats)
                pooled_pp = contrast(pooled)
                without = mean(contrast(v) for k, v in means.items() if k != src)
                assert isclose(pooled_pp, direct / count + without * (count - 1) / count)
                contributions.append(dict(
                    model=model, source=src, groups=size, source_contrast_pp=direct,
                    contribution_pp=direct / count, pooled_contrast_pp=pooled_pp,
                    share_of_net_pct=100 * direct / (count * pooled_pp) if pooled_pp else "",
                    contrast_without_source_pp=without))
    write("absolute_rates.csv", absolute)
    write("common_reference.csv", choices)
    write("contrast_by_programme.csv", contributions)


def grid_outcomes(groups, predictions):
    coefficients = defaultdict(list)
    for group in groups:
        coefficients[group.source].append(group.gain_ratio())
    assert len(coefficients) == 9
    rates = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    for group in groups:
        source = group.source
        y, j = group.measured, group.jacket
        beta = mean(mean(v) for s, v in coefficients.items() if s != source)
        p = group.estimate(predictions)
        b = y[0]
        all_levels = tuple(range(len(y)))
        policies = {
            "ratio": (tuple(b + beta * (z - j[0]) for z in j), all_levels),
            "shift": ((b,) + tuple(b + z - p[0] for z in p[1:]), all_levels),
            "proportional": ((b,) + tuple(b * z / p[0] for z in p[1:]), all_levels),
            "always_thickest": ((float("inf"),) * len(y), (len(y) - 1,)),
            "first_only": ((b,), (0,)),
        }
        grid = [group.nominal * k / 20 for k in range(10, 61)]
        counts.update("first" if d <= b else "above" if d > y[-1] else "upgrade" for d in grid)
        for rule, (q, indices) in policies.items():
            outcomes = Counter(classify(d, y, q, indices) for d in grid)
            rates[source][rule].append({k: Fraction(100 * outcomes[k], len(grid)) for k in OUTCOMES})
    assert counts == {"first": 713, "upgrade": 215, "above": 704}
    return rates


def minimum_loss_intervals(lines):
    crossings = {Fraction(0)}
    for (a, b), (c, d) in combinations(lines.values(), 2):
        if b != d and (c - a) / (b - d) > 0:
            crossings.add((c - a) / (b - d))
    points = sorted(crossings)
    last = None
    for left, right in zip(points, points[1:] + [None]):
        u = left + 1 if right is None else (left + right) / 2
        winner = min(lines, key=lambda rule: lines[rule][0] + u * lines[rule][1])
        if winner != last:
            yield left, winner
            last = winner


def loss_results(rates):
    losses, regions = [], []
    for omitted in ("none", *sorted(rates)):
        sources = [s for s in rates if s != omitted]
        total = sum(len(rates[s]["ratio"]) for s in sources)
        base = dict(omitted_from_scoring=omitted, sources=len(sources), groups=total, loads=51 * total)
        lines = {}
        for rule in RULES:
            pct = average([average(rates[s][rule]) for s in sources])
            assert sum(pct.values()) == 100
            a, b = pct["excess"] + pct["false_reject"], pct["insufficient"]
            lines[rule] = a, b
            losses.append(dict(**base, rule=rule,
                               correct_pct=float(pct["minimum"] + pct["correct_reject"]),
                               excess_pct=float(pct["excess"]), false_reject_pct=float(pct["false_reject"]),
                               insufficient_pct=float(b), intercept_per_100=float(a), slope_per_100=float(b)))
        for n in (4, 5):
            eligible = {key: lines[key] for key in RULES[:n]}
            intervals = list(minimum_loss_intervals(eligible))
            for i, (left, rule) in enumerate(intervals):
                right = intervals[i + 1][0] if i + 1 < len(intervals) else None
                a, b = lines[rule]
                assert all(a + b * left <= c + d * left for c, d in eligible.values())
                regions.append(dict(**base, rules=n, minimum_loss_rule=rule,
                                    lower_penalty=float(left),
                                    upper_penalty="" if right is None else float(right)))
    write("grid_losses.csv", losses)
    write("loss_regions.csv", regions)


def main():
    rows = read("Expanded_database/Data/experimental_database.csv")
    db = {row["UniqueID"]: row for row in rows}
    assert len(rows) == len(db) == 115
    groups = matched_groups(db)
    forecasts = estimates(db)
    three_level_results(groups, forecasts)
    loss_results(grid_outcomes(groups, forecasts[MEMBRANE]))


if __name__ == "__main__":
    main()
