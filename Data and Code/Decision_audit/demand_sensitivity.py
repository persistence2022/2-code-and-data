import csv
from collections import defaultdict, Counter
from math import isclose, fsum
from pathlib import Path
from statistics import mean, fmean

out = Path(__file__).resolve().parent
data = out.parent / 'Expanded_database'

def read(name):
    with (data/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (out/name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

db = {r['UniqueID']: r for r in read("Data/experimental_database.csv")}
models = defaultdict(dict)
for row in read("Results/formal/predictions.csv"):
    if row['scheme'] == 'source':
        key = row['UniqueID']
        assert row['task'] == 'source_' + db[key]['SourceGroup']
        assert isclose(float(row['NuTest']),float(db[key]['NuTest']))
        assert key not in models[row['model']]
        models[row['model']][key] = float(row['predicted_kN'])
assert len(db) == 115 and len(models) == 4 and all(set(x) == set(db) for x in models.values())

keys = 'SourceGroup FRPType D ts L fy NativeFC NativeF Ef Es'.split()
raw = defaultdict(lambda: defaultdict(list))
for k,r in db.items():
    raw[tuple(r[t] if t in keys[:2] else float(r[t]) for t in keys)][float(r['Tf'])].append(k)
labels = {frozenset(r['ids'].split('|')):r['group'] for r in read('Results/analysis/matched_control_groups.csv')}
groups = []
for features, levels in raw.items():
    if len(levels) < 2:
        continue
    source = features[0]
    ids = [levels[t] for t in sorted(levels)]
    label = labels[frozenset(k for ii in ids for k in ii)]
    y = [mean(float(db[k]['NuTest']) for k in ii) for ii in ids]
    assert all(y[i+1] > y[i] for i in range(len(y)-1))
    p = {m:[mean(v[k] for k in ii) for ii in ids] for m,v in models.items()}
    groups.append((label,source,y,p))
assert len(groups)==len(labels)==32 and sum(len(g[2])-1 for g in groups)==48



def outcomes(y, q, cdf):
    span = y[-1] - y[0]
    observed = [(v-y[0])/span for v in y]
    predicted = [(v-y[0])/span for v in q]
    cuts = sorted({0., 1., *(v for v in observed+predicted if 0 < v < 1)})
    stats = Counter()
    for lo, hi in zip(cuts, cuts[1:]):
        d = (lo+hi)/2
        selected = next((i for i, t in enumerate(predicted) if t >= d), None)
        actual = next(i for i, t in enumerate(observed) if t >= d)
        state = 'rejected' if selected is None else 'insufficient' if selected < actual else 'minimum' if selected == actual else 'excess'
        stats[state] += 100 * (cdf(hi)-cdf(lo))
    assert abs(fsum(stats.values())-100) < 1e-9
    return dict(met=stats['minimum']+stats['excess'], minimum=stats['minimum'],
                insufficient=stats['insufficient'], rejected=stats['rejected'])

def mean_scores(rows):
    return {field:fmean(r[field] for r in rows) for field in scores}

distributions = {'uniform':lambda x:x, 'low':lambda x:2*x-x*x, 'high':lambda x:x*x}
aggregate_rows, source_rows, group_rows = [], [], []
for subset in ('all', 'two', 'three', 'endpoints'):
    for tag, cdf in distributions.items():
        entries = []
        for label, source, y, predictions in groups:
            if subset == 'two' and len(y)!=2 or subset in ('three','endpoints') and len(y)!=3:
                continue
            p = predictions['GPR_Membrane6_N']
            if subset == 'endpoints':
                y, p = y[::2], p[::2]
            screen = outcomes(y, [y[0]]+p[1:], cdf)
            shift = outcomes(y, [y[0]]+[y[0]+z-p[0] for z in p[1:]], cdf)
            scores = {}
            for k in screen:
                scores['screen_'+k+'_pct'] = screen[k]
                scores['shift_'+k+'_pct'] = shift[k]
                scores['delta_'+k+'_pp'] = shift[k]-screen[k]
            entries.append(dict(group=label, source=source, **scores))
            group_rows.append(dict(subset=subset, demand=tag, **entries[-1]))
        sources = sorted({row['source'] for row in entries})
        stats = []
        for source in sources:
            rows = [row for row in entries if row['source']==source]
            stats.append(dict(subset=subset, demand=tag, source=source, groups=len(rows), **mean_scores(rows)))
        deltas = [s['delta_met_pp'] for s in stats]
        for i, s in enumerate(stats):
            s['delta_met_excluding_source_pp'] = fmean(deltas[:i]+deltas[i+1:])
        source_rows.extend(stats)
        omitted = [s['delta_met_excluding_source_pp'] for s in stats]
        aggregate_rows.append(dict(subset=subset, demand=tag, sources=len(sources), groups=len(entries),
             **mean_scores(stats), equal_group_delta_met_pp=mean_scores(entries)['delta_met_pp'],
             positive=sum(x>1e-9 for x in deltas), zero=sum(abs(x)<=1e-9 for x in deltas),
             negative=sum(x< -1e-9 for x in deltas), min_omit_pp=min(omitted), max_omit_pp=max(omitted)))
for subset in ('all','two','three','endpoints'):
    rows = [r for r in aggregate_rows if r['subset']==subset]
    for f in scores:
        assert abs(2*rows[0][f] - rows[1][f] - rows[2][f]) < 1e-8
for i, target in enumerate((16.04,35.88,.17,-13.37)):
    assert abs(aggregate_rows[i*3]['delta_met_pp']-target) < .005
write('demand_by_group.csv',group_rows)
write('demand_by_source.csv',source_rows)
write('demand_by_scenario.csv',aggregate_rows)

mixtures = []
for subset in ('all', 'two', 'three', 'endpoints'):
    row = {r['demand']:r['delta_met_pp'] for r in aggregate_rows if r['subset']==subset}
    a, b = row['low'], row['high']
    w = a/(a-b) if a*b<0 else None
    if w is not None:
        assert 0<w<1 and abs((1-w)*a + w*b) < 1e-10
    mixtures.append(dict(subset=subset, low_delta_met_pp=a, high_delta_met_pp=b,
                         slope_pp=b-a, uniform_delta_met_pp=row['uniform'],
                         high_weight_at_zero=w if w is not None else ''))
write('demand_mixtures.csv',mixtures)
