"""Cross-source tree checks on the published response and covariate table."""
import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

HERE = Path(__file__).resolve().parent
args = argparse.ArgumentParser()
args.add_argument('--data', type=Path, default=HERE.parent,
                  help='Directory containing Expanded_database')
DATA = args.parse_args().data / 'Expanded_database'
MOH = 'Mohammed2025'
XIO = 'Xiong'


def read(path):
    with (DATA / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (HERE / (name + '.csv')).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


db = {r['UniqueID']: r for r in read('Data/experimental_database.csv')}
uids = list(db)
assert len(db) == 115
y = np.array([float(r['NuTest']) for r in db.values()])
sources = np.array([r['SourceGroup'] for r in db.values()])
programmes = sorted(set(sources))
assert len(programmes) == 11
fields = 'D ts L Tf fy NativeFC NativeF Ef Es'.split()
x = np.array([[float(r[k]) for k in fields] for r in db.values()])
D,t,L,T,fy,fc,ff,Ef,Es = x.T
nref = 0.001*D*D*fc
indic = np.array([[int(r['FRPType']==f) for f in ['GFRP','BFRP']] for r in db.values()])
maps = {'raw': (x, np.ones_like(y), 8),
        'mem': (np.column_stack([t/D,L/D,fy/fc,Es/fc,T*ff/(D*fc),T*Ef/(D*fc)]), nref, 3)}
sets = [(rep, size) for rep in ['raw','mem'] for size in [1,3]]

groupidx = defaultdict(lambda: defaultdict(list))
for i,uid in enumerate(uids):
    groupidx[(sources[i], db[uid]['FRPType'], *np.delete(x[i],3))][T[i]].append(i)
groups = []
for key,by_level in groupidx.items():
    if len(by_level)>1:
        groups.append((key[0], [by_level[h] for h in sorted(by_level)]))
assert len(groups)==32 and sum(len(ids)-1 for _,ids in groups)==48


def select(target, pred):

    assert np.all(np.diff(target)>0)
    b,h = target[0],target[-1]
    q = b + (pred-pred[0])
    last,met,minimum,bad = b,0.,0.,0.
    for i in range(1,len(target)):
        hi = min(q[i], h)
        good = max(0.,min(hi,target[i])-last)
        met += good
        minimum += max(0.,min(hi,target[i])-max(last,target[i-1]))
        bad += max(0.,hi-last)-good
        last = max(last,hi)
    return np.array([minimum, met, bad, h-last])*100/(h-b)


def assess(v, omitted=()):
    mask = ~np.isin(sources, list(omitted))
    assert np.isfinite(v[mask]).all() and np.all(v[mask]>0)
    a = 100*np.abs(v-y)/y
    good = {}
    errors = []
    for s in programmes:
        if s in omitted:
            continue
        one = []
        for source,idx in groups:
            if s!=source:
                continue
            vals = np.array([np.mean(y[ii]) for ii in idx])
            pred = np.array([np.mean(v[ii]) for ii in idx])
            errors.extend(np.abs(np.diff(pred)-np.diff(vals)))
            one.append(select(vals,pred))
        if one:
            good[s] = np.mean(one,axis=0)
    minimum, met, bad, reject = np.mean(list(good.values()),axis=0)
    assert np.isclose(met+bad+reject,100)
    return dict(tests=int(mask.sum()), sources=len(set(sources[mask])), gains=len(errors),
                decision_sources=len(good), MAPE_pct=np.mean(a[mask]),
                source_MAPE_pct=mean(np.mean(a[sources==s]) for s in programmes if s not in omitted),
                gain_MAE_kN=mean(errors), minimum_pct=minimum, met_pct=met,
                insufficient_pct=bad, rejected_pct=reject)


@lru_cache(None)
def fit(removed, rep, size, noEs):

    train = ~np.isin(sources,list(removed))
    mat,ref,es = maps[rep]
    u = np.delete(mat,es,axis=1) if noEs else mat
    z = np.column_stack([np.log(u),indic])
    z = z[:,np.std(z[train],ddof=1,axis=0)>1e-12]
    reg = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=size,
                              max_features=1.0, bootstrap=False, criterion='squared_error',
                              random_state=42, n_jobs=1)
    reg.fit(z[train],np.log(y[train]/ref[train]))
    preds = np.full_like(y, np.nan)
    preds[~train] = ref[~train]*np.exp(reg.predict(z[~train]))
    return preds


def cross(rep, size, omitted=(), noEs=False):
    v = np.full_like(y,np.nan)
    for test in programmes:
        if test not in omitted:
            removed = tuple(sorted([*omitted,test]))
            m = sources==test
            v[m] = fit(removed,rep,size,noEs)[m]
    return v


summary,records,scores = [],[],[]


def add(tag,v,omitted=()):
    row = dict(model=tag,**assess(v,omitted))
    summary.append(row)
    print(' '.join(str(round(t,4)) if isinstance(t,float) else str(t) for t in row.values()), flush=True)
    for i,uid in enumerate(uids):
        if sources[i] not in omitted:
            records.append(dict(model=tag,UniqueID=uid,source=sources[i],
                                observed_kN=y[i],predicted_kN=v[i]))


if __name__ == '__main__':
    archived = read('Results/formal/predictions.csv')
    for model in ['GPR_Raw_N','GPR_Membrane6_N']:
        saved = {r['UniqueID']:float(r['predicted_kN']) for r in archived
                 if r['model']==model and r['scheme']=='source'}
        add(model,np.array([saved[k] for k in uids]))
    assert np.isclose(summary[1]['met_pct'],76.7538673)
    for rep in ['raw','mem']:
        base = cross(rep,1)
        add(rep,base)
        add(rep+'_no_Es',cross(rep,1,noEs=True))
        for s in (MOH,XIO):
            add(rep+'_mask_'+s,base,(s,))
            add(rep+'_omit_'+s,cross(rep,1,(s,)),(s,))

    nested = {m:np.full_like(y,np.nan) for m in ['MAPE','minimum']}
    for test in programmes:
        trials = []
        for rep,size in sets:
            inner = assess(cross(rep,size,(test,)),(test,))
            trials.append(dict(test_source=test,representation=rep,leaf=size,**inner))
        for m in nested:
            best = min(trials,key=lambda r:r['MAPE_pct'] if m=='MAPE' else -r['minimum_pct'])
            for r in trials:
                r['chosen_'+m] = int(r is best)
            v = fit((test,),best['representation'],best['leaf'],False)
            nested[m][sources==test] = v[sources==test]
        scores.extend(trials)
    for m,v in nested.items():
        add('nested_'+m,v)
    save('summary',summary)
    save('predictions',records)
    save('inner_scores',scores)
