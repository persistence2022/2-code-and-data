"""Recalculate manuscript decision metrics from the accompanying CSV files only.
Run with Python 3.10+ from any directory. Outputs are regenerated in this directory.
Uses no serialized objects and does not refit or alter the submitted models.
"""
import csv
from collections import defaultdict, Counter
from math import pi, isclose
from pathlib import Path
from statistics import mean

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
ratios = defaultdict(list)
for features, levels in raw.items():
    if len(levels) < 2:
        continue
    source, _, D, ts, L, fy, fc, ff, Ef, Es = features
    ids = [levels[t] for t in sorted(levels)]
    label = labels[frozenset(k for ii in ids for k in ii)]
    y = [mean(float(db[k]['NuTest']) for k in ii) for ii in ids]
    assert all(y[i+1] > y[i] for i in range(len(y)-1))
    p = {m:[mean(v[k] for k in ii) for ii in ids] for m,v in models.items()}
    j = [1.7*pi*(D-2*ts)*ff*t/1000 for t in sorted(levels)]
    nom = (pi/4000)*((D-2*ts)**2*fc + (D**2-(D-2*ts)**2)*fy)
    ratios[source].append(mean((y[i]-y[i-1])/(j[i]-j[i-1]) for i in range(1,len(y))))
    groups.append((label,source,y,p,j,nom))
assert len(groups)==len(labels)==32 and sum(len(g[2])-1 for g in groups)==48

def aggregate(rows,field):
    acc=defaultdict(list)
    for r in rows:
        acc[r['source']].append(r[field])
    return mean(mean(v) for v in acc.values())

def continuous(y,q):

    cuts=sorted({y[0],y[-1],*(v for v in y+q if y[0]<v<y[-1])})
    counts=Counter()
    for a,b in zip(cuts,cuts[1:]):
        state=choice(y,q,(a+b)/2)
        counts[state]+=100*(b-a)/(y[-1]-y[0])
    return {'met':counts['min']+counts['excess'],'minimum':counts['min'],
            'insufficient':counts['bad'],'rejected':counts['miss']}

def choice(y,q,demand):
    first = next((i for i,z in enumerate(y) if z>=demand),None)
    select = next((i for i,z in enumerate(q) if z>=demand),None)
    if select is None:
        return 'correct_reject' if first is None else 'miss'
    if y[select]<demand:
        return 'bad'
    return 'min' if select==first else 'excess'

def grid(y,q,nom):
    cases=[choice(y,q,nom*(10+i)/20) for i in range(51)]
    ct=Counter(cases)
    return {key:100*val/51 for key,val in {
        'best_or_reject':ct['min']+ct['correct_reject'], 'excess':ct['excess'],
        'bad':ct['bad'], 'false_reject':ct['miss']}.items()}

details=[]
sensitivity=[]
num=Counter()
for label,s,y,p,j,nom in groups:
    beta=mean(mean(vals) for src,vals in ratios.items() if src!=s)
    b=y[0]
    for i in range(51):
        dem=nom*(10+i)/20
        num['low' if dem<=b else 'attainable' if dem<=y[-1] else 'above']+=1
    policies={'ratio':[b+beta*(v-j[0]) for v in j],
              'always_next':[0,float('inf')]+[0]*(len(y)-2),
              'always_thickest':[0]*(len(y)-1)+[float('inf')]}
    for m,v in p.items():
        policies[m]=v
        policies[m+'+screen']=[b]+v[1:]
        policies[m+'+shift']=[b]+[b+z-v[0] for z in v[1:]]
        policies[m+'+proportional']=[b*z/v[0] for z in v]
    for rule,q in policies.items():
        row=dict(group=label,source=s,levels=len(y),rule=rule)
        result=continuous(y,q)
        assert abs(result['met']+result['insufficient']+result['rejected']-100)<1e-8
        details.append({**row,**result,**grid(y,q,nom)})
        if len(y)==3:

            limited=continuous([b,y[-1]],[q[0],q[-1]])
            floor=100*max(y[-1]-y[1]-max(q[-1]-q[1],0),0)/(y[-1]-b)
            sensitivity.append({**row,'met_three':result['met'],'met_ends':limited['met'],
                                'floor':floor,'unmet':100-result['met']})
print('Grid:',num)
print('Group support:', Counter((s,len(y)) for _,s,y,_,_,_ in groups))
print('Capacity MAPE, source MAPE, pair MAE')
for m,v in models.items():
    errs=[dict(source=db[k]['SourceGroup'],ape=100*abs(1-v[k]/float(db[k]['NuTest']))) for k in v]
    deltas=[abs((p[m][i]-p[m][i-1])-(y[i]-y[i-1])) for _,_,y,p,_,_ in groups for i in range(1,len(y))]
    print(m, mean(r['ape'] for r in errs), aggregate(errs,'ape'),mean(deltas))
summary=[]
for level in (0,2,3):
    for rule in sorted(policies):
        rows=[r for r in details if (not level or r['levels']==level) and r['rule']==rule]
        summary.append(dict(levels=level,rule=rule,groups=len(rows),sources=len(set(r['source'] for r in rows)),
            **{k:aggregate(rows,k) for k in list(rows[0])[4:]}))
for k,exp in [('',27.1953),('+screen',60.7133),('+shift',76.7539)]:
    assert abs(next(r['met'] for r in summary if r['levels']==0 and r['rule']=='GPR_Membrane6_N'+k)-exp)<0.000051
assert num==dict(low=713,attainable=215,above=704)
paired=[]
for src in ['ALL']+sorted(set(r['source'] for r in sensitivity)):
    for model in models:
        rr=[r for r in sensitivity if src=='ALL' or r['source']==src]
        vals={}
        for pol in ('screen','shift'):
            selected=[r for r in rr if r['rule']==model+'+'+pol]
            for fld in ('met_three','met_ends'):
                vals[pol+'_'+fld]=aggregate(selected,fld)
        for fld in ('met_three','met_ends'):
            vals['change_'+fld]=vals['shift_'+fld]-vals['screen_'+fld]
        vals['floor_shift']=aggregate(selected,'floor')
        paired.append(dict(source=src,model=model,groups=len(selected),**vals))
write("group_results.csv",details)
write("policy_summary.csv",summary)
write("paired_levels.csv",paired)
for r in paired:
    if r['model']=='GPR_Membrane6_N' or r['source']=='ALL':
        print(*[round(v,4) if isinstance(v,float) else v for v in r.values()])
for r in summary:
    if r['levels']==0:
        print(*[round(v,4) if isinstance(v,float) else v for v in r.values()])
    

runs = defaultdict(dict)
for r in read('../Decision_study/Training/perturbation_predictions.csv'):
    if r['cohort']!='115' or r['model']!='GPR_Membrane6_N':
        continue
    uid = r['UniqueID']
    assert r['task']=='source_'+db[uid]['SourceGroup']
    run = runs[r['arm']+'_'+r['rep']]
    assert uid not in run
    run[uid]=float(r['predicted_kN'])
assert len(runs)==12 and all(set(v)==set(db) for v in runs.values())
runs['reference']=models['GPR_Membrane6_N']
pert=[]
for arm,pred in runs.items():
    rows=defaultdict(list)
    for features,levels in raw.items():
        if len(levels)<2:
            continue
        idx=[levels[t] for t in sorted(levels)]
        y=[mean(float(db[k]['NuTest']) for k in ii) for ii in idx]
        p=[mean(pred[k] for k in ii) for ii in idx]
        scr=[y[0]]+p[1:]
        add=[y[0]]+[y[0]+z-p[0] for z in p[1:]]
        subsets={'observed_'+str(len(y)):slice(None)}
        if len(y)==3:
            subsets['ends_only']=slice(None,None,2)
        for name,sl in subsets.items():
            sv=continuous(y[sl],scr[sl])
            av=continuous(y[sl],add[sl])
            rows[name].append({'source':features[0], 'met_change':av['met']-sv['met'],
                               'minimum_change':av['minimum']-sv['minimum'],
                               'bad_change':av['insufficient']-sv['insufficient'],
                               'miss_change':av['rejected']-sv['rejected']})
    for name,records in rows.items():
        pert.append(dict(setting=arm,selection=name,**{k:aggregate(records,k) for k in list(records[0])[1:]}))
        if arm=='reference':
            print(name, {s:round(mean(r['met_change'] for r in records if r['source']==s),4) for s in sorted(set(r['source'] for r in records))})
for name in rows:
    values=[r['met_change'] for r in pert if r['setting']!='reference' and r['selection']==name]
    print(name, min(values), max(values))
write('tuning_checks.csv',pert)
