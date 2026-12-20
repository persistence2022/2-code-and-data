from pathlib import Path
import csv, itertools, random
from math import pi
from collections import defaultdict
from statistics import mean, median, quantiles
out=Path(__file__).resolve().parent
D=out.parent
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(path,rows):
    with (out/path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
data=D/'Expanded_database'
db=read(data/'Data'/'experimental_database.csv')
columns='SourceGroup FRPType D ts L fy NativeFC NativeF Ef Es'.split()
matches=defaultdict(lambda:defaultdict(list))
for r in db:
    key=tuple(r[t] if i<2 else float(r[t]) for i,t in enumerate(columns))
    matches[key][float(r['Tf'])].append(r)
groups=[(k[0],[d[t] for t in sorted(d)]) for k,d in matches.items() if len(d)>1]
assert len(groups)==32 and sum(len(q)==3 for _,q in groups)==16
pred=defaultdict(dict)
for p in read(D/'Extended_validation'/'gpr_predictions.csv'):
    if p['model'].startswith('Membrane6_N_'):
        pred[p['model']][p['UniqueID']]=float(p['predicted_kN'])
for p in read(data/'Results'/'formal'/'predictions.csv'):
    if p['scheme']=='source':
        assert p['task']=='source_'+p['SourceGroup']
        pred[p['model']][p['UniqueID']]=float(p['predicted_kN'])
def met(y,q,cdf):
    a,b=y[0],y[-1]
    cuts=sorted({a,b,*(v for v in y+q if a<v<b)})
    result=0.
    for l,h in zip(cuts,cuts[1:]):
        d=(l+h)/2
        j=next((j for j,value in enumerate(q) if value>=d),None)
        if j is not None and y[j]>=d:
            result+=cdf((h-a)/(b-a))-cdf((l-a)/(b-a))
    if cdf is distributions['uniform']:
        direct=sum(max(0,min(y[i],q[i])-max(a,*q[:i])) for i in range(1,len(y)))/(b-a)
        assert abs(result-direct)<1e-9
    return result*100
def average(rows):return tuple(mean(col) for col in zip(*rows))
distributions={'uniform':lambda x:x,'low':lambda x:2*x-x*x,'high':lambda x:x*x}
rows=[]; effects=[]; pointrows=[]; pairs=[]
for model,predictions in sorted(pred.items()):
    for density,cdf in distributions.items():
        sources=defaultdict(list)
        for name,levels in groups:
            if not all(t['UniqueID'] in predictions for batch in levels for t in batch):continue
            y=[mean(float(t['NuTest']) for t in batch) for batch in levels]
            p=[mean(predictions[t['UniqueID']] for t in batch) for batch in levels]
            assert all(b>a for a,b in zip(y,y[1:]))
            sc=[y[0]]+p[1:]
            shift=[y[0]]+[v+y[0]-p[0] for v in p[1:]]
            diff=met(y,shift,cdf)-met(y,sc,cdf)
            end=met([y[0],y[-1]],[y[0],shift[-1]],cdf)-met([y[0],y[-1]],[y[0],sc[-1]],cdf)
            sources[name].append((diff,end,diff-end,len(y),met(y,shift,cdf)))
        by={n:average(x) for n,x in sources.items()}
        three={k:v for k,v in by.items() if v[3]==3}
        a,b,c,_,_=average(three.values())
        allmean=average(by.values())
        rows.append(dict(model=model,demand=density,sources=len(by),three_sources=len(three),all_delta_pp=allmean[0],three_delta_pp=a,endpoints_delta_pp=b,paired_contrast_pp=c))
        if density!='uniform':continue
        if model.startswith('Membrane6_N_'):
            tab=next(t for t in read(D/'Extended_validation'/'gpr_summary.csv') if t['model']==model)
            assert abs(allmean[4]-float(tab['met_pct']))<1e-7
        if model.startswith(('GPR_','KRR_')):
            tab=next(t for t in read(D/'Decision_audit'/'paired_levels.csv') if t['model']==model and t['source']=='ALL')
            assert abs(a-float(tab['change_met_three']))<1e-7 and abs(b-float(tab['change_met_ends']))<1e-7
        if model=='GPR_Membrane6_N':
            for k,v in by.items():
                pointrows.append(dict(source=k,groups=len(sources[k]),levels=v[3],delta_pp=v[0],endpoints_delta_pp=v[1],paired_contrast_pp=v[2] if v[3]==3 else ''))
            for i,j in itertools.combinations(sorted(by),2):
                pairs.append(dict(omitted_1=i,omitted_2=j,remaining_mean_pp=mean(v[0] for k,v in by.items() if k not in (i,j))))
            rng=random.Random(20261220)
            keys=sorted(three)
            def draw():
                total=0.
                for s in rng.choices(keys,k=len(keys)):
                    x=sources[s]
                    total+=sum(r[2] for r in rng.choices(x,k=len(x)))/len(x)
                return total/len(keys)
            vals=[draw() for i in range(50000)]
            ci=quantiles(vals,n=1000,method='inclusive')
            effects.append(dict(contrast_pp=c,draws=len(vals),percentile_025=ci[24],percentile_975=ci[974],seed=20261220,all_programme_median_pp=median(v[0] for v in by.values())))
save('model_comparison.csv',rows)
save('programme_contributions.csv',pointrows)
save('paired_uncertainty.csv',effects)
save('omit_two_from_scoring.csv',pairs)

def classify(demand,y,q):
    minimum=next((i for i,v in enumerate(y) if v>=demand),None)
    chosen=next((i for i,v in enumerate(q) if v>=demand),None)
    if chosen is None:
        return 'correct' if minimum is None else 'false_reject'
    if y[chosen]<demand:return 'insufficient'
    return 'correct' if chosen==minimum else 'excess'
def outcomes(nom,y,q,domain):
    counts=dict.fromkeys(('correct','insufficient','excess','false_reject'),0.)
    if domain=='grid':
        for i in range(51):
            d=nom*(10+i)/20
            counts[classify(d,y,q)]+=100/51
    else:
        l,h=0.5*nom,3*nom
        cuts=sorted({l,h,*(v for v in y+q if l<v<h)})
        for u,v in zip(cuts,cuts[1:]):
            counts[classify((u+v)/2,y,q)]+=100*(v-u)/(h-l)
    assert abs(sum(counts.values())-100)<1e-9
    return counts
folds=[]
replicates=[]
for name,levels in sorted(groups,key=lambda item:item[0]):
    first=levels[0]
    if len(first)<2:continue
    p=[mean(pred['GPR_Membrane6_N'][r['UniqueID']] for r in batch) for batch in levels]
    assert all(abs(pred['GPR_Membrane6_N'][r['UniqueID']]-p[j])<1e-6 for j,batch in enumerate(levels) for r in batch)
    y=[mean(float(r['NuTest']) for r in batch) for batch in levels]
    diameter,wall,fc,fy=(float(first[0][k]) for k in ['D','ts','NativeFC','fy'])
    core=diameter-2*wall
    nom=pi/4000*(core**2*fc+(diameter**2-core**2)*fy)
    for domain in ['grid','continuous']:
        for design in ['pooled','split']:
            anchors=[None] if design=='pooled' else first
            for rule in ['screen','shift']:
                outcomes_by_fold=[]
                for specimen in anchors:
                    anchor=y[0] if specimen is None else float(specimen['NuTest'])
                    score=y[0] if specimen is None else mean(float(r['NuTest']) for r in first if r is not specimen)
                    q=[anchor]+(p[1:] if rule=='screen' else [anchor+v-p[0] for v in p[1:]])
                    truth=[score]+y[1:]
                    counts=outcomes(nom,truth,q,domain)
                    outcomes_by_fold.append(counts)
                    folds.append(dict(source=name,domain=domain,design=design,rule=rule,nominal_kN=nom,
                                      anchor_id='group_mean' if specimen is None else specimen['UniqueID'],
                                      score_ids='|'.join(r['UniqueID'] for r in first if r is not specimen),
                                      anchor_kN=anchor,score_kN=score,**counts))
                agg={k:mean(r[k] for r in outcomes_by_fold) for k in counts}
                replicates.append(dict(source=name,levels=len(levels),domain=domain,design=design,
                                       rule=rule,folds=len(anchors),**agg))
assert sum(r['folds'] for r in replicates if (r['domain'],r['design'],r['rule'])==('grid','split','shift'))==7
save('replicate_folds.csv',folds)
save('replicate_comparison.csv',replicates)

rules=['ratio','GPR_Membrane6_N+shift','GPR_Membrane6_N+proportional','always_thickest']
metrics={r['rule']:r for r in read(out/'policy_summary.csv') if r['levels']=='0' and r['rule'] in rules}
def line(rule):
    r=metrics[rule]
    return float(r['excess'])+float(r['false_reject']),float(r['bad'])
def loss(rule,penalty):
    fixed,slope=line(rule)
    return fixed+penalty*slope
crossings=[]
for one,two in itertools.combinations(rules,2):
    a,b=line(one)
    c,d=line(two)
    penalty=(c-a)/(b-d)
    if penalty<0:continue
    cost=loss(one,penalty)
    minimal=cost<=min(loss(rule,penalty) for rule in rules)+1e-9
    crossings.append(dict(first_rule=one,second_rule=two,penalty=penalty,loss_per_100=cost,
                          on_lower_envelope=int(minimal)))
save('loss_thresholds.csv',crossings)
