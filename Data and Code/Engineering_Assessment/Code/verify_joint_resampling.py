from pathlib import Path
from collections import defaultdict, Counter
import csv, json, math, hashlib
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
PROJECT = R
cfg = json.loads((R/'Config/decision_config.json').read_text(encoding='utf-8'))
ext = json.loads((R/'Config/scenario_config.json').read_text(encoding='utf-8'))
OUT = R/'Results/Assessment'
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check(a,b,label):
    if b == '' or pd.isna(b):assert a is None or pd.isna(a),(label,a,b)
    else:assert math.isclose(float(a),float(b),rel_tol=2e-12,abs_tol=2e-9),(label,a,b)
raw = rows(PROJECT/cfg['database_relative_to_project'])
byid = {r['UniqueID']:r for r in raw}
predrows = [r for r in rows(PROJECT/cfg['predictions_relative_to_project']) if r['scheme']=='source']
pred = {(r['model'],r['UniqueID']):float(r['predicted_kN']) for r in predrows}
for m in cfg['models']:
    rr=[r for r in predrows if r['model']==m]
    assert len(rr)==115 and {r['UniqueID'] for r in rr}==set(byid)
    assert all(r['task']=='source_'+byid[r['UniqueID']]['SourceGroup'] for r in rr)
groupdata={}
for g in rows(R/'Results/Primary/control_groups.csv'):
    ids=g['ids'].split('|'); rr=[byid[i] for i in ids]
    for f in cfg['grouping_fields']:
        assert len({r[f] for r in rr})==1,(g['group'],f)
    D,ts,fc,fy=(float(rr[0][x]) for x in ('D','ts','NativeFC','fy'))
    B=(math.pi*(D/2-ts)**2*fc+math.pi*ts*(D-ts)*fy)/1000
    check(B,g['nominal_capacity_kN'],'nominal')
    ti=sorted({float(r['Tf']) for r in rr}); oo=[]; pp={m:[] for m in cfg['models']}
    for t in ti:
        qq=[r for r in rr if float(r['Tf'])==t]
        oo.append(math.fsum(float(r['NuTest']) for r in qq)/len(qq))
        for m in pp:pp[m].append(math.fsum(pred[m,r['UniqueID']] for r in qq)/len(qq))
    groupdata[g['group']]={'source':g['source'],'Tf':ti,'N':oo,'pred':pp,'B':B}
assert len(groupdata)==32 and len({g['source'] for g in groupdata.values()})==9
scenarios={'descriptor_only':(10,60,20,False,False),'known_first_level':(1,20,20,True,True),
           'anchored_matched':(10,60,20,True,False),'descriptor_dense':(20,120,40,False,False),
           'anchored_matched_dense':(20,120,40,True,False)}
dec=rows(OUT/'all_scenarios_decisions.csv');seen=set(); derived=[]; counts=Counter()
metrics=['adequate_selection','exact_adequate_selection','excess_adequate_selection','insufficient_selection','rejected','false_rejection','correct_rejection','oracle_agreement','exact_feasible_selection','signed_thickness_error_mm','adequate_excess_Tf_mm','adequate_excess_Tf_range_fraction','adequate_excess_Tf_oracle_fraction','selected_shortfall_kN','insufficient_shortfall_kN','insufficient_shortfall_fraction']
for r in dec:
    sc,policy,gid=r['scenario'],r['policy'],r['group']; rat=float(r['demand_ratio']);g=groupdata[gid]
    key=(sc,policy,gid,rat);assert key not in seen;seen.add(key);counts[sc,policy,gid]+=1
    lo,hi,den,ap,ad=scenarios[sc];assert any(rat==k/den for k in range(lo,hi+1))
    truth=g['N'];ti=g['Tf'];B=g['B'];q=rat*B+(truth[0] if ad else 0)
    check(q,r['demand_kN'],key)
    oracle=next((i for i,n in enumerate(truth) if n>=q),-1)
    domain='infeasible' if oracle<0 else ('lowest_level_sufficient' if truth[0]>=q else 'nontrivial_feasible')
    if policy=='Always_lowest':selected=0;estimate=None
    elif policy=='Always_largest':selected=len(ti)-1;estimate=None
    else:
        pv=g['pred'][policy]
        estimates=[truth[0]+v-pv[0] if ap else v for v in pv]
        selected=next((i for i,n in enumerate(estimates) if n>=q),-1)
        estimate=estimates[selected] if selected>=0 else None
    assert int(r['oracle_level_index'])==oracle and int(r['selected_level_index'])==selected,key
    assert r['truth_domain']==domain and r['source']==g['source'],key
    check(estimate,r['selected_prediction_kN'],key)
    ok=selected>=0 and truth[selected]>=q; bad=selected>=0 and not ok;rej=selected<0
    dt=ti[selected]-ti[oracle] if selected>=0 and oracle>=0 else None
    value={'adequate_selection':ok,'exact_adequate_selection':ok and selected==oracle,
      'excess_adequate_selection':ok and selected!=oracle,'insufficient_selection':bad,'rejected':rej,
      'false_rejection':rej and oracle>=0,'correct_rejection':rej and oracle<0,'oracle_agreement':selected==oracle,
      'exact_feasible_selection':selected==oracle if oracle>=0 else None,'signed_thickness_error_mm':dt,
      'adequate_excess_Tf_mm':dt if ok else None,
      'adequate_excess_Tf_range_fraction':dt/(ti[-1]-ti[0]) if ok else None,
      'adequate_excess_Tf_oracle_fraction':dt/ti[oracle] if ok else None,
      'selected_shortfall_kN':max(0,q-truth[selected]) if selected>=0 else None,
      'insufficient_shortfall_kN':q-truth[selected] if bad else None,
      'insufficient_shortfall_fraction':(q-truth[selected])/q if bad else None}
    for m,v in value.items():
        if isinstance(v,(bool,np.bool_)):assert r[m]==str(v), (key,m,v,r[m])
        else:check(v,r[m],(key,m))
    value.update(scenario=sc,policy=policy,source=g['source'],group=gid,truth_domain=domain,truth_feasible=oracle>=0)
    derived.append(value)
for sc,(lo,hi,den,ap,ad) in scenarios.items():
    for p in cfg['models']+cfg['diagnostic_policies']:
        for gid in groupdata:assert counts[sc,p,gid]==hi-lo+1
assert len(dec)==62208
df=pd.DataFrame(derived);summary=rows(OUT/'decision_summary.csv');aggregate_checks=0
for r in summary:
    sub=df[(df.scenario==r['scenario'])&(df.policy==r['policy'])]
    domain=r['evaluation_domain']
    if domain=='truth_feasible':sub=sub[sub.truth_feasible]
    elif domain!='all_requests':sub=sub[sub.truth_domain==domain]
    assert len(sub)==int(r['requests']) and sub.group.nunique()==int(r['groups']) and sub.source.nunique()==int(r['sources'])
    for m in metrics:
        gg=sub.groupby(['source','group'])[m].mean()
        if r['weighting']=='source_equal':gg=gg.groupby(level=0).mean()
        check(gg.mean(),r[m],(r['scenario'],r['policy'],domain,m));aggregate_checks+=1
        assert int(sub[m].notna().sum())==int(r[m+'_requests'])
        assert int(gg.notna().sum())==int(r[m+'_valid_weighting_units'])

ss=ext['all_scenario_order'];pol=cfg['models']+cfg['diagnostic_policies'];mm=['exact_adequate_selection','excess_adequate_selection','insufficient_selection','rejected','adequate_selection']
gg=df[df.truth_domain=='nontrivial_feasible'].groupby(['source','group','scenario','policy'])[mm].mean()
sources=sorted(df.source.unique()); gids=sorted(groupdata); gidindex={v:i for i,v in enumerate(gids)}
tensor=np.array([[gg.loc[(groupdata[gid]['source'],gid,s,p)].to_numpy(float) for s in ss for p in pol] for gid in gids]).reshape(32,-1)
rng=np.random.default_rng(ext['paired_resampling_seed']);n=ext['paired_resampling_draws'];ix=rng.integers(0,9,size=(n,9));W=np.zeros((n,32))
for slot in range(9):
    for si,source in enumerate(sources):
        targets=np.flatnonzero(ix[:,slot]==si);local=sorted([g for g in gids if groupdata[g]['source']==source]);k=len(local)
        draw=rng.integers(0,k,size=(len(targets),k));idx=np.array([gidindex[v] for v in local])[draw]
        np.add.at(W,(np.repeat(targets,k),idx.ravel()),1/(9*k))
assert np.allclose(W.sum(axis=1),1,rtol=0,atol=2e-15)
boot=(W@tensor).reshape(n,len(ss),len(pol),len(mm))
stored=np.load(OUT/'joint_paired_resampling.npz')['draws'];max_boot=float(np.max(abs(boot-stored)))
assert max_boot<2e-14
for r in rows(OUT/'joint_resampling_intervals.csv'):
    arr=boot[:,ss.index(r['scenario']),pol.index(r['policy']),mm.index(r['metric'])]
    l,h=np.quantile(arr,[.025,.975]);check(l,r['percentile_2_5'],'bootlow');check(h,r['percentile_97_5'],'boothigh')
contrast_checks=0
for r in rows(OUT/'joint_paired_contrasts.csv'):
    mi=mm.index(r['metric'])
    if r['comparison']=='same_demand_anchored_minus_descriptor':
        p=pol.index(r['policy']);arr=boot[:,ss.index('anchored_matched'),p,mi]-boot[:,ss.index('descriptor_only'),p,mi]
    else:
        s=ss.index(r['comparison'].removesuffix('_raw_minus_membrane'));fam=r['policy']
        arr=boot[:,s,pol.index(fam+'_Raw_N'),mi]-boot[:,s,pol.index(fam+'_Membrane6_N'),mi]
    l,h=np.quantile(arr,[.025,.975]);check(l,r['percentile_2_5'],'contrastlow');check(h,r['percentile_97_5'],'contrasthigh');contrast_checks+=1
report={'status':'PASS','decision_rows':len(dec),'decision_metrics_per_row':len(metrics),'source_groups':9,'control_groups':32,'aggregate_metric_checks':aggregate_checks,'bootstrap_draws_independently_reconstructed':n,'bootstrap_coordinates':int(boot.size),'max_bootstrap_difference':max_boot,'paired_interval_rows':contrast_checks,'combined_decisions_sha256':hashlib.sha256((OUT/'all_scenarios_decisions.csv').read_bytes()).hexdigest(),'no_predictor_refit':True,'method':'Independent raw-record/CSV loop choices and group-weight matrix bootstrap; no analysis functions imported'}
print(json.dumps(report,indent=2))
