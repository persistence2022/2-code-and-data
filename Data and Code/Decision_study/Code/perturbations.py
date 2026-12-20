import os,sys,json,hashlib,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
root=Path(__file__).resolve().parents[1]
C=root.parent
R=C/'Expanded_database'
O=C/'Comparison'
sys.path.insert(0,str(R/'Code'))
import numpy as np,pandas as pd
from learning import tune,predict,group_folds

def js(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

config=root/'Config'/'design.json'
plan=js(config)
db={79:pd.read_csv(O/'Data/main79.csv'),115:pd.read_csv(R/'Data/experimental_database.csv',float_precision='round_trip')}
tasks={79:js(O/'Config/tasks.json'),115:js(R/'Config/formal_tasks.json')}
idx={(n,z['task']):z for n in db for z in tasks[n] if z['scheme']=='source' or (z['scheme']=='full' and n==79)}
deps=[Path(__file__),config,C/'requirements-lock.txt',O/'Data/main79.csv',R/'Data/experimental_database.csv',O/'Config/tasks.json',R/'Config/formal_tasks.json']+sorted((R/'Code').glob('*.py'))
ident=hashlib.sha256(''.join(checksum(f) for f in deps).encode()).hexdigest()
def conditions(quick=False):
    for n,t in idx:
        if quick and t!='source_Che':
            continue
        for m in plan['estimators']:
            for arm in (['control']if quick else ['search_only','fold_only','both']):
                for k,(a,b)in enumerate([[0,0]]if quick else plan[arm],1):
                    yield n,t,m,arm,k,a,b

def context(arg):
    n,task,model,group,rep,dd,df=arg
    z=idx[n,task]
    tab=db[n]
    tr=tab.iloc[z['train']].copy()
    if task=='full79':
        te=db[115][~db[115].UniqueID.isin(tr.UniqueID)].copy()
    else:
        te=tab.iloc[z['test']].copy()
    assert not set(tr.SourceGroup)&set(te.SourceGroup) and tr.UniqueID.tolist()==z['training_ids']
    assert not set(tr.UniqueID)&set(te.UniqueID)
    kind,view=model.split('_',1)
    s=int(z['seed'])+(0 if kind=='GPR'else 41000)+dd
    fs=int(z['seed'])+1111+df
    return tr,te,kind,view,s,fs

def one(arg,cache):
    n,task,model,group,rep,dd,df=arg
    p=Path(cache)/f'{n}_{task}_{model}_{group}_{rep}.json'
    tr,te,kind,view,s,fs=context(arg)
    if p.is_file():
        previous=js(p)
        if previous['contract']==ident and previous['signature']==hashlib.sha256(previous['values'].encode()).hexdigest():
            return json.loads(previous['values'])
    fit,best,rec,lab=tune(tr,kind,view,s,fs,plan['budget'])
    assert list(lab)==idx[n,task]['inner_labels']if df==0 else set(lab)=={0,1,2}
    assert not any(len(set(lab[np.where(tr.SeriesGroup.to_numpy()==t)[0]]))>1 for t in set(tr.SeriesGroup))
    val=predict(fit,te)
    assert np.isfinite(val).all() and (val>0).all()
    predmap=dict(zip(te.UniqueID,val))
    if group=='control':
        check=pd.read_csv(({79:O,115:R}[n])/'Results/formal/predictions.csv',float_precision='round_trip')
        reference=check[(check.task==task)&(check.model==model)].set_index('UniqueID').predicted_kN
        assert max(abs(float(reference[v])-predmap[v])for v in predmap)<1.e-5
    assert all(x['status']=='complete' for x in rec)
    row=dict(cohort=n,task=task,model=model,arm=group,rep=rep,search_seed=s,fold_seed=fs,training_ids=tr.UniqueID.tolist(),inner=[int(x)for x in lab],selected=int(best['number']),selected_score=best['value'],parameters=best['params'],candidates=[dict(number=r['number'],score=r['value'],parameters=r['params'])for r in rec],predictions=predmap)
    txt=json.dumps(row,ensure_ascii=False,allow_nan=False)
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(dict(contract=ident,signature=hashlib.sha256(txt.encode()).hexdigest(),values=txt)),encoding='utf-8')
    q.replace(p)
    return row

def compute(dest,workers,cache,quick=False):
    dest=Path(dest)
    cache=Path(cache)
    assert workers>0
    cache.mkdir(exist_ok=True,parents=True)
    work=list(conditions(quick))
    results=[]
    with ProcessPoolExecutor(max_workers=workers)as pool:
        todo=[pool.submit(one,x,cache) for x in work]
        for i,f in enumerate(as_completed(todo),1):
            results.append(f.result())
            if i%72==0 or i==len(work):
                print(i,'/',len(work),flush=True)
    if quick:return
    dest.mkdir(exist_ok=True,parents=True)
    outputs={k:[] for k in ['perturbation_predictions','partition_design','candidate_scores','chosen_parameters']}
    partitions={}
    for r in sorted(results,key=lambda x:tuple(x[k] for k in ('arm','rep','cohort','task','model'))):
        base={k:r[k] for k in ('arm','rep','cohort','task','model')}
        for name,value in r['predictions'].items():
            outputs['perturbation_predictions'].append(dict(**base,UniqueID=name,predicted_kN=value))
        key=(r['cohort'],r['task'],r['fold_seed'])
        matches=list(zip(r['training_ids'],r['inner']))
        if key in partitions:
            assert partitions[key]==matches
        else:
            partitions[key]=matches
            for u,label in matches:
                outputs['partition_design'].append(dict(cohort=key[0],task=key[1],fold_seed=key[2],UniqueID=u,fold=label))
        def params(x):
            return json.dumps(x['parameters'],sort_keys=True,separators=(',',':'))
        for j in r['candidates']:
            outputs['candidate_scores'].append(dict(**base,candidate=j['number'],inner_MAPE=j['score'],parameters=params(j)))
        outputs['chosen_parameters'].append(dict(**base,search_seed=r['search_seed'],fold_seed=r['fold_seed'],candidate=r['selected'],inner_MAPE=r['selected_score'],parameters=params(r)))
    assert len(results)==864 and len(outputs['candidate_scores'])==27648
    for k,rows in outputs.items():
        pd.DataFrame(rows).to_csv(dest/(k+'.csv'),index=False,encoding='utf-8-sig',lineterminator='\n')

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    compute(a.folder,a.workers,a.folder.parent/'intermediate',a.smoke)
