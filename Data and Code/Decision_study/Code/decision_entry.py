from pathlib import Path
import os,sys,subprocess,runpy,tempfile,math,csv,json,hashlib
from collections import defaultdict
root=Path(__file__).resolve().parents[1]
code=root/'Code'
sys.path.insert(0,str(code))
programs=['demand_intervals','matched_errors','demand_grid','capacity_bands','source_weights','fixed_transfer','transfer_selection','paired_identity','perturbation_metrics','matched_weights','summary','weight_differences','interval_transitions','selection_floor','reference_gains']

def compare_values(u,v,label):
    if u==v:return
    try:
        a=float(u)
        b=float(v)
    except ValueError:
        raise ValueError((label,u,v))
    assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-7),(label,u,v)

def compare(a,b):
    def fields(p):
        with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))
    files=sorted(a.glob('*.csv'))
    assert len(files)==46 and {p.name for p in files}=={p.name for p in b.glob('*.csv')}
    n=0
    for p in files:
        x=fields(p)
        y=fields(b/p.name)
        assert len(x)==len(y) and x[0]==y[0],p.name
        for k,(r,t) in enumerate(zip(x,y)):
            assert len(r)==len(t),p.name
            for j,(u,v) in enumerate(zip(r,t)):
                compare_values(u,v,(p.name,k,j))
                n+=1
    print(len(files),'decision tables,',n,'entries')

def checkfit(d):
    from perturbations import js,db,conditions,context,group_folds
    def read(p):
        with (d/p).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
    def key(r):return (int(r['cohort']),r['task'],r['model'],r['arm'],int(r['rep']))
    def part(r):return (int(r['cohort']),r['task'],int(r['fold_seed']))
    desc=read('chosen_parameters.csv')
    specs={key(r):r for r in desc}
    assert len(desc)==len(specs)==864
    trials=defaultdict(list)
    folds=defaultdict(list)
    pred=defaultdict(list)
    for r in read('candidate_scores.csv'):
        trials[key(r)].append((float(r['inner_MAPE']),int(r['candidate']),r['parameters']))
    for r in read('partition_design.csv'):
        folds[part(r)].append((r['UniqueID'],int(r['fold'])))
    for r in read('perturbation_predictions.csv'):
        pred[key(r)].append(r['UniqueID'])
        assert math.isfinite(float(r['predicted_kN'])) and float(r['predicted_kN'])>0.
    assert set(pred)==set(trials)==set(specs)
    assert len(folds)==90
    for arg in conditions():
        k=arg[:5]
        r=specs[k]
        tr,te,kind,view,s,fs=context(arg)
        assert pred[k]==te.UniqueID.tolist()
        assert (int(r['search_seed']),int(r['fold_seed']))==(s,fs)
        assert [i[1]for i in trials[k]]==list(range(32))
        assert min(trials[k])==(float(r['inner_MAPE']),int(r['candidate']),r['parameters'])
        assert list(zip(tr.UniqueID,group_folds(tr,fs)))==folds[part(r)]
        assert all(math.isfinite(i[0]) for i in trials[k])
    print(len(specs),'perturbed fits,',sum(map(len,trials.values())),'candidates,',sum(map(len,pred.values())),'predictions')

def run(mode,workers=1,output=None):
    if not __debug__:raise ValueError('Enable Python assertions')
    if mode in ('train','smoke'):
        from perturbations import compute
        if mode=='smoke':
            with tempfile.TemporaryDirectory() as dr:
                compute(Path(dr),workers,Path(dr)/'intermediate',True)
            return
        dest=Path(output).resolve() if output else None
        if not dest or root.parent in [dest,*dest.parents] or dest in root.parents:
            raise ValueError('Supply a separate output folder')
        compute(dest/'Training',workers,dest.parent.parent/(dest.parent.name+'_perturbation_cache'))
    elif mode=='verify':
        with tempfile.TemporaryDirectory()as temp:
            evaluate(root/'Training',Path(temp))
            compare(root/'Results',Path(temp))
        return
    else:
        dest=root
    evaluate(dest/'Training',dest/'Results')

def evaluate(fit,dest):
    checkfit(fit)
    os.environ['JACKET_RESULTS']=str(dest)
    os.environ['JACKET_FITS']=str(fit)
    for name in programs:
        print(name,flush=True)
        runpy.run_path(str(code/(name+'.py')),run_name='__main__')

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['train','analyze','verify','smoke'])
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--output')
    a=ap.parse_args()
    run(a.mode,a.workers,a.output)
