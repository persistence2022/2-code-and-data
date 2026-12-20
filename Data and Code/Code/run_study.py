import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import sys,json,argparse,importlib,subprocess,hashlib,itertools,math,tempfile,shutil,csv
import numpy as np
import pandas as pd
import joblib
from selection_checks import check_fit
ROOT=Path(__file__).resolve().parents[1]
MODULES=['learning','route_learning','route_features','route_learning_reference','advanced_python_models']

def registered_paths(result):
    registry=json.loads((ROOT/'Config/model_registry.json').read_text(encoding='utf8'))
    return sorted(ROOT/r['path'] for r in registry if (ROOT/r['path']).is_relative_to(result))

def load_learning(base,hierarchical):
    for name in MODULES:sys.modules.pop(name,None)
    if str(base/'Code') in sys.path:sys.path.remove(str(base/'Code'))
    sys.path.insert(0,str(base/'Code'))
    return importlib.import_module('learning' if hierarchical else 'route_learning')

def read(p,expanded=False):
    return pd.read_csv(p,float_precision='round_trip' if expanded else None)

def model_sets(stage):
    c=ROOT/'Comparison';e=ROOT/'Expanded_database'
    if stage=='comparison':
        return [(c,c/'Results/formal',True,False),(c/'Baseline',c/'Baseline/Results',False,False),(c/'Baseline/Extensions/membrane_reference',c/'Baseline/Extensions/membrane_reference/Results',False,False),(c/'Baseline/Extensions/pi7_intervals',c/'Baseline/Extensions/pi7_intervals/Results',False,False)]
    if stage=='expanded':return [(e,e/'Results/formal',True,True)]
    if stage=='source_composition':return [(e,e/'Results/source_addition',True,True)]
    return []

def model_context(base,path,hierarchical,expanded):
    if not (path.parent/'selection.json').exists():
        registry=json.loads((ROOT/'Config/model_registry.json').read_text(encoding='utf8'))
        row=next(r for r in registry if r['path']==path.relative_to(ROOT).as_posix())
        t=read(ROOT/row['data'],expanded);j=row['job']
        tr=t.iloc[row['training_indices']].copy();te=t.iloc[j['test']].copy()
        meta=dict(job=j,training_ids=tr.UniqueID.tolist(),test_ids=te.UniqueID.tolist(),inner_labels=row['inner_labels'])
        if row.get('calibration_indices'):
            meta['calibration_ids']=t.iloc[row['calibration_indices']].UniqueID.tolist()
        return meta,j,t,tr,te
    meta=json.loads((path.parent/'selection.json').read_text(encoding='utf8'))
    if expanded:
        fname='source_addition_tasks.json' if 'source_addition' in path.parts else 'formal_tasks.json'
        tasks=json.loads((base/'Config'/fname).read_text(encoding='utf8'))
        j=next(x for x in tasks if x['task']==path.parent.parent.name)
        t=read(base/'Data/experimental_database.csv',True)
        train=t.iloc[j['train']].copy();test=t.iloc[j['test']].copy()
    else:
        j=meta['job']
        name='main79.csv' if hierarchical else {'Main79':'all_eligible_raw.csv','CFRP68':'CFRP68_raw.csv','NoMohammed52':'NoMohammed52_raw.csv'}[j['cohort']]
        t=read(base/'Data'/name)
        train=t.set_index('UniqueID').loc[meta['training_ids']].reset_index()
        test=t.set_index('UniqueID').loc[meta['test_ids']].reset_index()
    return meta,j,t,train,test

def verify(stage):
    sys.path.insert(0,str(ROOT/'Expanded_database/Analysis'))
    from kernel_reconstruction import independent_prediction
    registry = {r['path']:r for r in json.loads((ROOT/'Config/model_registry.json').read_text(encoding='utf8'))}
    score_difference=0.;flagged=0
    total=0;held=0;fresh=0;max_native=0.;max_kernel=0.;cal_count=0;trialcount=0
    for base,result,hierarchical,expanded in model_sets(stage):
        engine=load_learning(base,hierarchical)
        for path in registered_paths(result):
            f=joblib.load(path);meta,j,t,tr,te=model_context(base,path,hierarchical,expanded)
            assert not set(tr.UniqueID)&set(te.UniqueID),str(path)
            if f.get('train_ids') is not None:assert f['train_ids']==tr.UniqueID.tolist(),str(path)
            if j['scheme'] in ['source','source_addition']:assert not set(tr.SourceGroup)&set(te.SourceGroup)
            if j['scheme']=='series':assert not set(tr.SeriesGroup)&set(te.SeriesGroup)
            q=te if len(te) else tr
            p=engine.predict(f,q)
            assert np.isfinite(p).all() and (p>0).all(),str(path)
            if len(te):
                saved=read(path.parent/'predictions.csv',expanded)
                assert saved.UniqueID.tolist()==te.UniqueID.tolist(),str(path)
                err=float(np.max(abs(p-saved.predicted_kN)))
                assert err<1e-5,(str(path),err)
                max_native=max(max_native,err);held+=len(te)
            if f.get('kind') in ['GPR','KRR'] and f.get('view') in ['Raw_N','Membrane6_N']:
                ip,detail,_,_=independent_prediction(f,tr,q)
                err=float(np.max(abs(ip-p)));assert err<1e-4,(str(path),err)
                assert detail['keep_equal'];assert detail['training_features_max_error']<1e-10
                max_kernel=max(max_kernel,err);fresh+=1
            if 'calibration_ids' in meta:
                ids=meta['calibration_ids'];assert not set(ids)&set(tr.UniqueID);assert not set(ids)&set(te.UniqueID)
                cal=t.set_index('UniqueID').loc[ids].reset_index();scores=abs(np.log(cal.NuTest.to_numpy()/engine.predict(f,cal)))
                assert np.allclose(scores,meta['calibration_scores'],rtol=0,atol=1e-10)
                intervals=read(path.parent/'intervals.csv')
                for alpha,rows in intervals.groupby('alpha'):
                    rank=math.ceil((len(cal)+1)*(1-alpha))
                    radius=np.sort(scores)[rank-1] if rank<=len(cal) else np.inf
                    pp=p[:len(rows)];low=pp*np.exp(-radius);high=pp*np.exp(radius)
                    assert np.allclose(low,rows.lower_kN,rtol=1e-10,atol=1e-8)
                    assert np.allclose(high,rows.upper_kN,rtol=1e-10,atol=1e-8)
                cal_count+=1
            ledger=json.loads((path.parent/'trials.json').read_text(encoding='utf8')) if (path.parent/'trials.json').exists() else []
            row=registry[path.relative_to(ROOT).as_posix()]
            delta,w=check_fit(row,f,meta,tr,te,t,ledger,engine,hierarchical)
            score_difference=max(score_difference,delta);flagged+=w
            trialcount+=len(ledger);total+=1
        print(json.dumps(dict(module=str(base.relative_to(ROOT)),models_checked=total,held_out_predictions=held)),flush=True)
    out=dict(stage=stage,models=total,held_out_predictions=held,independent_kernel_solves=fresh,calibrated_models=cal_count,candidate_evaluations=trialcount,max_inner_score_difference=score_difference,candidates_with_warnings=flagged,max_prediction_difference_kN=max_native,max_independent_difference_kN=max_kernel)
    print(json.dumps(out),flush=True)
    return out

def smoke():
    base=ROOT/'Expanded_database';engine=load_learning(base,True);t=read(base/'Data/experimental_database.csv',True)
    tr=t[t.SourceGroup!='Che'];te=t[t.SourceGroup=='Che']
    for kind in ['GPR','KRR']:
        for view in ['Raw_N','Membrane6_N']:
            f,best,ledger,labels=engine.tune(tr,kind,view,202660103+(0 if kind=='GPR' else 41000),202661214,2)
            p=engine.predict(f,te);assert np.isfinite(p).all()
            assert all(tr.groupby('SeriesGroup').apply(lambda g: len(set(labels[tr.index.get_indexer(g.index)])),include_groups=False)==1)
            print(json.dumps(dict(model=kind+'_'+view,training_records=len(tr),test_records=len(te),candidate_evaluations=len(ledger),inner_MAPE=best['value'])),flush=True)

def script(path):
    subprocess.run([sys.executable,'-B','-X','utf8',str(path)],cwd=str(path.parent),check=True)

def same_value(expected,actual,label):
    if isinstance(expected,dict):
        assert isinstance(actual,dict) and set(expected)==set(actual),label
        for key in expected:same_value(expected[key],actual[key],label+':'+key)
    elif isinstance(expected,list):
        assert isinstance(actual,list) and len(expected)==len(actual),label
        for i,(a,b) in enumerate(zip(expected,actual)):same_value(a,b,label+':'+str(i))
    else:
        try:
            a=float(expected);b=float(actual)
        except (TypeError,ValueError):
            assert expected==actual,(label,expected,actual)
            return
        if math.isnan(a):assert math.isnan(b),(label,expected,actual)
        else:assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-7),(label,expected,actual)

def check_extension_inputs(module):
    extension=ROOT/module
    original=read(ROOT/'Expanded_database/Data/experimental_database.csv',True).set_index('UniqueID')
    data_name='experimental_inputs.csv' if module=='Classical_Benchmarks' else 'experimental_database.csv'
    copied=read(extension/'Data'/data_name,True).set_index('UniqueID')
    assert original.index.is_unique and copied.index.is_unique and set(original.index)==set(copied.index)
    columns=['D','ts','L','Tf','fy','NativeFC','NativeF','Ef','Es','NuTest']
    assert np.array_equal(original[columns].sort_index().to_numpy(),copied[columns].sort_index().to_numpy())
    for col in ['SourceGroup','FRPType']:
        assert original[col].sort_index().equals(copied[col].sort_index())
    parent=read(ROOT/'Expanded_database/Results/formal/predictions.csv',True)
    parent=parent[parent.scheme=='source'].set_index(['model','UniqueID']).sort_index()
    prediction_name='source_heldout_predictions.csv' if module=='Classical_Benchmarks' else 'source_and_series_predictions.csv'
    child=read(extension/'Data'/prediction_name,True)
    child=child[child.scheme=='source'].set_index(['model','UniqueID']).sort_index()
    assert parent.index.is_unique and child.index.is_unique and parent.index.equals(child.index)
    for col in ['NuTest','predicted_kN']:
        assert np.array_equal(parent[col].to_numpy(),child[col].to_numpy()),col
    for col in ['SourceGroup','task','scheme']:
        assert parent[col].equals(child[col]),col
    if module=='Engineering_Assessment':
        for first,second in [('classical_capacity_predictions.csv','Results/capacity_predictions.csv'),
                             ('classical_formula_eligibility.csv','Data/formula_eligibility.csv')]:
            assert (extension/'Data'/first).read_bytes()==(ROOT/'Classical_Benchmarks'/second).read_bytes(),first
        registry={r['path']:r for r in json.loads((ROOT/'Config/model_registry.json').read_text(encoding='utf-8'))}
        membership=json.loads((extension/'Data/source_training_membership.json').read_text(encoding='utf-8'))
        assert len(membership)==44
        for r in membership:
            p=registry[r['path']]
            assert r['training_indices']==p['training_indices'] and r['job']['test']==p['job']['test'],r['path']

def verify_classical():
    check_extension_inputs('Classical_Benchmarks')
    module=ROOT/'Classical_Benchmarks'
    checked_files=0;checked_rows=0
    with tempfile.TemporaryDirectory(prefix='frp_classical_check_') as folder:
        regenerated=Path(folder)/'Results'
        subprocess.run([sys.executable,'-B','-X','utf8',str(module/'Code/classical_analysis.py'),
                        '--output',str(regenerated)],check=True)
        produced={p.name for p in regenerated.iterdir() if p.is_file()}
        supplied={p.name for p in (module/'Results').iterdir() if p.is_file()}
        assert produced==supplied,('Classical result files',produced^supplied)
        for name in sorted(produced):
            a=module/'Results'/name;b=regenerated/name
            if a.suffix=='.csv':
                with a.open(encoding='utf-8-sig',newline='') as f:
                    expected=list(csv.DictReader(f))
                with b.open(encoding='utf-8-sig',newline='') as f:
                    actual=list(csv.DictReader(f))
                same_value(expected,actual,name);checked_rows+=len(expected)
            elif a.suffix=='.json':
                same_value(json.loads(a.read_text(encoding='utf-8-sig')),json.loads(b.read_text(encoding='utf-8-sig')),name)
            else:assert a.read_bytes()==b.read_bytes(),name
            checked_files+=1
    out=dict(stage='classical',scientific_files=checked_files,scientific_csv_rows=checked_rows,
             observations=115,held_out_predictions=460,model_refits=0)
    print(json.dumps(out),flush=True)
    return out

def verify_frozen():
    entry = ROOT/'Frozen_transfer/Code/predict_frozen.py'
    supplied = ROOT/'Frozen_transfer/Results'
    with tempfile.TemporaryDirectory(prefix='frp_transfer_') as name:
        tmp = Path(name)
        subprocess.run([sys.executable, '-B', '-X', 'utf8', str(entry), name], check=True)
        files = sorted(t.name for t in tmp.glob('*.csv'))
        assert files == sorted(t.name for t in supplied.glob('*.csv')) and len(files) == 11
        for file in files:
            pd.testing.assert_frame_equal(read(tmp/file, True), read(supplied/file, True),
                                          check_exact=False, rtol=1e-11, atol=1e-7)
        print(json.dumps(dict(stage='frozen', tables=len(files), fits=4)), flush=True)

def continuous(action):
    subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/'Code/continuous_demand.py'),action],check=True)

def verify_comparison_tables():
    base=ROOT/'Comparison'
    script(base/'Reference_Diagnostics/Baselines/Code/validate_native_baselines.py')
    reference_limits('verify')
    source=base/'Strengthening_Robustness'
    with tempfile.TemporaryDirectory(prefix='frp_groups_') as tmp:
        dest=Path(tmp)/'gains'
        shutil.copytree(source,dest)
        script(dest/'Code/validate_gain_robustness.py')

def reference_limits(action):
    subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/'Comparison/Theory/reference_bounds.py'),action],check=True)

def solver(action):
    subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/'Code/solver_sensitivity.py'),action],check=True)
    script(ROOT/'Code/check_jacket_rules.py')

def engineering(action):
    if action=='analyze' and not (ROOT/'Classical_Benchmarks/Results/capacity_predictions.csv').exists():
        analyze('classical')
    check_extension_inputs('Engineering_Assessment')
    stage={'verify':'verify','analyze':'analysis','figures':'figures'}[action]
    entry=ROOT/'Engineering_Assessment/Code/run_engineering_assessment.py'
    assert entry.exists(),str(entry)
    subprocess.run([sys.executable,'-B','-X','utf8',str(entry),'--stage',stage],check=True)

def information(action):
    entry=ROOT/'Information_Assessment/Code/run_information_assessment.py'
    subprocess.run([sys.executable,'-B','-X','utf8',str(entry),'--stage',
                    {'verify':'verify','analyze':'analysis','figures':'figures','smoke':'smoke'}[action]],check=True)


def analyze(stage):
    if stage=='comparison':
        base=ROOT/'Comparison'
        for p in [base/'Baseline/Code/matlab/baselines/run_published_baselines.py',base/'Baseline/Code/analyze_route.py',base/'Baseline/Extensions/membrane_reference/Code/analyze_extension.py',base/'Baseline/Extensions/pi7_intervals/Code/analyze_intervals.py',base/'Code/analyze_comparison.py',base/'Theory/analyze_reference_support.py']:
            script(p)
        reference_limits('analyze')
    elif stage=='expanded':
        base=ROOT/'Expanded_database/Analysis'
        for p in ['analyze_expanded_learning.py','expanded_fixed_prediction_uncertainty.py','source_input_sensitivity.py']:script(base/p)
    elif stage=='source_composition':script(ROOT/'Expanded_database/Analysis/analyze_source_addition.py')
    elif stage=='frozen':script(ROOT/'Frozen_transfer/Code/predict_frozen.py')
    elif stage=='classical':
        check_extension_inputs('Classical_Benchmarks')
        script(ROOT/'Classical_Benchmarks/Code/classical_analysis.py')
    elif stage=='engineering':engineering('analyze')
    elif stage=='information':information('analyze')
    elif stage=='figures':
        for p in ['plot_expanded_learning.py','plot_source_addition.py']:script(ROOT/'Expanded_database/Analysis'/p)
        script(ROOT/'Frozen_transfer/Code/plot_frozen_external.py')
        script(ROOT/'Classical_Benchmarks/Code/plot_classical_comparison.py')
        engineering('figures')
        information('figures')
        source=ROOT.parent/'Figures'
        if source.exists():subprocess.run([sys.executable,'-B',str(ROOT/'Code/export_editable_figures.py'),'--source',str(source),'--output',str(ROOT/'Figures')],check=True)
        script(ROOT/'Code/plot_continuous.py')

def clean_json(x):
    if isinstance(x,dict):return {('outcome' if k=='status' else k):clean_json(v) for k,v in x.items() if k not in ['elapsed_seconds','seconds']}
    if isinstance(x,list):return [clean_json(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x

def fit_one(payload):

    from refit_outputs import contract_for
    base,hierarchical,expanded,row,output=payload
    engine=load_learning(base,hierarchical)
    path=ROOT/row['path'];j=row['job']
    t=read(ROOT/row['data'],expanded)
    tr=t.iloc[row['training_indices']].copy()
    te=t.iloc[j['test']].copy()
    meta=dict(inner_labels=row['inner_labels'])
    if row['calibration_indices']:
        meta['calibration_ids']=t.iloc[row['calibration_indices']].UniqueID.tolist()
    if set(tr.UniqueID) & set(te.UniqueID):
        raise ValueError('Overlapping training and evaluation data')
    if j['scheme'] in ('source','source_addition'):
        assert set(tr.SourceGroup).isdisjoint(te.SourceGroup)
    if j['scheme']=='series':assert set(tr.SeriesGroup).isdisjoint(te.SeriesGroup)
    kind,view=(path.parent.name.split('_',1));seed=j['seed']+(0 if kind=='GPR' else 41000)
    dest=output/path.parent.relative_to(ROOT)
    contract=contract_for(ROOT,base,j,tr,te,t,meta)
    if (dest/'input_contract.json').exists():
        saved=json.loads((dest/'input_contract.json').read_text(encoding='utf8'))
        assert saved['definition']==contract
        for name,digest in saved['files'].items():assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==digest
        return 'Reused hash-matched estimator: '+str(dest.relative_to(output))
    if kind=='MechNNLS':
        from route_features import fit_nnls
        f=fit_nnls(tr);best={'params':dict(zip(['C','S','J'],f['coefficients'])),'value':None};ledger=[];labels=[]
    elif hierarchical:f,best,ledger,labels=engine.tune(tr,kind,view,seed,j['seed']+1111,32)
    else:f,best,ledger,labels=engine.tune(tr,kind,view,seed,32,'source' if j.get('mode')=='sourceaware' else 'random',j['seed']+1111)
    if len(labels):assert list(labels)==meta['inner_labels']
    dest.mkdir(parents=True,exist_ok=True)
    joblib.dump(f,dest/'model.joblib',compress=3)
    if kind=='MechNNLS' and j['scheme']=='full':
        (dest/'coefficients.json').write_text(json.dumps(clean_json(f),indent=2),encoding='utf8')
    selected=dict(job=j,training_ids=tr.UniqueID.tolist(),test_ids=te.UniqueID.tolist(),inner_labels=labels,selected_trial=best,selected_warnings=f.get('warnings',[]))
    (dest/'selection.json').write_text(json.dumps(clean_json(selected),indent=2),encoding='utf8')
    (dest/'trials.json').write_text(json.dumps(clean_json(ledger),indent=2),encoding='utf8')
    pred=engine.predict(f,te) if len(te) else np.array([])
    if expanded:
        q=te[['UniqueID','SourceGroup','Campaign','SeriesGroup','FRPType','Cohort','NuTest']].copy()
        q['predicted_kN']=pred;q['model']=kind+'_'+view;q['task']=j['task'];q['scheme']=j['scheme']
        q['APE_percent']=100*abs(q.predicted_kN/q.NuTest-1);q['signed_error_kN']=q.predicted_kN-q.NuTest
        if 'mask' in j:q['mask']=j['mask']
    else:
        q=te[['UniqueID','SourceGroup','SeriesGroup','FRPType']].copy();q['observed_kN']=te.NuTest;q['predicted_kN']=pred
        q['task']=j['task'];q['scheme']=j['scheme'];q['repeat']=j.get('repeat',0);q['model']=kind+'_'+view
        q['APE_percent']=100*abs(q.predicted_kN/q.observed_kN-1);q['signed_percent']=100*(q.predicted_kN/q.observed_kN-1)
        if hierarchical:
            q['train_n']=len(tr);q['test_n']=len(te);q['training_series']=tr.SeriesGroup.nunique();q['test_series']=te.SeriesGroup.nunique()
            q['series_seen']=te.SeriesGroup.isin(tr.SeriesGroup);q['source_seen']=te.SourceGroup.isin(tr.SourceGroup);q['material_seen']=te.FRPType.isin(tr.FRPType)
        else:q['mode']=j.get('mode','full');q['cohort']=j['cohort']
    if not expanded:
        cols=['task','scheme','repeat','model','UniqueID','SourceGroup','SeriesGroup','FRPType','observed_kN','predicted_kN','APE_percent','signed_percent']
        if hierarchical:cols+=['train_n','test_n','training_series','test_series','series_seen','source_seen','material_seen']
        else:cols.insert(1,'cohort');cols.insert(4,'mode')
        q=q[cols]
    q.to_csv(dest/'predictions.csv',index=False)
    if 'calibration_ids' in meta:
        cal=t.set_index('UniqueID').loc[meta['calibration_ids']].reset_index();scores=abs(np.log(cal.NuTest.to_numpy()/engine.predict(f,cal)));rows=[]
        for alpha in [.2,.1,.05]:
            rank=math.ceil((len(cal)+1)*(1-alpha));rad=np.sort(scores)[rank-1] if rank<=len(cal) else np.inf
            for row in q.to_dict('records'):
                lo=row['predicted_kN']*np.exp(-rad);hi=row['predicted_kN']*np.exp(rad)
                rows.append(dict(**row,alpha=alpha,calibration_n=len(cal),rank=rank,log_radius=rad,unbounded=bool(np.isinf(rad)),lower_kN=lo,upper_kN=hi,covered=lo<=row['observed_kN']<=hi,below_lower=row['observed_kN']<lo,above_upper=row['observed_kN']>hi,relative_width=(hi-lo)/row['predicted_kN']))
        pd.DataFrame(rows).to_csv(dest/'intervals.csv',index=False)
        selected.update(calibration_ids=meta['calibration_ids'],calibration_scores=scores)
        (dest/'selection.json').write_text(json.dumps(clean_json(selected),indent=2),encoding='utf8')
    (dest/'input_contract.json').write_text(json.dumps(dict(definition=contract,files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir() if p.is_file() and p.name!='input_contract.json'}),indent=2),encoding='utf8')
    return 'Fitted '+str(dest.relative_to(output))

def train(stage,output,task=None,workers=1):
    if output is None:raise ValueError('Specify --output for newly fitted models')
    output=Path(output).resolve()
    from refit_outputs import prepare_destination, contract_for, assemble
    if output==ROOT or output.is_relative_to(ROOT) or ROOT.is_relative_to(output):
        raise ValueError('Choose a fitting directory separate from the supplied package.')
    if task and not any(p.parent.parent.name==task for _,result,_,_ in model_sets(stage) for p in registered_paths(result)):
        raise ValueError('Unknown fitting task for this stage: '+task)
    prepare_destination(ROOT,output)
    if workers<1:raise ValueError('Choose one or more workers.')
    index=json.loads((ROOT/'Config/model_registry.json').read_text(encoding='utf8'))
    blocks=model_sets(stage)
    jobs=[]
    for base,result,hierarchical,expanded in blocks:
        for row in index:
            path=ROOT/row['path']
            if not path.is_relative_to(result):continue
            if task and path.parent.parent.name!=task:continue
            jobs.append((base,hierarchical,expanded,row,output))
    if workers==1:
        for job in jobs: print(fit_one(job),flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures=[executor.submit(fit_one,job) for job in jobs]
            try:
                for future in as_completed(futures):print(future.result(),flush=True)
            except Exception:
                for f in futures:f.cancel()
                raise
    for base,result,hierarchical,expanded in blocks:
        assemble(ROOT,output,registered_paths(result),expanded)

def decisions(mode,output=None,workers=1):
    p=ROOT/'Decision_study/Code/decision_entry.py'
    cmd=[sys.executable,'-B','-X','utf8',str(p),mode,'--workers',str(workers)]
    if mode=='train':
        if not output:raise ValueError('Choose a separate output directory.')
        target=Path(output).resolve()
        if target==ROOT or target.is_relative_to(ROOT) or ROOT.is_relative_to(target):
            raise ValueError('Select a new directory outside the study materials.')
        cmd.extend(['--output',str(target/'Decision_study')])
    subprocess.run(cmd,cwd=str(p.parent),check=True)

def main():
    if not __debug__:
        raise ValueError('Run with Python assertions enabled.')
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['comparison','frozen','expanded','source_composition','classical','engineering','information','continuous','decisions','sensitivity','figures','all'],default='all');ap.add_argument('--mode',choices=['verify','analyze','smoke','train'],default='verify');ap.add_argument('--output');ap.add_argument('--task');ap.add_argument('--workers',type=int,default=1);a=ap.parse_args()
    if a.stage in ('all','expanded') and a.mode in ('verify','analyze','train'):
        script(ROOT/'Code/check_observations.py')
    if a.stage=='decisions':
        if a.task:raise ValueError('The perturbation design runs as a single block.')
        decisions(a.mode,a.output,a.workers);return
    if a.stage=='sensitivity':
        if a.mode not in ('analyze','verify'):raise ValueError('Choose analyze or verify.')
        solver(a.mode);return
    if a.mode=='smoke':
        if a.stage=='classical':script(ROOT/'Classical_Benchmarks/Code/test_classical_analysis.py')
        elif a.stage=='engineering':engineering('verify')
        elif a.stage=='information':information('smoke')
        elif a.stage=='continuous':continuous('smoke')
        else:smoke()
        return
    stages=['comparison','frozen','expanded','source_composition','classical','engineering','information','continuous','decisions'] if a.stage=='all' else [a.stage]
    if a.mode=='train':
        if a.task and a.stage=='all':raise ValueError('Select one fitting stage for a single task.')
        if a.stage in ['classical','engineering','information','continuous','frozen','figures']:
            raise ValueError('This stage evaluates fixed predictions and has no model training action')
        stages=[s for s in stages if s in ['comparison','expanded','source_composition','decisions']]
    if a.mode in ('analyze','verify') and a.stage in ('comparison','source_composition','expanded','all'):
        for section in stages:
            for _,folder,_,_ in model_sets(section):
                if not all(p.exists() for p in registered_paths(folder)):
                    raise ValueError('The selected fitting block is incomplete: '+str(folder))
    if a.stage=='all' and a.mode in ('analyze','verify'):stages.append('sensitivity')
    if a.stage=='all' and a.mode=='analyze':stages.append('figures')
    for stage in stages:
        if stage=='decisions':decisions(a.mode,a.output,a.workers)
        elif a.mode=='train':train(stage,a.output,a.task,a.workers)
        elif a.mode=='verify' and stage=='classical':verify_classical()
        elif a.mode=='verify' and stage=='engineering':engineering('verify')
        elif a.mode=='verify' and stage=='information':information('verify')
        elif a.mode=='verify' and stage=='frozen':verify_frozen()
        elif stage=='sensitivity':solver(a.mode)
        elif stage=='continuous':continuous(a.mode)
        elif a.mode=='verify' and stage not in ['frozen','figures']:
            verify(stage)
            if stage=='comparison':verify_comparison_tables()
        else:analyze(stage)

if __name__=='__main__':main()
