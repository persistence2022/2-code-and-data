from pathlib import Path
import json
import shutil
import hashlib
import pandas as pd

def prepare_destination(root, output):
    cfg='Config/model_registry.json'
    if output.exists() and any(output.iterdir()):
        if not (output/'Code/run_study.py').is_file() or not (output/cfg).is_file():
            raise ValueError('Select an empty directory or resume a corresponding fitted tree.')
        for rel in (cfg,'Code/run_study.py','Code/refit_outputs.py','requirements-lock.txt','Decision_study/Config/design.json',*[p.relative_to(root) for p in sorted((root/'Decision_study/Code').glob('*.py'))]):
            if (output/rel).read_bytes()!=(root/rel).read_bytes():
                raise ValueError('Training definitions have changed. Use an empty directory.')
        return
    registry=json.loads((root/cfg).read_text(encoding='utf8'))
    per_fit={root/Path(x['path']).parent for x in registry}
    summaries={p.parents[1] for p in per_fit}
    def skip(folder,items):
        path=Path(folder)
        ignored={'__pycache__','model.joblib','trials.json','selection.json',
                 'input_contract.json','model_cards.csv'}
        if path==root/'Decision_study':ignored.update(['Training','Results'])
        if path in per_fit or path in summaries:
            ignored.update(['predictions.csv','intervals.csv','coefficients.json'])
        return ignored
    shutil.copytree(root,output,ignore=skip,dirs_exist_ok=True)

def contract_for(root,base,job,tr,te,t,meta):
    names=['UniqueID','SeriesGroup','SourceGroup','FRPType','D','ts','L','Tf','fy','NativeFC','NativeF','Ef','Es','NuTest']
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    def digest(df):
        return hashlib.sha256(df[names].to_csv(index=False,float_format='%.17g',lineterminator='\n').encode()).hexdigest()
    return dict(job=job,training=digest(tr),test=digest(te),all_inputs=digest(t),
                training_ids=tr.UniqueID.tolist(),inner_labels=meta['inner_labels'],
                calibration=meta.get('calibration_ids',[]),
                code={p.relative_to(root).as_posix():sha(p) for p in
                      [*sorted((base/'Code').glob('*.py')),root/'Code/run_study.py',
                       root/'Code/refit_outputs.py',root/'requirements-lock.txt']})

def assemble(root,output,paths,expanded):
    for folder in sorted({p.parents[2] for p in paths}):
        jobs=[p.parent for p in paths if p.parents[2]==folder]
        dest=output/folder.relative_to(root)
        if not all((output/p.relative_to(root)/'input_contract.json').is_file() for p in jobs):
            continue
        for name in ('predictions.csv','intervals.csv','model_cards.csv'):
            if not (folder/name).is_file():
                continue
            template=pd.read_csv(folder/name,float_precision='round_trip')
            frames=[]
            for p in jobs:
                q=output/p.relative_to(root)
                if name=='model_cards.csv':
                    m=json.loads((q/'selection.json').read_text(encoding='utf8'))
                    j=m['job']; b=m['selected_trial']
                    frames.append(pd.DataFrame([dict(task=j['task'],model=p.name,scheme=j['scheme'],
                        cohort=j.get('cohort'),selected_inner_MAPE=b['value'],trial=b.get('number'),
                        parameters=json.dumps(b['params']),selected_warning_count=len(m['selected_warnings']))]))
                elif (q/name).is_file():
                    a=pd.read_csv(q/name,float_precision='round_trip' if expanded else None)
                    if len(a):frames.append(a)
            assembled=pd.concat(frames,ignore_index=True)[template.columns]
            if name=='model_cards.csv' and folder.name=='full':

                assembled=assembled[assembled.model!='MechNNLS_CSJ']
            keys=[c for c in ('task','model','UniqueID','alpha') if c in template]
            assert len(assembled)==len(template), (folder,name)
            assert not template.duplicated(keys).any() and not assembled.duplicated(keys).any()

            assembled=template[keys].merge(assembled,on=keys,how='left',validate='one_to_one',indicator=True)
            assert assembled['_merge'].eq('both').all()
            assembled[template.columns].to_csv(dest/name,index=False)
