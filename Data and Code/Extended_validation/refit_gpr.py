"""Repeat the original GPR protocol under controlled input and cohort changes."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import sys
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import run_validation as rv

sys.path.insert(0,str(rv.DATA / 'Code'))
import learning
from route_features import features

table = pd.read_csv(rv.DATA / 'Data' / 'experimental_database.csv',float_precision='round_trip')
assert table.UniqueID.tolist()==rv.uids
tasks = json.loads((rv.DATA/'Config'/'formal_tasks.json').read_text(encoding='utf-8'))
tasks = [r for r in tasks if r['scheme']=='source']
scenarios = ['full','no_Es',rv.MOH,rv.XIO,'Xiong_1800']
views = ['Raw_N','Membrane6_N']


def without_es(frame, view):
    x, offset, names = features(frame,view)
    j = names.index('log_Es' if view=='Raw_N' else 'log_Es_over_fc')
    return np.delete(x,j,axis=1),offset,names[:j]+names[j+1:]


def train(job):
    scenario,view,task = job
    frame = table.copy()
    if scenario=='Xiong_1800':

        frame.loc[frame.SourceGroup==rv.XIO,'NativeF']=1800.
    learning.features = without_es if scenario=='no_Es' else features
    tr = frame.iloc[task['train']].copy()
    if scenario in [rv.MOH,rv.XIO]:
        tr = tr.loc[tr.SourceGroup!=scenario].copy()
    tr = tr.reset_index(drop=True)
    te = frame.iloc[task['test']].copy()
    assert set(te.SourceGroup)=={task['source']}
    assert not (set(tr.SourceGroup)&set(te.SourceGroup))
    assert scenario not in set(tr.SourceGroup)|set(te.SourceGroup)
    seed = task['seed']
    fit,best,ledger,labels = learning.tune(tr,'GPR',view,seed,seed+1111,32)
    pred = learning.predict(fit,te)
    assert len(ledger)==32 and all(r['status']=='complete' for r in ledger)
    meta = dict(scenario=scenario,view=view,held_out=task['source'],seed=seed,n_train=len(tr))
    info = dict(**meta,selected=best['number'],MAPE=best['value'],
                inner_labels=json.dumps(dict(zip(tr.UniqueID,labels.tolist()))),
                log_theta=json.dumps(fit['diagnostics']['kernel_logtheta']),
                final_warnings=json.dumps(fit['warnings']))
    trials = [dict(**meta,trial=r['number'],MAPE=r['value'],warnings=r['warnings'],**r['params']) for r in ledger]
    return task['test'],pred,info,trials


if __name__=='__main__':
    jobs = [(s,v,t) for s in scenarios for v in views for t in tasks if t['source']!=s]
    info, trials = [],[]
    with ProcessPoolExecutor(max_workers=int(os.getenv('GPR_REFIT_JOBS','4'))) as pool:
        futures = { (s,v,t['source']):pool.submit(train,(s,v,t)) for s,v,t in jobs }
        for s in scenarios:
            for view in views:
                result = np.full_like(rv.y,np.nan)
                for task in tasks:
                    if task['source']==s:
                        continue
                    ids, p, afit, ledger = futures[s,view,task['source']].result()
                    result[ids]=p
                    info.append(afit)
                    trials.extend(ledger)
                if s=='full':
                    saved = {q['UniqueID']:float(q['predicted_kN']) for q in rv.read('Results/formal/predictions.csv')
                             if q['model']=='GPR_'+view and q['scheme']=='source'}
                    print(view,'max difference from archive (kN)',np.max(np.abs(result-[saved[k] for k in rv.uids])),flush=True)
                    for deleted in [rv.MOH,rv.XIO]:
                        rv.add(view+'_mask_'+deleted,result,(deleted,))
                rv.add(view+'_'+s,result,(s,) if s in (rv.MOH,rv.XIO) else ())
                rv.save('gpr_summary',rv.summary)
    rv.save('gpr_models',info)
    rv.save('gpr_search',trials)
    rv.save('gpr_predictions',rv.records)
