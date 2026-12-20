from collections import Counter
import numpy as np

def check_fit(reg, f, meta, tr, te, t, ledger, engine, grouped):
    key = reg['path']
    y = tr.NuTest.to_numpy(float)
    job = reg['job']
    ids = lambda ix: t.iloc[ix].UniqueID.tolist()
    assert len(set(t.UniqueID)) == len(t), key
    assert ids(reg['training_indices']) == tr.UniqueID.tolist() == meta['training_ids'], key
    assert ids(job['test']) == te.UniqueID.tolist(), key
    assert ids(reg['calibration_indices']) == meta.get('calibration_ids', []), key
    assert not (set(reg['training_indices']) & set(reg['calibration_indices'])), key
    assert sorted(reg['training_indices'] + reg['calibration_indices']) == sorted(job['train']), key
    if reg['calibration_indices']:
        perm = np.random.default_rng(job['seed'] + 701).permutation(job['train'])
        n = (len(perm)+3)//4
        assert sorted(perm[:n]) == reg['calibration_indices'], key
        assert sorted(perm[n:]) == reg['training_indices'], key
    assert f['kind'] == key.split('/')[-2].split('_')[0]
    if f['kind']=='MechNNLS':
        assert not ledger, key
        from route_features import fit_nnls
        b = fit_nnls(tr)['coefficients']
        assert np.allclose(b,f['coefficients'],atol=1e-10,rtol=1e-12), key
        return 0.,0
    mode = 'source' if job.get('mode')=='sourceaware' else 'random'
    seed = job['seed'] + 1111
    fold = engine.group_folds(tr,seed) if grouped else engine.folds(tr,seed,mode)
    assert list(fold)==reg['inner_labels']==meta['inner_labels'],key
    assert [v['number'] for v in ledger]==list(range(32)),key
    assert f['seed']==job['seed']+999983+(41000 if f['kind']=='KRR' else 0),key
    assert f['view']==key.split('/')[-2].split('_',1)[1],key
    x,m,_ = engine.features(tr, f['view'])
    z = np.log(y/m)
    for k, value in (('mu',x.mean(0)),('sd',x.std(0,ddof=1)),
                     ('ym',z.mean()),('ys',z.std(ddof=1))):
        assert np.allclose(f[k],value,rtol=1e-10,atol=1e-12),(key,k)
    assert np.array_equal(f['keep'],x.std(0,ddof=1)>1e-12), key
    counts = {str(label):len(y)-n for label,n in Counter(fold).items()}
    if grouped:
        assert len(set(zip(tr.SeriesGroup,fold)))==tr.SeriesGroup.nunique(),key
    scores=[]
    max_change=0.
    flagged=0
    for row in ledger:
        assert row.get('outcome',row.get('status'))=='complete',key
        pred=np.asarray(row['oof_kN'],dtype=float)
        assert pred.shape==y.shape and np.all(np.isfinite(pred)) and (pred>0).all(),key
        errors=100*np.abs(pred/y-1)
        recalculated=np.mean([errors[fold==v].mean() for v in set(fold)]) if mode=='source' else errors.mean()
        change=abs(recalculated-row['value'])
        assert change<=1e-10*max(1.,abs(recalculated)),(key,row['number'],change)
        max_change=max(max_change,change)
        assert {str(a['fold']):a['train_count'] for a in row['fold_diagnostics']}==counts,key
        scores.append((row['value'],row['number']))
        flagged+=int(row.get('warnings',0)>0)
    val,num=min(scores)
    if 'selected_trial' in meta:
        a=meta['selected_trial']
        assert (val,num)==(a['value'],a['number']) and a['params']==f['params'],key
    else:
        assert (val,num)==(meta['inner_MAPE'],meta['selected_number']) and meta['parameters']==f['params'],key
    assert ledger[num]['params']==f['params'],key
    return max_change,flagged
