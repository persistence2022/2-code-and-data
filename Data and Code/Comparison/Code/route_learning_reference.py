import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
import json, hashlib, time, traceback, warnings
from pathlib import Path
import numpy as np, optuna
from optuna.trial import FixedTrial
from threadpoolctl import threadpool_limits
from advanced_python_models import make_model, model_diagnostics
from route_features import features, physical, fit_nnls, predict_nnls

def dump(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')

    def default(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        return str(x)
    tmp.write_text(json.dumps(v, indent=2, ensure_ascii=False, allow_nan=False, default=default), encoding='utf-8')
    tmp.replace(p)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def folds(t, seed, scheme='random'):
    if scheme == 'source':
        return t.SourceGroup.to_numpy(str)
    p = np.random.default_rng(seed).permutation(len(t))
    f = np.empty(len(t), int)
    for k, ix in enumerate(np.array_split(p, 3)):
        f[ix] = k
    return f

def fit(t, kind, view, params, seed):
    if kind == 'MechNNLS':
        return fit_nnls(t)
    x, m, names = features(t, view)
    mu = x.mean(0)
    sd = x.std(0, ddof=1)
    keep = sd > 1e-12
    z = (x[:, keep] - mu[keep]) / sd[keep]
    y = np.log(t.NuTest.to_numpy() / m)
    ym = y.mean()
    ys = y.std(ddof=1)
    if not ys > 1e-12:
        raise ValueError('No response variability')
    est = make_model(kind, FixedTrial(params), int(seed), int(keep.sum()))
    with warnings.catch_warnings(record=True) as w, threadpool_limits(limits=1):
        warnings.simplefilter('always')
        est.fit(z, (y - ym) / ys)
    diag = model_diagnostics(est)
    ww = [{'category': a.category.__name__, 'message': str(a.message)} for a in w] + diag['all_warnings']
    return dict(kind=kind, view=view, params=params, seed=int(seed), mu=mu, sd=sd, keep=keep, ym=ym, ys=ys, names=names, model=est, train_ids=t.UniqueID.tolist(), diagnostics=diag, warnings=ww)

def predict(f, t):
    if f['kind'] == 'MechNNLS':
        return predict_nnls(f, t)
    x, m, _ = features(t, f['view'])
    z = (x[:, f['keep']] - f['mu'][f['keep']]) / f['sd'][f['keep']]
    with threadpool_limits(limits=1):
        v = f['model'].predict(z) * f['ys'] + f['ym']
    out = m * np.exp(v)
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite capacity; no clipping')
    return out

def tune(t, kind, view, seed, ntrials=32, inner='random', fold_seed=None):
    labels = folds(t, seed + 1111 if fold_seed is None else fold_seed, inner)
    records = []
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(8, ntrials), multivariate=False)
    study = optuna.create_study(sampler=sampler, direction='minimize')

    def objective(trial):
        oof = np.zeros(len(t))
        ds = []
        ws = []
        try:
            make_model(kind, trial, seed, features(t, view)[0].shape[1])
            params = dict(trial.params)
            for k, label in enumerate(sorted(set(labels))):
                tr = np.where(labels != label)[0]
                va = np.where(labels == label)[0]
                f = fit(t.iloc[tr], kind, view, params, seed + trial.number * 10007 + k * 97)
                oof[va] = predict(f, t.iloc[va])
                ds.append(dict(fold=str(label), train_count=len(tr), diagnostics=f['diagnostics'], warnings=f['warnings']))
                ws += f['warnings']
            ape = 100 * np.abs(oof / t.NuTest.to_numpy() - 1)
            value = float(np.mean([ape[labels == k].mean() for k in set(labels)])) if inner == 'source' else float(ape.mean())
            if not np.isfinite(value):
                raise FloatingPointError('Nonfinite score')
            r = dict(number=trial.number, params=params, value=value, status='complete', oof_kN=oof, fold_diagnostics=ds, warnings=len(ws))
        except Exception as ex:
            value = 1000000000000.0
            r = dict(number=trial.number, params=dict(trial.params), value=value, status='failed', error=repr(ex), traceback=traceback.format_exc(), fold_diagnostics=ds, warnings=len(ws))
        records.append(r)
        return value
    study.optimize(objective, n_trials=ntrials)
    good = [r for r in records if r['status'] == 'complete']
    if not good:
        raise RuntimeError('Every candidate failed')
    best = min(good, key=lambda r: (r['value'], r['number']))
    final = fit(t, kind, view, best['params'], seed + 999983)
    return (final, best, records, labels)
