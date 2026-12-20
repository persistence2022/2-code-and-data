import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
import time, warnings, traceback
import numpy as np
import optuna
from optuna.trial import FixedTrial
from threadpoolctl import threadpool_limits
from advanced_python_models import make_model, model_diagnostics
from route_features import features

def group_folds(t, seed):
    sizes = t.groupby('SeriesGroup', sort=True).size()
    groups = np.random.default_rng(seed).permutation(sizes.index.to_numpy())
    groups = sorted(groups, key=lambda g: -int(sizes[g]))
    counts = np.zeros(3, int)
    assignment = {}
    for g in groups:
        k = int(np.argmin(counts))
        assignment[g] = k
        counts[k] += int(sizes[g])
    labels = np.array([assignment[g] for g in t.SeriesGroup], int)
    assert set(labels) == {0, 1, 2}
    return labels

def prepare(t, view):
    x, offset, names = features(t, view)
    mu = x.mean(0)
    sd = x.std(0, ddof=1)
    keep = sd > 1e-12
    z = (x[:, keep] - mu[keep]) / sd[keep]
    y = np.log(t.NuTest.to_numpy() / offset)
    ym = y.mean()
    ys = y.std(ddof=1)
    if not ys > 1e-12:
        raise ValueError('No response variability')
    return dict(mu=mu, sd=sd, keep=keep, ym=ym, ys=ys, names=names, z=z, y=(y - ym) / ys, train_ids=t.UniqueID.tolist(), view=view)

def prepare_predict(p, t):
    x, offset, _ = features(t, p['view'])
    return ((x[:, p['keep']] - p['mu'][p['keep']]) / p['sd'][p['keep']], offset)

def fit_prepared(p, kind, params, seed):
    est = make_model(kind, FixedTrial(params), int(seed), int(p['keep'].sum()))
    with warnings.catch_warnings(record=True) as w, threadpool_limits(limits=1):
        warnings.simplefilter('always')
        est.fit(p['z'], p['y'])
    diag = model_diagnostics(est)
    ww = [dict(category=a.category.__name__, message=str(a.message)) for a in w] + diag['all_warnings']
    return dict(kind=kind, view=p['view'], params=params, seed=int(seed), **{k: p[k] for k in ['mu', 'sd', 'keep', 'ym', 'ys', 'names', 'train_ids']}, model=est, diagnostics=diag, warnings=ww)

def predict_arrays(f, z, offset):
    with threadpool_limits(limits=1):
        v = f['model'].predict(z) * f['ys'] + f['ym']
    out = offset * np.exp(v)
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite capacity; no clipping')
    return out

def predict(f, t):
    return predict_arrays(f, *prepare_predict(f, t))

def tune(t, kind, view, seed, foldseed, ntrials=32):
    labels = group_folds(t, foldseed)
    records = []
    prepared = []
    for label in sorted(set(labels)):
        tr = np.where(labels != label)[0]
        va = np.where(labels == label)[0]
        assert not set(t.iloc[tr].SeriesGroup) & set(t.iloc[va].SeriesGroup)
        p = prepare(t.iloc[tr], view)
        z, m = prepare_predict(p, t.iloc[va])
        prepared.append((label, tr, va, p, z, m))
    full = prepare(t, view)
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(8, ntrials), multivariate=False))

    def objective(trial):
        oof = np.zeros(len(t))
        ds = []
        ws = []
        try:
            make_model(kind, trial, seed, len(full['names']))
            params = dict(trial.params)
            for k, (label, tr, va, p, z, m) in enumerate(prepared):
                f = fit_prepared(p, kind, params, seed + trial.number * 10007 + k * 97)
                oof[va] = predict_arrays(f, z, m)
                ds.append(dict(fold=int(label), train_count=len(tr), diagnostics=f['diagnostics'], warnings=f['warnings']))
                ws += f['warnings']
            value = float(np.mean(100 * np.abs(oof / t.NuTest.to_numpy() - 1)))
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
    final = fit_prepared(full, kind, best['params'], seed + 999983)
    return (final, best, records, labels)
