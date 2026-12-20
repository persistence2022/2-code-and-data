import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
import argparse, json, time, sys, platform, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd, joblib
from scipy.optimize import nnls
from route_features import NUM, VIEWS, features, physical, inverse_pi9, fit_nnls, predict_nnls
from route_learning import tune, predict, fit, dump, sha, folds
ROOT = Path(__file__).resolve().parents[1]
FILES = {'Main79': 'all_eligible_raw.csv', 'CFRP68': 'CFRP68_raw.csv', 'NoMohammed52': 'NoMohammed52_raw.csv'}

def config():
    return json.loads((ROOT / 'Config/protocol.json').read_text(encoding='utf-8'))

def load(cohort):
    return pd.read_csv(ROOT / 'Data' / FILES[cohort])

def tasks():
    cfg = config()
    out = []
    for ci, cohort in enumerate(FILES):
        t = load(cohort)
        n = len(t)
        rng = np.random.default_rng(cfg['seed'] + ci * 100000)
        for r in range(cfg['repeats']):
            p = rng.permutation(n)
            nt = math.ceil(n * cfg['test_fraction'])
            te = sorted(p[:nt].tolist())
            tr = sorted(p[nt:].tolist())
            out.append(dict(cohort=cohort, scheme='random', repeat=r + 1, task=f'{cohort}_random_{r + 1:02d}', train=tr, test=te, seed=cfg['seed'] + ci * 100000 + (r + 1) * 997))
        if cohort != 'CFRP68':
            for j, s in enumerate(sorted(t.SourceGroup.unique())):
                out.append(dict(cohort=cohort, scheme='source', repeat=j + 1, task=f'{cohort}_source_{s}', source=s, train=np.where(t.SourceGroup != s)[0].tolist(), test=np.where(t.SourceGroup == s)[0].tolist(), seed=cfg['seed'] + ci * 100000 + 50000 + j * 997))
    return out

def jobs(mode):
    cfg = config()
    out = []
    for task in tasks():
        if mode == 'core' and task['cohort'] != 'NoMohammed52':
            variants = [(k, v) for k in cfg['families'] for v in VIEWS] + [('MechNNLS', 'CSJ')]
        elif mode == 'quality' and task['cohort'] == 'NoMohammed52':
            variants = [(k, v) for k in cfg['families'] for v in ['Raw_N', 'Membrane6_M']]
        elif mode == 'sourceaware' and task['cohort'] == 'Main79' and (task['scheme'] == 'source'):
            variants = [('GPR', v) for v in ['Raw_N', 'Membrane6_M']]
        elif mode == 'uq' and task['cohort'] != 'NoMohammed52':
            variants = [('GPR', v) for v in ['Raw_N', 'Membrane6_M']]
        else:
            continue
        for kind, view in variants:
            out.append(dict(**task, mode=mode, kind=kind, view=view, trials=cfg['trials']))
    if mode == 'full':
        for ci, cohort in enumerate(['Main79', 'CFRP68']):
            for kind in cfg['families']:
                for view in VIEWS:
                    out.append(dict(cohort=cohort, scheme='full', repeat=0, task=f'{cohort}_full', train=list(range(len(load(cohort)))), test=[], seed=cfg['seed'] + ci * 100000 + 90000, mode=mode, kind=kind, view=view, trials=cfg['trials']))
    return out
