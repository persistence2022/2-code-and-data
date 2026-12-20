"""Validate ledgers and re-optimise the three final GPR fits with line-search warnings."""
import refit_gpr as g
import run_validation as rv
import csv
import json
import numpy as np
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor as GP
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel


def read(name):
    with (rv.HERE/(name+'.csv')).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def key(r):
    return r['scenario'],r['view'],r['held_out']


models = read('gpr_models')
ledger = read('gpr_search')
pred = {(r['model'],r['UniqueID']):float(r['predicted_kN']) for r in read('gpr_predictions')}
assert len(models)==106 and len(ledger)==106*32
checks = []
for row in models:
    s,v,held = key(row)
    trial = [r for r in ledger if key(r)==key(row)]
    assert len(trial)==32
    best = min(trial,key=lambda r:float(r['MAPE']))
    assert best['trial']==row['selected']
    df = g.table.copy()
    if s=='Xiong_1800':
        df.loc[df.SourceGroup==rv.XIO,'NativeF']=1800.
    tr = df.loc[~df.SourceGroup.isin([s,held])].copy()
    te = df.loc[df.SourceGroup==held].copy()
    labels = json.loads(row['inner_labels'])
    assert set(labels)==set(tr.UniqueID)
    assert tr.assign(fold=tr.UniqueID.map(labels)).groupby('SeriesGroup').fold.nunique().max()==1
    if 'lbfgs failed' not in row['final_warnings']:
        continue
    g.learning.features = g.without_es if s=='no_Es' else g.features
    p = g.learning.prepare(tr,v)
    z,base = g.learning.prepare_predict(p,te)
    ls = np.ones(p['z'].shape[1]) if best['ard']=='True' else 1.
    if best['kernel']=='rbf':
        kern=RBF(ls,(0.03,100.))
    else:
        kern=Matern(ls,(0.03,100.),nu=1.5 if best['kernel']=='matern32' else 2.5)
    k=ConstantKernel(1.,(1e-3,1e3))*kern+WhiteKernel(.01,(1e-7,1.))
    theta=np.array(json.loads(row['log_theta']))
    def evaluate(x):
        model=GP(kernel=k.clone_with_theta(x),alpha=1e-8,normalize_y=False,optimizer=None)
        model.fit(p['z'],p['y'])
        r=base*np.exp(model.predict(z)*p['ys']+p['ym'])
        return model,r
    m0,f0=evaluate(theta)
    f_saved=np.array([pred[v+'_'+s,i] for i in te.UniqueID])
    assert np.max(np.abs(f0-f_saved))<1e-6
    def obj(x):
        val,grad=m0.log_marginal_likelihood(x,eval_gradient=True)
        return -val,-grad
    res=minimize(obj,theta,jac=True,bounds=k.bounds,method='L-BFGS-B',
                 options=dict(ftol=1e-12,gtol=1e-7,maxls=100,maxiter=2000))
    m1,f1=evaluate(res.x)
    checks.append(dict(scenario=s,view=v,held_out=held,converged=res.success,
                       max_shift_kN=np.max(np.abs(f0-f1)),
                       likelihood_increase=m1.log_marginal_likelihood_value_-m0.log_marginal_likelihood_value_))
print(checks)
assert len(checks)==3
rv.save('gpr_line_search',checks)

