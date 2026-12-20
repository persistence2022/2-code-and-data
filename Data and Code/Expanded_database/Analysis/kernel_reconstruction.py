import os
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_k] = '1'
from pathlib import Path
import sys, json, hashlib, platform, collections, csv, importlib.metadata
import numpy as np
import pandas as pd
import joblib
ROOT = Path(__file__).resolve().parents[2]
R = ROOT / 'Expanded_database'
sys.path.insert(0, str(R / 'Code'))
NUM = ['D', 'ts', 'L', 'Tf', 'fy', 'NativeFC', 'NativeF', 'Ef', 'Es']
NUMOUT = NUM + ['NuTest']
checks = []

def check(name, condition, detail=None):
    row = {'name': name, 'pass': bool(condition)}
    if detail is not None:
        row['detail'] = detail
    checks.append(row)
    if not condition:
        print('FAIL', name, detail, flush=True)

def hashfile(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def loadjson(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def maxerr(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) if np.size(a) else 0.0

def coordinates(table, view):
    a = table[NUM].to_numpy(dtype=float)
    D, ts, L, Tf, fy, fc, ff, Ef, Es = a.T
    flags = np.array([[int(s == 'GFRP'), int(s == 'BFRP')] for s in table.FRPType], float)
    if view == 'Raw_N':
        x = np.log(a)
        off = np.ones(len(a))
    elif view == 'Membrane6_N':
        x = np.log(np.stack([ts / D, L / D, fy / fc, Es / fc, Tf * ff / (D * fc), Tf * Ef / (D * fc)], axis=1))
        off = D * D * fc / 1000.0
    else:
        raise ValueError(view)
    return (np.concatenate([x, flags], axis=1), off)

def covariance(x, y, est, kind, training=False):
    delta = x[:, None, :] - y[None, :, :]
    if kind == 'KRR':
        if est.kernel == 'rbf':
            out = np.exp(-float(est.gamma) * np.sum(delta ** 2, axis=2))
        elif est.kernel == 'laplacian':
            out = np.exp(-float(est.gamma) * np.sum(abs(delta), axis=2))
        else:
            raise ValueError(est.kernel)
        if training:
            out = out + float(est.alpha) * np.eye(len(x))
    else:
        kernel = est.kernel_
        assert type(kernel).__name__ == 'Sum' and type(kernel.k1).__name__ == 'Product'
        constant = float(kernel.k1.k1.constant_value)
        base = kernel.k1.k2
        scaled = delta / np.asarray(base.length_scale)
        r2 = np.maximum(0, np.sum(scaled ** 2, axis=2))
        if type(base).__name__ == 'RBF':
            v = np.exp(-r2 / 2)
        elif type(base).__name__ == 'Matern':
            r = np.sqrt(r2)
            if base.nu == 1.5:
                v = (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)
            elif base.nu == 2.5:
                v = (1 + np.sqrt(5) * r + 5 / 3 * r2) * np.exp(-np.sqrt(5) * r)
            else:
                raise ValueError(base.nu)
        else:
            raise ValueError(type(base))
        out = constant * v
        if training:
            out = out + (float(kernel.k2.noise_level) + float(est.alpha)) * np.eye(len(x))
    return out

def independent_prediction(f, train, test):
    x, offset = coordinates(train, f['view'])
    u, off = coordinates(test, f['view'])
    mu = x.mean(axis=0)
    sd = x.std(axis=0, ddof=1)
    keep = sd > 1e-12
    z = (x[:, keep] - mu[keep]) / sd[keep]
    zz = (u[:, keep] - mu[keep]) / sd[keep]
    logy = np.log(train.NuTest.to_numpy() / offset)
    ym = logy.mean()
    ys = logy.std(ddof=1)
    y = (logy - ym) / ys
    est = f['model'].estimator
    kmat = covariance(z, z, est, f['kind'], True)
    alpha = np.linalg.solve(kmat, y)
    cross = covariance(zz, z, est, f['kind'])
    pred = off * np.exp(cross @ alpha * ys + ym)
    native_alpha = est.alpha_ if f['kind'] == 'GPR' else est.dual_coef_
    native_z = est.X_train_ if f['kind'] == 'GPR' else est.X_fit_
    info = {'mu_max_error': maxerr(f['mu'], mu), 'sd_max_error': maxerr(f['sd'], sd), 'keep_equal': bool(np.array_equal(f['keep'], keep)), 'ym_error': abs(float(f['ym']) - float(ym)), 'ys_error': abs(float(f['ys']) - float(ys)), 'training_features_max_error': maxerr(native_z, z), 'alpha_max_error': maxerr(native_alpha, alpha), 'dual_system_relative_residual': float(np.linalg.norm(kmat @ native_alpha - y) / np.linalg.norm(y)), 'fresh_solve_relative_residual': float(np.linalg.norm(kmat @ alpha - y) / np.linalg.norm(y)), 'native_vs_fresh_solve_prediction_max_error_kN': maxerr(off * np.exp(cross @ native_alpha * ys + ym), pred), 'kernel': str(est.kernel_ if f['kind'] == 'GPR' else est.kernel)}
    if f['kind'] == 'GPR':
        info['target_max_error'] = maxerr(est.y_train_, y)
        info['cholesky_covariance_max_error'] = maxerr(est.L_ @ est.L_.T, kmat)
        inverse = np.linalg.solve(kmat, np.eye(len(z)))
        weight = np.outer(alpha, alpha) - inverse
        c = float(est.kernel_.k1.k1.constant_value)
        base = est.kernel_.k1.k2
        delta = (z[:, None, :] - z[None, :, :]) / np.asarray(base.length_scale)
        d2 = delta ** 2
        r2 = d2.sum(axis=2)
        rr = np.sqrt(r2)
        if type(base).__name__ == 'RBF':
            factor = np.exp(-r2 / 2)
        elif base.nu == 1.5:
            factor = 3 * np.exp(-np.sqrt(3) * rr)
        else:
            factor = 5 / 3 * (1 + np.sqrt(5) * rr) * np.exp(-np.sqrt(5) * rr)
        noise = float(est.kernel_.k2.noise_level)
        deriv = [kmat - (noise + float(est.alpha)) * np.eye(len(z))]
        if np.ndim(base.length_scale) == 0:
            deriv.append(c * factor * r2)
        else:
            deriv.extend((c * factor * d2[:, :, j] for j in range(d2.shape[2])))
        deriv.append(noise * np.eye(len(z)))
        grad = np.array([0.5 * np.sum(weight * d) for d in deriv])
        theta = est.kernel_.theta
        bounds = est.kernel_.bounds
        projected = grad.copy()
        projected[(theta >= bounds[:, 1] - 1e-06) & (grad > 0)] = 0
        projected[(theta <= bounds[:, 0] + 1e-06) & (grad < 0)] = 0
        lml = -0.5 * y @ alpha - 0.5 * np.linalg.slogdet(kmat)[1] - 0.5 * len(y) * np.log(2 * np.pi)
        info.update(independent_log_marginal_likelihood=float(lml), marginal_likelihood_abs_error=abs(float(lml) - float(est.log_marginal_likelihood_value_)), logparameter_gradient=grad.tolist(), projected_gradient_max_abs=float(max(abs(projected))))
    return (pred, info, zz, off)

def metric(obs, pred):
    e = np.asarray(pred) - np.asarray(obs)
    ape = 100 * abs(e / np.asarray(obs))
    return dict(n=len(e), MAE_kN=float(abs(e).mean()), MAPE_percent=float(ape.mean()), bias_kN=float(e.mean()), P90_APE_percent=float(np.quantile(ape, 0.9)), RMSE_kN=float(np.sqrt(np.mean(e ** 2))))
