from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
import warnings
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from threadpoolctl import threadpool_limits
FAMILIES = ('KRR', 'GPR')

def _warning_rows(caught):
    return [{'category': w.category.__name__, 'message': str(w.message)} for w in caught]

def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and (not np.isfinite(value)):
        return None
    return value

class TrackedRegressor(RegressorMixin, BaseEstimator):

    def __init__(self, estimator, kind):
        self.estimator = estimator
        self.kind = kind

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        self.n_training_ = len(y)
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
            warnings.simplefilter('always')
            self.estimator.fit(X, y)
        self.fit_warnings_ = _warning_rows(caught)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        check_is_fitted(self, 'is_fitted_')
        X = check_array(X, dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Prediction feature count mismatch')
        with threadpool_limits(limits=1):
            p = np.asarray(self.estimator.predict(X), dtype=float).reshape(-1)
        if not np.isfinite(p).all():
            raise FloatingPointError(f'{self.kind}: nonfinite predictions')
        return p

def make_model(kind, trial, seed, n_features):
    if kind not in FAMILIES:
        raise ValueError(f'Unknown model family: {kind}')
    if int(n_features) < 1:
        raise ValueError('n_features must be positive')
    seed = int(seed)
    p = int(n_features)
    fl = trial.suggest_float
    cat = trial.suggest_categorical
    if kind == 'KRR':
        est = KernelRidge(alpha=fl('alpha', 1e-05, 3.0, log=True), kernel=cat('kernel', ['rbf', 'laplacian']), gamma=fl('gamma_times_p', 0.01, 30.0, log=True) / p)
    elif kind == 'GPR':
        kern = cat('kernel', ['matern32', 'matern52', 'rbf'])
        scale = fl('length_scale_initial', 0.15, 6.0, log=True)
        ard = cat('ard', [False, True])
        ls = np.full(p, scale) if ard else scale
        base = RBF(ls, (0.03, 100.0)) if kern == 'rbf' else Matern(ls, (0.03, 100.0), nu=1.5 if kern == 'matern32' else 2.5)
        kernel = ConstantKernel(1.0, (0.001, 1000.0)) * base + WhiteKernel(noise_level=fl('noise_initial', 1e-05, 0.3, log=True), noise_level_bounds=(1e-07, 1.0))
        est = GaussianProcessRegressor(kernel=kernel, alpha=1e-08, normalize_y=False, n_restarts_optimizer=1, random_state=seed, optimizer='fmin_l_bfgs_b')
    return TrackedRegressor(estimator=est, kind=kind)

def model_diagnostics(model):
    check_is_fitted(model, 'is_fitted_')
    est = model.estimator
    d = {'family': model.kind, 'n_training': int(model.n_training_), 'n_features': int(model.n_features_in_), 'warnings': list(model.fit_warnings_), 'native_threads': 1, 'estimator_class': type(est).__name__}
    if isinstance(est, GaussianProcessRegressor):
        d.update(kernel_learned=str(est.kernel_), kernel_logtheta=est.kernel_.theta.tolist(), kernel_logbounds=est.kernel_.bounds.tolist(), training_log_marginal_likelihood=float(est.log_marginal_likelihood_value_), optimizer_starts=2)
    warn = d['warnings']
    d['all_warnings'] = warn
    d['convergence_warning_count'] = sum((w['category'] == 'ConvergenceWarning' for w in warn))
    d['has_convergence_warning'] = d['convergence_warning_count'] > 0
    return _json_safe(d)
