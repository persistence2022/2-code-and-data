import numpy as np
NUM = ['D', 'ts', 'L', 'Tf', 'fy', 'NativeFC', 'NativeF', 'Ef', 'Es']
VIEWS = ['Raw_N', 'Raw_M', 'Pi9_M', 'Pi7_N', 'Pi7_M', 'Membrane6_M', 'Compact5_M']
PINAMES = ['ts_over_D', 'L_over_D', 'Tf_over_D', 'fy_over_fc', 'ff_over_fc', 'Ef_over_fc', 'Es_over_fc']

def physical(t):
    a = t[NUM].to_numpy(float)
    if not (np.isfinite(a).all() and (a > 0).all()):
        raise ValueError('Positive finite descriptors required')
    if not ((t.D > 2 * t.ts).all() and (t.L / t.D <= 5).all()):
        raise ValueError('Geometry outside short-column input contract')
    if not set(t.FRPType) <= set(['CFRP', 'GFRP', 'BFRP']):
        raise ValueError('Unsupported material class')
    d = t.D.to_numpy() - 2 * t.ts.to_numpy()
    fc = t.NativeFC.to_numpy()
    c = 0.001 * np.pi * d * d * fc / 4
    s = 0.001 * np.sqrt(2.92) * np.pi * d * t.ts.to_numpy() * t.fy.to_numpy()
    j = 0.001 * 1.7 * np.pi * d * t.Tf.to_numpy() * t.NativeF.to_numpy()
    m = c + s + j
    nref = 0.001 * t.D.to_numpy() ** 2 * fc
    return dict(C=c, S=s, J=j, M=m, Nref=nref)

def features(t, view):
    q = physical(t)
    flags = np.column_stack([(t.FRPType == 'GFRP').to_numpy(float), (t.FRPType == 'BFRP').to_numpy(float)])
    if view.startswith('Raw'):
        x = np.log(t[NUM].to_numpy(float))
        names = ['log_' + n for n in NUM]
    elif view.startswith('Pi'):
        fc = t.NativeFC.to_numpy()
        d = t.D.to_numpy()
        pi = np.column_stack([t.ts / d, t.L / d, t.Tf / d, t.fy / fc, t.NativeF / fc, t.Ef / fc, t.Es / fc])
        x = np.log(pi)
        names = ['log_' + n for n in PINAMES]
        if view == 'Pi9_M':
            x = np.column_stack([x, np.log(d), np.log(fc)])
            names += ['log_D_mm', 'log_fc_MPa']
    elif view == 'Membrane6_M':
        fc = t.NativeFC.to_numpy()
        d = t.D.to_numpy()
        x = np.log(np.column_stack([t.ts / d, t.L / d, t.fy / fc, t.Es / fc, t.Tf * t.NativeF / (d * fc), t.Tf * t.Ef / (d * fc)]))
        names = ['log_ts_over_D', 'log_L_over_D', 'log_fy_over_fc', 'log_Es_over_fc', 'log_Tfff_over_Dfc', 'log_TfEf_over_Dfc']
    elif view == 'Compact5_M':
        x = np.column_stack([np.log(q['S'] / q['C']), np.log(q['J'] / q['C']), np.log(t.Ef * t.Tf / (t.Es * t.ts)), np.log(t.D / t.ts), np.log(t.L / t.D)])
        names = ['log_S_over_C', 'log_J_over_C', 'log_EfTf_over_Ests', 'log_D_over_ts', 'log_L_over_D']
    else:
        raise ValueError(view)
    offset = np.ones(len(t)) if view == 'Raw_N' else q['Nref'] if view == 'Pi7_N' else q['M']
    return (np.column_stack([x, flags]), offset, names + ['isGFRP', 'isBFRP'])

def inverse_pi9(logpi9):
    z = np.asarray(logpi9)
    p = np.exp(z[:, :7])
    d = np.exp(z[:, 7])
    fc = np.exp(z[:, 8])
    return np.column_stack([d, p[:, 0] * d, p[:, 1] * d, p[:, 2] * d, p[:, 3] * fc, fc, p[:, 4] * fc, p[:, 5] * fc, p[:, 6] * fc])

def fit_nnls(t):
    q = physical(t)
    x = np.column_stack([q[k] for k in ['C', 'S', 'J']])
    y = t.NuTest.to_numpy()
    z = x / y[:, None]
    candidates = []
    for mask in range(8):
        keep = np.array([bool(mask & 1 << k) for k in range(3)])
        b = np.zeros(3)
        if keep.any():
            b[keep] = np.linalg.lstsq(z[:, keep], np.ones(len(t)), rcond=None)[0]
        if (b >= -1e-12).all():
            b = np.maximum(b, 0)
            candidates.append((float(np.sum((z @ b - 1) ** 2)), mask, b))
    _, mask, b = min(candidates, key=lambda v: (v[0], v[1]))
    return dict(kind='MechNNLS', coefficients=b, active_set=mask, train_ids=t.UniqueID.tolist(), training_relative_SSE=float(np.sum((z @ b - 1) ** 2)))

def predict_nnls(f, t):
    q = physical(t)
    return np.column_stack([q[k] for k in ['C', 'S', 'J']]) @ f['coefficients']
