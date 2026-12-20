import argparse
from pathlib import Path
from analyze_reference_support import BASE, OUT, features, physical, source_fit
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular

def evaluate():
    t = pd.read_csv(BASE / 'Data/all_eligible_raw.csv').set_index('UniqueID')
    assert t.index.is_unique
    details = []
    for source in sorted(t.SourceGroup.unique()):
        for view in ('Membrane6_N','Membrane6_M'):
            f, metadata = source_fit(source,view)
            train = t.loc[f['train_ids']].reset_index()
            test = t.loc[metadata['test_ids']].reset_index()
            assert set(test.SourceGroup) == {source} and source not in set(train.SourceGroup)
            est = f['model'].estimator
            z = (features(test,view)[0][:,f['keep']] - f['mu'][f['keep']]) / f['sd'][f['keep']]
            zt = (features(train,view)[0][:,f['keep']] - f['mu'][f['keep']]) / f['sd'][f['keep']]
            np.testing.assert_allclose(zt,est.X_train_,rtol=0,atol=3e-13)
            k = est.kernel_.k1(z,zt)
            kss = est.kernel_.k1.diag(z)
            ref = physical(train)
            r = np.log(ref['M']/ref['Nref'])
            ref_star = physical(test)
            shift = np.log(ref_star['M']/ref_star['Nref']) - r.mean()
            centred = r-r.mean()
            left = solve_triangular(est.L_,k.T,lower=True)
            right = solve_triangular(est.L_,centred,lower=True)
            support = (left**2).sum(0)/kss
            correction = left.T@right
            radius = np.linalg.norm(left,axis=0)*np.linalg.norm(right)
            contrast = shift - correction
            assert np.all(np.abs(correction) <= radius+1e-12)
            for i, uid in enumerate(test.UniqueID):
                direction = int(np.sign(shift[i])) if abs(shift[i])>radius[i] else 0
                if direction: assert np.sign(contrast[i]) == direction
                details.append(dict(source=source,model='GPR_'+view,UniqueID=uid,log_ratio_shift=shift[i],
                                    variance_reduction=support[i],prior_signal_variance=kss[i],
                                    squared_training_norm=right@right,maximum_abs_correction=radius[i],
                                    actual_correction=correction[i],fixed_kernel_log_contrast=contrast[i],
                                    lower=shift[i]-radius[i],upper=shift[i]+radius[i],guaranteed_sign=direction))
    return pd.DataFrame(details)

def main(action):
    df = evaluate()
    base = pd.read_csv(OUT/'fixed_kernel_reference_decomposition.csv')
    j = df.merge(base, left_on=['model','UniqueID'], right_on=['anchor_kernel','UniqueID'],validate='one_to_one')
    assert len(j)==len(df)==158
    for x,y in [('variance_reduction','kernel_variance_reduction'),('actual_correction','kernel_interpolated_centered_log_reference'),('fixed_kernel_log_contrast','frozen_reference_effect_log')]:
        np.testing.assert_allclose(j[x],j[y],rtol=1e-9,atol=2e-11)
    j['positive']=j.guaranteed_sign==1
    j['negative']=j.guaranteed_sign==-1
    summary = j.groupby(['source','model']).agg(
        specimens=('UniqueID','size'),positive=('positive','sum'),negative=('negative','sum'),
        minimum_shift=('log_ratio_shift','min'), mean_shift=('log_ratio_shift','mean'),
        maximum_bound=('maximum_abs_correction','max'),mean_bound=('maximum_abs_correction','mean'),
        minimum_lower_limit=('lower','min'),maximum_upper_limit=('upper','max'),
        mean_absolute_correction=('actual_correction',lambda x:x.abs().mean()),
        mean_contrast=('fixed_kernel_log_contrast','mean')).reset_index()
    for obj, name in ((df,'reference_limits'),(summary,'reference_limits_by_source')):
        path = OUT/(name+'.csv')
        if action=='analyze':obj.to_csv(path,index=False)
        elif action=='verify':pd.testing.assert_frame_equal(pd.read_csv(path),obj,rtol=1e-9,atol=2e-11)
    print(summary[['source','model','specimens','positive','negative','minimum_shift','maximum_bound','minimum_lower_limit']].to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['analyze','verify','summary'])
    main(parser.parse_args().action)
