import argparse
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib

ROOT=Path(__file__).resolve().parents[1]
MODELS=('GPR_Raw_N','GPR_Membrane6_N','KRR_Raw_N','KRR_Membrane6_N')
NUM=['D','ts','L','Tf','fy','NativeFC','NativeF','Ef','Es']
COLUMNS=NUM+['FRPType']


def descriptors(frame):
    if set(COLUMNS)-set(frame.columns) or not len(frame):
        raise ValueError('Required columns: '+', '.join(COLUMNS))
    z=frame[COLUMNS].copy()
    for name in NUM:
        z[name]=pd.to_numeric(z[name],errors='raise').astype(float)
    a=z[NUM].to_numpy(float)
    if not np.isfinite(a).all() or (a<=0).any():
        raise ValueError('Every descriptor must be positive and finite.')
    if not (z.D>2*z.ts).all() or not (z.L/z.D<=5).all():
        raise ValueError('Check tube diameter, wall thickness and length.')
    if not set(z.FRPType)<=set(('CFRP','GFRP','BFRP')):
        raise ValueError('Use CFRP, GFRP or BFRP.')
    return z


def capacity(frame, model, cohort='expanded'):
    if model not in MODELS or cohort not in ('expanded','comparison'):
        raise ValueError('Unknown model or cohort.')
    base=ROOT/('Comparison' if cohort=='comparison' else 'Expanded_database')
    folder='full79' if cohort=='comparison' else 'all_experiments'
    z=descriptors(frame)
    sys.path.insert(0,str(base/'Code'))
    from learning import predict
    from route_features import features
    data='main79.csv' if cohort=='comparison' else 'experimental_database.csv'
    train=pd.read_csv(base/'Data'/data,float_precision=None if cohort=='comparison' else 'round_trip')
    fit=joblib.load(base/'Results/formal'/folder/model/'model.joblib')
    if train.UniqueID.tolist()!=fit['train_ids']:
        raise ValueError('Mismatch between the full model and the input table.')
    estimates=predict(fit,z)
    if not np.isfinite(estimates).all() or min(estimates)<=0:
        raise FloatingPointError('The model did not return positive finite loads.')

    x=features(z,fit['view'])[0]
    ref=features(train,fit['view'])[0]
    near=[]
    dist=[]
    for row in x:
        difference=(row-ref)[:,fit['keep']]/fit['sd'][fit['keep']]
        distances=np.sqrt(np.mean(difference**2,axis=1))
        i=distances.argmin()
        near.append(train.iloc[i].UniqueID)
        dist.append(distances[i])
    out=z.copy()
    out['model']=model
    out['fitting_cohort']=cohort
    out['predicted_capacity_kN']=estimates
    out['outside_marginal_ranges']=['|'.join(k for k in NUM if not train[k].min()<=row[k]<=train[k].max())
                                    for row in z.to_dict(orient='records')]
    out['nearest_training_id']=near
    out['nearest_standardized_coordinate_RMS']=dist
    return out


def decision(p,demand,first=None,rule='descriptor'):
    p=np.asarray(p,dtype=float)
    if (not np.isfinite(demand) or demand<=0 or p.ndim!=1 or not len(p)
            or not np.isfinite(p).all() or min(p)<=0):
        raise ValueError('Use positive finite loads.')
    if rule=='descriptor':
        if first is not None:
            raise ValueError('Choose screen, additive or proportional to use a supplied capacity.')
        q=p.copy()
    else:
        if first is None or not np.isfinite(first) or first<=0:
            raise ValueError('Supply the positive measured capacity of the thinnest jacket.')
        if rule=='screen':
            q=p.copy()
            q[0]=first
        elif rule=='additive':
            slope=np.ones(len(p))
            q=first+(p-p[0])
        elif rule=='proportional':
            slope=p/p[0]
            q=first*slope
        else:
            raise ValueError('Unknown rule.')
    if not np.isfinite(q).all():raise FloatingPointError('Nonfinite adjusted estimate.')
    chosen=next((i for i,v in enumerate(q) if v>=demand),-1)
    row=dict(selected_level_index=chosen,demand_kN=demand,rule=rule)
    if rule!='descriptor':
        if rule=='screen':
            low=demand-first if chosen==0 else -first
            high=math.inf if chosen==0 else demand-first
        else:
            threshold=(demand-q)/slope
            low=max(float(threshold[chosen]),-first) if chosen>=0 else -first
            high=float(np.min(threshold[:chosen] if chosen>0 else threshold)) if chosen else math.inf
        row.update(first_capacity_kN=first,lower_delta_kN=low,upper_delta_kN=high,
                   lower_closed=low>-first,upper_closed=False)
        assert low<=0<high
    return q,row


MECHANICAL=('mean-ratio','fitted-slope','unit-slope')


def coefficient(cohort, rule, omitted=None):
    if rule not in MECHANICAL or cohort not in ('comparison','expanded'):
        raise ValueError('Unknown mechanical rule or cohort.')
    paths={'comparison':'Comparison/Data/main79.csv','expanded':'Expanded_database/Data/experimental_database.csv'}
    sources=set(pd.read_csv(ROOT/paths[cohort], usecols=['SourceGroup']).SourceGroup)
    if omitted is not None:
        if omitted not in sources:
            raise ValueError('The omitted source must belong to the selected cohort.')
        sources.remove(omitted)
    a=pd.read_csv(ROOT/'Information_Assessment/Results/mechanical_training_increments.csv',float_precision='round_trip')
    a=a[a.source.isin(sources)].copy()
    x=a.mechanical_gain_kN/a.nominal_capacity_kN
    y=a.observed_gain_kN/a.nominal_capacity_kN
    if not len(a) or (x<=0).any() or not np.isfinite([x,y]).all():
        raise ValueError('Check the jacket-force and measured increments.')
    def avg(v):
        bygroup=v.groupby([a.source,a.group]).mean()
        return bygroup.groupby(level=0).mean().mean()
    b={'unit-slope':1.,'mean-ratio':avg(y/x),'fitted-slope':max(0.,avg(x*y)/avg(x*x))}[rule]
    return float(b),len(a),a.source.nunique()


def mechanical_profile(z,first,rule,cohort,omitted=None):
    if first is None or not np.isfinite(first) or first<=0:
        raise ValueError('Supply a positive measured capacity at the thinnest jacket.')
    beta,n,g=coefficient(cohort,rule,omitted)
    force=1e-3*1.7*math.pi*(z.D-2*z.ts)*z.NativeF*(z.Tf-z.Tf.iloc[0])
    out=z.copy()
    out['model']=rule
    out['fitting_cohort']=cohort
    out['gain_coefficient']=beta
    out['fit_pairs']=n if rule!='unit-slope' else 0
    out['fit_sources']=g if rule!='unit-slope' else 0
    out['force_increment_kN']=force
    out['predicted_gain_kN']=beta*force
    out['conditioned_capacity_kN']=first+beta*force
    if omitted is not None:
        out['omitted_source']=omitted
    return out


def screen(frame, model, demand, first, rule, cohort):
    z=descriptors(frame).sort_values('Tf').reset_index(drop=True)
    if len(z)<2 or z.Tf.duplicated().any() or z.drop(columns='Tf').nunique().max()>1:
        raise ValueError('Supply distinct thicknesses while holding all other inputs fixed.')
    if rule in MECHANICAL:
        if model is not None:
            raise ValueError('Mechanical gain rules use no kernel model. Omit --model.')
        out=mechanical_profile(z,first,rule,cohort)
        q,row=decision(out.conditioned_capacity_kN,demand,first,'additive')
        row['rule']=rule
    else:
        out=capacity(z,model,cohort)
        q,row=decision(out.predicted_capacity_kN,demand,first,rule)
    out['level_index']=np.arange(len(out))
    out['decision_capacity_kN']=q
    out['meets_predicted_demand']=q>=demand
    out['selected']=out.level_index==row['selected_level_index']
    for name,value in row.items():out[name]=value
    return out


def save(frame,source,destination):
    if Path(source).resolve()==Path(destination).resolve():
        raise ValueError('Use a separate output file.')
    frame.to_csv(destination,index=False,mode='x')


def main():
    ap=argparse.ArgumentParser(description='Apply the capacity and jacket-selection equations to a single matched candidate set.')
    ap.add_argument('--input',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--cohort',choices=['expanded','comparison'],default='expanded')
    ap.add_argument('--model',choices=MODELS,help='Required for kernel predictions. Omit for mechanical gain rules.')
    ap.add_argument('--demand-kN',dest='demand',type=float,required=True)
    ap.add_argument('--first-kN',dest='first',type=float)
    ap.add_argument('--rule',choices=['descriptor','screen','additive','proportional',*MECHANICAL],required=True)
    a=ap.parse_args()
    if (a.rule in MECHANICAL)!=(a.model is None):
        ap.error('Supply --model for kernel predictions only.')
    data=pd.read_csv(a.input,float_precision='round_trip')
    result=screen(data,a.model,a.demand,a.first,a.rule,a.cohort)
    save(result,a.input,a.output)


if __name__=='__main__':
    main()
