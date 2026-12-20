from materials import *
import numpy as np
a=rd(C/'Information_Assessment/Data/candidate_level_predictions.csv')
g=rd(D/'group_diagnostics.csv')
v={(r['group'],r['rule']):np.array([float(r[k]) for k in ['minimum','excess','insufficient','rejected']]) for r in g if r['domain']=='full'}
names=['minimum','excess','insufficient','rejected']
rows=[]
validation=[]
full=defaultdict(dict)
for model in sorted({t['model'] for t in a}):
    for group in sorted({t['group'] for t in a}):
        p=sorted([t for t in a if t['group']==group and t['model']==model],key=lambda t:float(t['Tf_mm']))
        source=p[0]['source']
        y=np.array([float(r['observed_mean_kN']) for r in p])
        q=np.array([float(r['predicted_mean_kN']) for r in p])
        low,high=y[0],y[-1]
        span=high-low
        u=max(q[1:])
        shift=low-q[0]
        def widths(t):
            bad=0 if len(y)==2 else max(0,min(high,q[1]+t)-y[1])
            rej=max(0,high-max(low,u+t))
            return 100*np.array([bad,rej])/span
        d,s,h=q,np.r_[low,q[1:]],low+(q-q[0])
        def outcome(z,x):
            j=next((i for i,t in enumerate(z) if t>=x),-1)
            if j<0:return 3
            if y[j]<x:return 2
            return int(j>np.searchsorted(y,x))
        pts=sorted({low,high,*[e for w in [y,d,s,h] for e in w if low<e<high]})
        tensors=np.zeros((2,4,4))
        for left,right in zip(pts,pts[1:]):
            states=[outcome(z,(left+right)/2) for z in (d,s,h)]
            for k,(i,j) in enumerate(zip(states,states[1:])):
                tensors[k,i,j]+=100*(right-left)/span
        for k,(pre,post) in enumerate([(model,model+'_screen'),(model+'_screen',model+'_additive')]):
            for values,reference in [(tensors[k].sum(axis=1),v[group,pre]),(tensors[k].sum(axis=0),v[group,post])]:
                np.testing.assert_allclose(values,reference,atol=1e-8,rtol=1e-10)
            full[model,k][group]=(source,len(p),tensors[k])
        w0=widths(0)
        w1=widths(shift)
        np.testing.assert_allclose(w0,v[group,model+'_screen'][2:],atol=1e-8,rtol=1e-10)
        np.testing.assert_allclose(w1,v[group,model+'_additive'][2:],atol=1e-8,rtol=1e-10)
        cut=100*max(0,min(high,q[0])-max(low,u))/span
        gain=tensors[0,2,:2].sum()
        np.testing.assert_allclose(cut,tensors[0,2,3],atol=1e-8)
        assert np.allclose(np.delete(tensors[0]-np.diag(np.diag(tensors[0])),2,axis=0),0)
        np.testing.assert_allclose(gain,v[group,model+'_screen'][:2].sum()-v[group,model][:2].sum(),atol=1e-8)
        assert gain>=-1e-8
        if shift>0:
            assert w1[0]>=w0[0]-1e-8 and w1[1]<=w0[1]+1e-8
        else:
            assert w1[0]<=w0[0]+1e-8 and w1[1]>=w0[1]-1e-8
        validation.append(dict(model=model,group=group,source=source,levels=len(y),baseline_kN=low,maximum_kN=high,first_error_kN=q[0]-low,offset_kN=shift,highest_thicker_prediction_kN=u,screen_sufficient_change_pp=gain,screen_rejected_change_pp=cut,additive_insufficient_change_pp=w1[0]-w0[0],additive_rejected_change_pp=w1[1]-w0[1],additive_sufficient_change_pp=w0.sum()-w1.sum()))
for (model,k),val in full.items():
    for lev in (0,2,3):
        groups=[t for t in val.values() if not lev or lev==t[1]]
        sources=sorted({i[0] for i in groups})
        x=np.mean([np.mean([t[2] for t in groups if t[0]==s],axis=0)for s in sources],axis=0)
        np.testing.assert_allclose(x.sum(),100,atol=1e-8)
        for i,n in enumerate(names):
            for j,m in enumerate(names):
                rows.append(dict(model=model,levels=lev,sources=len(sources),groups=len(groups),step=['descriptor_to_screen','screen_to_additive'][k],before=n,after=m,share_pct=x[i,j]))
dump('shift_response.csv',validation)
dump('decision_transitions.csv',rows)
