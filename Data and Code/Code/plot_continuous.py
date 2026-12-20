from pathlib import Path
import pickle,argparse
import numpy as np
import pandas as pd
from journal_graphics import SETTINGS,D,ink,grid,blue,teal,orange,slate,MC,MK,ML,DL
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap,Normalize

mpl.rcParams.update(SETTINGS)
mpl.rcParams.update({'font.size':9.5,'axes.labelsize':9.9,'axes.labelpad':1.3,'axes.linewidth':.55,
    'xtick.labelsize':9.1,'ytick.labelsize':9.1,'xtick.major.size':2.6,'ytick.major.size':2.6,
    'xtick.major.width':.55,'ytick.major.width':.55,'xtick.color':ink,'ytick.color':ink,
    'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,'legend.frameon':False,
    'legend.fontsize':9.15,'axes.spines.right':False,'axes.spines.top':False,
    'legend.handlelength':1.4,'legend.columnspacing':.92,'legend.handletextpad':.38,
    'legend.labelspacing':.28,'legend.borderaxespad':0.,'legend.borderpad':0.})
ROOT=Path(__file__).resolve().parents[1]
F=ROOT/'Decision_study/Results'
OLD=ROOT/'Comparison/Figure_Data/Fig7'
CONT=ROOT/'Continuous_demand/Results'
M='GPR_Membrane6_N'
R='GPR_Raw_N'
ADD=M+'_additive'
SCR=M+'_screen'
RAT='Mean_ratio'
K='KRR_Raw_N'
U='KRR_Membrane6_N'
MOD=[R,M,K,U]
COL=['Raw\nGPR','Mem.\nGPR','Raw\nKRR','Mem.\nKRR']
PROGS=['Che','DengLi','Hu','Lu','Mohammed2025','Ostrowski2020','Tao','Wei2014','Xiong','Zeng']
SHORT=dict(zip(PROGS,['Che','Deng/Li','Hu','Lu','Mohammed','Ostrowski','Tao','Wei','Xiong','Zeng']))
CAMP=dict(zip(PROGS,[orange,blue,'#C86636',teal,'#A54D88','#142F4D','#57439A','#1199C2','#B49645','#839AAA']))
MARK=dict(zip(PROGS,['o','s','s','^','D','^','v','P','P','X']))
SET=['GPR_Membrane6_N','GPR_Membrane6_N_screen','GPR_Membrane6_N_additive','Mean_ratio']
RULE=['Descriptors','Screen','Additive','Mean ratio']
W=540
C0='#677E8A'
def read(name,d=F):
    return pd.read_csv(d/(name+'.csv'),float_precision='round_trip')
def one(x,**kw):
    for k,v in kw.items():x=x[x[k]==v]
    assert len(x)==1,(kw,len(x))
    return x.iloc[0]
def book(h,rows):
    fig=plt.figure(figsize=(W/72,h/72),facecolor='white')
    for i,y in enumerate(rows):
        for j,x in enumerate([3,276]):
            fig.text(x/W,(h-y)/h,'('+chr(97+i*2+j)+')',fontweight='bold',fontsize=12.,va='top',color=ink)
    return fig
def ax(fig,x,top,w,h):
    H=fig.get_figheight()*72
    a=fig.add_axes([x/W,(H-top-h)/H,w/W,h/H])
    a.set_axisbelow(True)
    a.tick_params(pad=2.4)
    return a
def guide(a,orient='x'):
    a.grid(axis=orient,color=grid,lw=.47)
def line(a,xy=0,orient='x'):
    (a.axvline if orient=='x' else a.axhline)(xy,lw=.7,color=C0,zorder=1)
def dot(c,m='o',empty=False):
    return Line2D([],[],color=c,marker=m,ls='none',markersize=5.3,mfc='white' if empty else c,mew=.9)
def legend(a,n=2,x=.5,y=1.055,**kw):
    a.legend(loc='lower center',bbox_to_anchor=(x,y),ncol=n,**kw)
def icon(a,s,x,y,openmark=False):
    c=CAMP[s]
    a.plot(x,y,ls='none',marker=MARK[s],mfc='white' if openmark else c,mec=c if openmark else 'white',
           ms=5 if openmark else 5.4,mew=.9 if openmark else .55,label=SHORT[s],zorder=4)
def heat(a,matrix,rows,cols,dec=1,scheme='blue',mx=None,sz=9.1):
    z=np.array(matrix,dtype=float)
    vmax=np.nanmax(z) if mx is None else mx
    cm=LinearSegmentedColormap.from_list('density',['#F0F6FA','#ADD1E6','#418DC0','#10416D'] if scheme=='blue' else ['#F0F8F6','#A2D8CF','#279C90','#075D56'])
    assert np.nanmin(z)>=0
    h,w=z.shape
    a.pcolormesh(np.arange(w+1),np.arange(h+1),z,cmap=cm,norm=Normalize(0,vmax),ec='white',lw=.7,antialiased=False,rasterized=False)
    for j in range(h):
        for i in range(w):
            t=z[j,i]
            la='–' if np.isnan(t) else format(t,'.'+str(dec)+'f')
            a.text(i+.5,j+.5,la,ha='center',va='center',color='white' if t>.63*vmax else ink,fontsize=sz)
    a.set(xticks=np.arange(w)+.5,xticklabels=cols,yticks=np.arange(h)+.5,yticklabels=rows,ylim=(h,0),xlim=(0,w))
    a.tick_params(length=0,pad=3)
    for sp in a.spines.values():sp.set_visible(False)
def distribution(a,rows,labs,xt='Demand interval (%)',loc=.43,leg=True,minimum=13.,height=.68):
    left=np.zeros(len(rows))
    for i,key in enumerate(['minimum','excess','insufficient','rejected']):
        z=np.array([r[key]for r in rows])
        a.barh(np.arange(len(rows)),z,left=left,color=D[i],ec='white',lw=.42,height=height,label=DL[i])
        for j,(l,w) in enumerate(zip(left,z)):
            if w>minimum:a.text(l+w/2,j,f'{w:.1f}',ha='center',va='center',fontsize=8.7,color='white' if i in (0,2)else ink)
        left+=z
    np.testing.assert_allclose(left,100)
    a.set(yticks=np.arange(len(rows)),yticklabels=labs,xticks=np.arange(0,101,25),xlim=(0,100),ylim=(len(rows)-.5,-.5),xlabel=xt)
    if leg:legend(a,2,loc,1.065)
def gains():
    fig=book(448,[2,155,309])
    a=ax(fig,39,30,219,94)
    b=ax(fig,342,23,188,91)
    c=ax(fig,39,184,219,94)
    d=ax(fig,314,184,213,94)
    e=ax(fig,62,338,197,79)
    f=ax(fig,355,333,175,84)
    df=read('strict_adjacent_increments',OLD)
    stats=read('source_model_increment_metrics',OLD)
    assert len(df)==37
    sources=[PROGS[i]for i in [0,3,4,6,7]]
    for x in (a,c):
        x.plot([0,1150],[0,1150],lw=.85,ls='--',c=C0)
        x.set(ylim=(0,920),yticks=[0,200,400,600,800])
        guide(x,'both')
    for s in sources:
        z=df[df.SourceGroup==s]
        icon(a,s,z.observed_gain_kN,z.predicted_gain_kN)
        icon(c,s,z.delta_J_kN,z.observed_gain_kN)
        icon(d,s,z.delta_Tf_mm,z.error_kN)
    for x in (a,c,d):legend(x,3,.50,1.075,handlelength=.95)
    a.set(xlim=(0,910),xticks=range(0,901,200),xlabel=r'Measured $\Delta N$ (kN)',ylabel=r'Membrane GPR $\Delta \hat{N}$ (kN)')
    c.set(xlim=(0,1030),xticks=range(0,1001,200),xlabel=r'Jacket-force increment $\Delta J$ (kN)',ylabel=r'Measured $\Delta N$ (kN)')
    d.set(xticks=np.arange(.1,.351,.05),xlim=(.10,.35),yticks=[-150,-100,-50,0,50,100],ylim=(-155,155),xlabel=r'Thickness increment $\Delta T_{\mathrm{f}}$ (mm)',ylabel=r'$\Delta \hat{N}-\Delta N$ (kN)')
    guide(d,'both')
    d.axhline(0,ls='--',lw=.85,c=C0)
    z=[[one(stats,SourceGroup=s,model=m).gain_MAE_kN for m in MOD] for s in sources]
    labs=[SHORT[s]+' ('+str((df.SourceGroup==s).sum())+')' for s in sources]
    heat(b,z,labs,COL)
    b.set_xlabel('Gain MAE (kN)')
    ids=read('absolute_error_identity')
    inc=read('matched_contrasts')
    gpr=[one(ids,fit='original79',cohort='original',model=m)for m in MOD[:2]]
    for i,lbl in enumerate(['Raw GPR','Membrane GPR']):
        u=gpr[i]
        vals=[u.mean_endpoint_abs_kN,u.overlap_kN,u.mean_abs_gain_kN]
        e.barh(np.arange(3)+(i-.5)*.37,vals,height=.34,color=MC[i],label=lbl)
        for j,v in enumerate(vals):e.text(v+4,j+(i-.5)*.37,f'{v:.1f}',va='center',fontsize=8.3)
    e.set(xlim=(0,325),xticks=range(0,301,100),yticks=[0,1,2],yticklabels=['Endpoint','Overlap','Gain'],ylim=(2.5,-.5),xlabel='Pair-weighted error terms (kN)')
    legend(e,2,.46,1.12)
    guide(e)
    contrasts=[('79','pair'),('79','group'),('79','source'),('115','pair')]
    for i,key in enumerate(['endpoint_MAE','gain_MAE']):
        x=[one(inc,fit=co,pop='original',family='GPR',weight=w,metric=key).membrane_minus_raw for co,w in contrasts]
        k=np.arange(4)+(i-.5)*.33
        f.hlines(k,0,x,lw=1.4,color=[slate,teal][i])
        f.plot(x,k,ls='none',mfc=[slate,teal][i],mec='white',mew=.45,ms=5.7,marker=['s','o'][i],label=['Endpoint','Gain'][i])
    f.set(ylim=(3.48,-.45),xlim=(-55,165),xticks=[-50,0,50,100,150],yticks=range(4),yticklabels=['79, pairs','79, groups','79, sources','115, pairs'],xlabel='Membrane minus raw MAE (kN)')
    legend(f,2,.45,1.09,handlelength=1.0)
    guide(f)
    line(f)
    return fig
def demand():
    fig=book(451,[2,155,307])
    a=ax(fig,36,32,221,92)
    b=ax(fig,348,32,184,92)
    c=ax(fig,67,183,191,90)
    d=ax(fig,339,183,191,90)
    e=ax(fig,67,333,191,86)
    f=ax(fig,342,333,188,86)
    levels=read('intermediate_levels',CONT)
    sub=levels[levels.policy==ADD]
    src=read('source_fractions',CONT)
    src=src[(src.policy==ADD)&(src.levels==3)&(src.domain=='full')&(src.relative_error==0.)].set_index('source')
    sel=read('diagnostic_results')
    sel=sel[sel.domain=='full']
    subgrid=read('grid_domains')
    subgrid=subgrid[subgrid.domain=='infeasible']
    con=read('paired_deltas')
    con=con[(con.domain=='full')&(con.rule==ADD)&(con.outcome=='sufficient')]
    above=read('grid_domain_contrasts')
    above=above[(above.domain=='infeasible')&(above.rule==ADD)&(above.outcome=='reject')]
    sources=['Hu','Lu','Mohammed2025','Ostrowski2020','Xiong']
    a.plot([0,100],[0,100],lw=.8,ls='--',color=C0)
    for s in sources:
        rows=sub[sub.source==s]
        icon(a,s,100*rows.true_fraction,100*rows.intermediate_fraction,s in ('Hu','Mohammed2025','Ostrowski2020'))
    a.set(xlim=(0,102),ylim=(0,107),xticks=np.arange(0,101,20),yticks=np.arange(0,101,25),xlabel='Measured gain fraction (%)',ylabel='Predicted fraction (%)')
    legend(a,3,.49,1.065,handlelength=1.0)
    guide(a,'y')
    distribution(b,[100*src.loc[s,['minimum','excess','insufficient','rejected']] for s in sources],[SHORT[s]+' ('+str((sub.source==s).sum())+')'for s in sources],loc=.38)
    distribution(c,[one(sel,levels=0,rule=x)for x in SET],RULE,xt='Attainable demand interval (%)',loc=.49)
    for i,(key,label) in enumerate([(2,'Two levels'),(3,'Three levels')]):
        y=np.arange(len(SET))
        x=np.array([one(sel,levels=key,rule=v).sufficient for v in SET])
        z=np.array([one(subgrid,levels=key,rule=v).reject for v in SET])
        if i==0:x0=x;z0=z
        else:
            d.hlines(y,np.minimum(x,x0),np.maximum(x,x0),color='#9BAFBD',lw=1.5,zorder=1)
            e.hlines(y,np.minimum(z,z0),np.maximum(z,z0),color='#9BAFBD',lw=1.5,zorder=1)
        for a1,v in ((d,x),(e,z)):
            a1.plot(v,y,ls='none',ms=[6.3,4.6][i],marker=['o','s'][i],mec=[blue,teal][i],mew=1.,mfc=['white',teal][i],label=label,zorder=4)
    for x in (d,e):
        x.set(yticks=np.arange(4),yticklabels=RULE,ylim=(3.5,-.5),xlim=(0,102),xticks=range(0,101,20))
        guide(x)
        legend(x,2,.45,1.085,handlelength=.87)
    d.set_xlabel('Attainable interval met (%)')
    e.set_xlabel('Correct rejection above peak (%)')
    e.set(xlim=(50,102),xticks=range(50,101,10))
    for i,(t,c1,mark,label) in enumerate([(con,D[0],'o','Met'),(above,'#534884','D','Correct rejection')]):
        comp=[(SCR,0),(SCR,3),(RAT,0),(RAT,3)]
        l=[one(t,minus=u,levels=j)for u,j in comp]
        k=np.arange(len(l))+(i-.5)*.35
        mid=np.array([j.delta_pp for j in l])
        err=np.array([[j.delta_pp-j.p025 for j in l],[j.p975-j.delta_pp for j in l]])
        f.errorbar(mid,k,xerr=err,fmt=mark,c=c1,ms=4.3,lw=.95,capthick=.75,capsize=1.7,label=label)
    f.set(yticks=np.arange(4),yticklabels=['Screen, all','Screen, 3','Ratio, all','Ratio, 3'],ylim=(3.5,-.5),xlim=(-33,73),xticks=[-20,0,20,40,60],xlabel='Additive minus comparator (pp)')
    line(f)
    legend(f,2,.45,1.085)
    return fig


def perturb():
    fig=book(506,[1,169,338])
    ab=[ax(fig,43,32,212,102),ax(fig,319,32,210,102)]
    cd=[ax(fig,39,198,216,111),ax(fig,312,198,217,111)]
    e=ax(fig,39,369,216,108)
    f=ax(fig,358,358,170,110)
    t=read('identity_contrasts')
    for j,(a,fam) in enumerate(zip(ab,['GPR','KRR'])):
        vals=t[(t.family==fam)&(t.fit.str.startswith('addition_'))]
        assert len(vals)==32
        for mask,marker,c,lab in [(None,'o',slate,'Subset'),(0,'s',blue,'None'),(31,'D',orange,'All five')]:
            z=vals[~vals.fit.isin(['addition_0','addition_31'])] if mask is None else vals[vals.fit=='addition_'+str(mask)]
            a.plot(z.membrane_minus_raw_E,z.membrane_minus_raw_gain,ls='none',marker=marker,ms=4.4 if mask is None else 6.6,mew=.6,mec='white',color=c,label=lab,zorder=3 if mask is None else 4)
        a.set(xlabel=fam+' endpoint MAE difference (kN)',ylabel='Gain MAE difference (kN)')
        line(a)
        line(a,0,'y')
        guide(a,'both')
        a.set(xlim=[(-90,270),(-420,540)][j],ylim=[(-36,40),(-80,180)][j],yticks=[[-20,0,20,40],[-50,0,50,100,150]][j],xticks=[[-75,0,75,150,225],[-400,-200,0,200,400]][j])
        legend(a,3,.47,1.08,handlelength=.9)
    s=read('seed_metrics')
    s=s[s['pop']=='expanded']
    for a,key,ylabel in zip([*cd,e],['MAPE','gain_MAE','additive_minimum'],['Capacity MAPE (%)','Gain MAE (kN)','Minimum sufficient (%)']):
        for i,m in enumerate(MOD):
            for j,arm in enumerate(['original','search_only','fold_only','both']):
                vals=s[(s.model==m)&(s.arm==arm)].sort_values('rep')[key].to_numpy()
                assert len(vals)==(1 if not j else 4)
                anchor=j+(i-1.5)*.2
                if j:
                    a.vlines(anchor,min(vals),max(vals),color=MC[i],lw=.73,zorder=2)
                    a.plot(anchor+np.linspace(-.050,.050,4),vals,ls='none',marker=MK[i],color=MC[i],mec='white',mew=.38,ms=4.35,zorder=4)
                else:
                    a.plot(anchor,vals,ls='none',marker=MK[i],color=MC[i],ms=5.2,label=ML[i])
        guide(a,'y')
        a.set(xticks=range(4),xticklabels=['Base','Search','Folds','Both'],ylabel=ylabel,xlim=(-.51,3.51))
        legend(a,2,.49,1.045,handlelength=.98)
    v=read('metric_rank_counts').set_index('metric')
    key=['MAPE','gain_MAE','gain_MAE_source','additive_minimum','additive_sufficient','additive_insufficient','additive_reject','additive_infeasible_reject']
    ls=['Capacity','Gain, pairs','Gain, sources','Minimum','Sufficient','Insufficient','False rejection','Correct rejection']
    heat(f,v.loc[key,MOD],ls,COL,0,'teal')
    f.set_xlabel('Settings ranked first (of 12)')
    return fig

def transfer():
    fig=book(550,[1,172,355])
    a=ax(fig,71,19,187,112)
    b=ax(fig,342,19,190,112)
    c=ax(fig,44,205,211,123)
    d=ax(fig,349,205,181,123)
    t=read('fixed79_additional_summary')
    gains=read('reference_gain_summary')
    sources=['DengLi','Hu','Ostrowski2020','Xiong','Zeng']
    for axis,metric,count,title in [(a,'capacity_MAPE','specimens','Capacity MAPE (%)'),(b,'gain_MAE','gains','Gain MAE (kN)')]:
        z=[[one(t,model=m,programme=s)[metric] for m in MOD]for s in sources]
        cols=COL
        if axis is b:
            cols=COL+['Mean\nratio','Fitted\nslope']
            for src,r in zip(sources,z):
                for rule in [RAT,'Mechanical_calibrated']:
                    r.append(one(gains,model=rule,source=src,fit='transfer',weight='pair').gain_MAE_kN if src!='Zeng'else np.nan)
        heat(axis,z,[SHORT[s]+' ('+str(int(one(t,model=R,programme=s)[count]))+')'for s in sources],
             cols,1,sz=8.75 if axis is b else 9.1)
        if axis is b:axis.tick_params(axis='x',labelsize=8.65,pad=3.4)
        axis.set_xlabel(title)
    x=read('seed_rankings')
    x=x[(x['fit']=='transfer')&(x.family=='KRR')]
    for name,col,marker,color in [('Pair weights','gain_m_minus_r','o',teal),('Source weights','gain_source_m_minus_r','s',slate)]:
        for j,arm in enumerate(['original','search_only','fold_only','both']):
            r=x[x.arm==arm].sort_values('rep')
            xx=j+np.linspace(-.26,.26,4) if j else np.array([0])
            c.plot(xx,r[col],ls='none',marker=marker,color=color,ms=5.1,label=name if j==0 else None,mec='white',mew=.45)
    line(c,0,'y')
    guide(c,'y')
    c.set(xticks=range(4),xticklabels=['Base','Search','Folds','Both'],xlim=(-.5,3.5),ylabel='KRR gain MAE difference (kN)')
    legend(c,2,.47,1.07,handlelength=.96)
    v=read('transfer_selection')
    distribution(d,[one(v,model=m,levels=0)for m in [R+'_additive',ADD,K+'_additive',U+'_additive',RAT,'Mechanical_calibrated']],['Raw GPR','Mem. GPR','Raw KRR','Mem. KRR','Mean ratio','Fitted slope'],xt='Attainable demand interval (%)',loc=.40)
    e=ax(fig,73,387,185,132)
    f=ax(fig,347,387,183,132)
    diag=read('source_ratio_identity')
    diag=diag[diag.fit==115].sort_values('source_ratio').reset_index(drop=True)
    y=np.arange(len(diag))
    for axis in [e,f]:
        axis.set(ylim=(len(y)-.5,-.5),yticks=y,
                 yticklabels=[SHORT[src] for src in diag.source])
        axis.tick_params(axis='y',length=0)
        guide(axis,'x')
    for k,h in enumerate(diag.itertuples()):
        e.plot([h.source_ratio,h.training_ratio],[k,k],lw=1.25,color='#7E96A5')
    e.plot(diag.source_ratio,y,marker='o',ls='none',ms=4.15,mfc=teal,mec='white',mew=.5,label='Measured',zorder=4)
    e.plot(diag.training_ratio,y,marker='s',ls='none',ms=6.2,mfc='white',mec=slate,mew=.95,label='Training mean',zorder=3)
    e.set(xlabel='Gain / jacket-force increment',xlim=(0.,1.0),xticks=np.linspace(0,1,6))
    legend(e,2,.435,1.04,handlelength=.96)
    t=diag.error_share_pct
    f.barh(y,t,color=blue,zorder=3,height=.61)
    for j,h in enumerate(t):
        f.text(h+1.2,j,format(h,'.2f'),va='center',ha='left',fontsize=8.85)
    f.set(xlim=(0,99),xticks=[0,20,40,60,80],xlabel='Share of total absolute error (%)')
    f.barh([],[],color=blue,label='Mean-ratio rule, 48 pairs')
    legend(f,1,.435,1.04)
    return fig

def transitions():
    fig=book(515,[2,167,345])
    a=ax(fig,64,23,195,107)
    b=ax(fig,336,23,194,107)
    c=ax(fig,78,197,181,117)
    d=ax(fig,341,197,189,117)
    e=ax(fig,41,379,214,104)
    f=ax(fig,316,379,213,104)
    x=read('decision_transitions')
    x=x[(x.model==M)&(x.step=='screen_to_additive')]
    states=['minimum','excess','insufficient','rejected']
    ylab=['Minimum','Excess','Insufficient','Rejected']
    for j,axis in enumerate([a,b]):
        tab=x[x.levels==j+2]
        z=tab.pivot(index='before',columns='after',values='share_pct').loc[states,states]
        heat(axis,z,ylab,['Min.','Excess','Insuf.','Reject'],dec=2,scheme='teal',mx=65.,sz=8.9)
        axis.set_xlabel('After shift, '+['two','three'][j]+' levels (%)')
        axis.set_ylabel('Screen only')
    m=read('mechanical_slopes')
    s=read('infeasible_by_source')
    for axis,df,key,cols,labels in [(c,m,'omitted',['Mechanical_calibrated','Mean_ratio'],['Least squares','Mean ratio']),(d,s,'source',['screen','additive'],['Screen','Additive'])]:
        y=np.arange(len(df))
        v1,v2=[df[k].to_numpy() for k in cols]
        axis.hlines(y,np.minimum(v1,v2),np.maximum(v1,v2),lw=1.4,color='#95A9B6')
        for i,v in enumerate([v1,v2]):
            axis.plot(v,y,ls='none',mfc=['white',teal][i],marker=['o','s'][i],mec=[slate,teal][i],mew=1,ms=[6,4.1][i],label=labels[i])
        labs=[SHORT[z] for z in df[key]]
        if axis is d:labs=[short+' ('+str(k)+')' for short,k in zip(labs,s.requests)]
        axis.set(yticks=y,yticklabels=labs,ylim=(len(y)-.5,-.5))
        if axis is c:axis.set(xlim=(.19,.72),xticks=np.arange(.2,.71,.1),xlabel='Gain coefficient from other sources')
        else:axis.set(xlim=(-3.3,103.3),xticks=range(0,101,20),xlabel='Correct rejection (%)')
        guide(axis)
        legend(axis,2,.43,1.07,handlelength=.99)
    v=read('local_bands')
    for axis,key,yl in [(e,'met_below','Demand met below peak (%)'),(f,'correct_reject_above','Correct rejection above peak (%)')]:
        for rule,col,marker,lab in [(SCR,slate,'s','Screen'),(ADD,orange,'o','Additive'),(RAT,teal,'D','Mean ratio')]:
            k=v[v.rule==rule].sort_values('width_pct')
            axis.plot(k.width_pct,k[key],lw=1.12,ls=['--','-','-.'][[SCR,ADD,RAT].index(rule)],c=col,ms=7 if rule==SCR else 4.5,marker=marker,mfc='white' if rule==SCR else col,mec=slate if rule==SCR else 'white',mew=.9 if rule==SCR else .55,label=lab)
        axis.set(xticks=[5,10,20],xlim=(4,21),xlabel='Band width (% of maximum capacity)',ylabel=yl)
        axis.set(ylim=(0,100),yticks=range(0,101,20))
        guide(axis,'y')
        legend(axis,3,.48,1.09,handlelength=1.6,columnspacing=.8)
    return fig


def bound():
    fig=book(498,[2,172,333])
    a=ax(fig,40,32,215,108)
    b=ax(fig,312,32,218,108)
    c=ax(fig,39,202,216,100)
    d=ax(fig,349,202,179,100)
    e=ax(fig,39,364,216,101)
    f=ax(fig,317,364,213,101)
    obs=read('selection_floor_by_group')
    obs=obs[(obs.arm=='original')&(obs.rule==ADD)]
    v=read('selection_floor')
    ci=read('selection_floor_intervals')
    ss=['Hu','Lu','Mohammed2025','Ostrowski2020','Xiong']
    a.plot([0,350],[0,350],lw=.9,ls='--',color=C0)
    b.plot([0,80],[0,80],lw=.9,ls='--',color=C0)
    a.set(xlim=(0,350),ylim=(0,350),xticks=[0,100,200,300],yticks=[0,100,200,300],xlabel='Measured upper gain (kN)',ylabel='Predicted upper gain (kN)')
    b.set(xlim=(-2,80),ylim=(-3,80),xticks=range(0,81,20),yticks=range(0,81,20),xlabel='Lower bound (%)',ylabel='Unmet after calibration (%)')
    for s in ss:
        r=obs[obs.source==s]
        for axis,x,y in [(a,r.actual_upper_gain,r.predicted_upper_gain),(b,r.floor_pct,r.loss_pct)]:
            icon(axis,s,x,y,s in ('Hu','Mohammed2025','Ostrowski2020'))
    for axis in (a,b):
        guide(axis,'both')
        legend(axis,3,.48,1.055,handlelength=1.)
    o=one(obs,source='Ostrowski2020')
    x=np.linspace(-280,330,800)
    x=np.sort(np.r_[x,o.shift_kN,o.lower_kN,o.upper_kN])
    mid=o.m_kN-o.upper_kN+x
    hi=o.h_kN-o.lower_kN+x
    ins=100*np.maximum(0,np.minimum(mid,o.h_kN)-o.m_kN)/o.span_kN
    rej=100*np.maximum(0,o.h_kN-np.maximum(o.b_kN,np.maximum(mid,hi)))/o.span_kN
    c.plot(x,ins,lw=1.05,ls='-.',c=D[2],label='Insufficient')
    c.plot(x,rej,lw=1.05,ls='--',c=slate,label='Rejected')
    c.plot(x,ins+rej,lw=1.45,c=ink,label='Total')
    c.axvline(o.shift_kN,c=orange,ls=':',lw=.92)
    c.plot(o.shift_kN,o.loss_pct,ls='none',ms=5.1,c=orange,marker='o',label='First-level shift')
    c.plot([o.upper_kN,o.lower_kN],[o.floor_pct]*2,c=teal,lw=2.25)
    c.set(xlim=(-280,330),ylim=(-2,57),xticks=[-250,-125,0,125,250],yticks=[0,10,20,30,40,50],xlabel='Common shift in capacity (kN)',ylabel='Unmet interval (%)')
    legend(c,2,.46,1.04)
    guide(c,'y')
    for curve,lab,mark,color,delta in [('floor_pct','Bound','o',teal,-.15),('loss_pct','Actual','s',slate,.15)]:
        vi=ci.set_index('rule').loc[[r+'_additive' for r in MOD]+[RAT,'Mechanical_calibrated','Mechanical_unfitted']]
        vals=vi[curve].to_numpy()
        er=np.array([vals-vi[curve+'_low'].to_numpy(),vi[curve+'_high'].to_numpy()-vals])
        d.errorbar(vals,np.arange(7)+delta,xerr=er,fmt=mark,lw=.95,capthick=.78,capsize=1.9,c=color,ms=4.,label=lab)
    d.set(yticks=np.arange(7),yticklabels=['Raw GPR','Mem. GPR','Raw KRR','Mem. KRR','Mean ratio','Fitted slope','Unit slope'],ylim=(6.48,-.48),xlim=(-3,92),xticks=range(0,81,20),xlabel='Unmet interval (%)')
    guide(d)
    legend(d,2,.46,1.065)
    for axis,metric,lab in [(e,'floor_pct','Lower bound (%)'),(f,'distance_pct','Unmet share above bound (pp)')]:
        for j,model in enumerate(MOD):
            val=v[v.rule==model+'_additive']
            for i,arm in enumerate(['original','search_only','fold_only','both']):
                y=val[val.arm==arm].sort_values('rep')[metric]
                x=i+(j-1.5)*.20
                if i:axis.vlines(x,min(y),max(y),lw=.87,color=MC[j])
                xx=x+np.linspace(-.05,.05,4) if i else x
                axis.plot(xx,y,ls='none',marker=MK[j],color=MC[j],mec='white',mew=.45,ms=4.6 if i else 6.,label=ML[j] if not i else None)
        axis.set(xticks=range(4),xticklabels=['Base','Search','Folds','Both'],xlim=(-.51,3.51),ylabel=lab)
        guide(axis,'y')
        legend(axis,2,.47,1.065,handlelength=1.0)
    return fig


CAPTIONS = {'7': 'Gains between adjacent jacket thicknesses under source holdout. (a) Predicted and measured gains for membrane GPR. (b) Gain MAE by source with pair counts. (c) Measured gain versus jacket-force increment in Eq. (25). Diagonals mark equality. (d) Signed gain error for membrane GPR versus thickness increment. (e) Endpoint MAE, same-sign overlap and gain MAE for raw and membrane GPR. (f) Membrane minus raw MAE for 37 pairs, weighted by pair, group or source. The last comparison keeps the pairs fixed and adds five training sources.', '12': 'Jacket selection under source holdout. (a) Intermediate gains relative to total measured gain, with predictions clipped to the attainable interval. (b) Demand fractions by source for 16 three-level groups. Both panels use additive membrane GPR. (c) Outcomes for uniform demand between the lowest and highest measured means. (d) Demand met by number of levels. (e) Correct rejection above the highest mean on the demand grid. (f) Additive membrane GPR minus screening or the mean-ratio rule in percentage points (pp), with paired 95% intervals from 50,000 resamples. Groups within sources and sources receive equal weight. The two- and three-level strata contain four and five sources, respectively. Above-range demands occur in three and five sources.', 'S20': 'Training composition and tuning sensitivity. (a), (b) Membrane minus raw endpoint and gain MAEs for 37 pairs under all 32 subsets of five added sources. Opposite signs indicate a reversal. (c) Capacity MAPE on 115 tests. (d) Gain MAE on 48 pairs. (e) Thinnest sufficient choices after additive calibration across 32 groups. Points show the base fit and four settings per change. Lines span their ranges. (f) Counts of first places among 12 settings. Selection uses source-weighted continuous intervals for attainable demand and the grid for correct rejection above the measured range.', 'S21': 'Transfer and source effects in gain prediction. Panels (a)–(d) use fits to 79 original tests. (a) Capacity MAPE by additional source. (b) Gain MAE with adjacent pair counts. Dashes denote no matched pair. (c) Membrane minus raw KRR gain MAE at the base setting and under search, fold and joint changes. (d) Source-weighted selection outcomes over complete attainable intervals for six groups in four sources. Kernel predictors use additive calibration. Both gain coefficients use 37 original pairs. (e) Measured mean ratio and mean fitted to the other eight sources under expanded source holdout. (f) Each source’s share of total absolute gain error for the mean-ratio rule on 48 pairs.', 'S22': 'Consequences of shifting the thicker predictions. (a), (b) Joint demand shares before and after additive calibration of membrane GPR in 16 two-level and 16 three-level groups. Rows give screening outcomes and columns give calibrated outcomes. Each matrix sums to 100% before rounding. (c) Coefficients with the named source omitted. (d) Correct rejection by source with above-range grid counts. (e), (f) Demand met below and correctly rejected above the largest measured mean in continuous bands for all 32 groups. Each source carries equal weight.', 'S23': 'Separating gain error from the position of the common shift. (a) Measured and predicted gains between the two thickest jackets. (b) Minimum and actual unmet shares. Diagonals mark equality. (c) Unmet demand in the Ostrowski group as the shift varies. Shading marks the minimum. Panels (a)–(c) use source-held-out membrane GPR. (d) Source-weighted means and 95% percentile intervals from 50,000 paired source and group resamples for 16 groups. (e), (f) Bound and excess unmet share for the base fit and 12 tuning perturbations. Lines span the ranges of four settings per change.'}

def save(fig,dest):
    dest.parent.mkdir(exist_ok=True,parents=True)
    name=dest.name.split('_')[0][3:]
    if ROOT in dest.parents:
        dest.with_name(dest.name+'_caption.txt').write_text(CAPTIONS[name]+'\n',encoding='utf8')
    fig.canvas.draw()
    fig.savefig(dest.with_suffix('.pdf'),facecolor='white')
    with dest.with_suffix('.mpl.pkl').open('wb')as fp:pickle.dump(fig,fp,protocol=5)
    plt.close(fig)

def publish(folder):
    save(gains(),folder/'Main/Fig7_engineering_gains')
    save(demand(),folder/'Main/Fig12_continuous_demand')
    save(perturb(),folder/'Supplement/FigS20_training_sensitivity')
    save(transfer(),folder/'Supplement/FigS21_fixed_transfer')
    save(transitions(),folder/'Supplement/FigS22_decision_mechanism')
    save(bound(),folder/'Supplement/FigS23_shift_bound')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'Figures')
    publish(p.parse_args().output)

