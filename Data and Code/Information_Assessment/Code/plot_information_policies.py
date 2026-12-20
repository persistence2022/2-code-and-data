from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Code'))
from journal_graphics import apply_style
import pickle
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parents[1]
RESULT=ROOT/'Results';OUT=ROOT/'Figures';OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'Times New Roman','font.size':8.4,'axes.labelsize':8.5,
 'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.65,'lines.linewidth':1.05,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'custom',
 'mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic',
 'mathtext.bf':'Times New Roman:bold','savefig.facecolor':'white'})
MODELS=['GPR_Raw_N','GPR_Membrane6_N','KRR_Raw_N','KRR_Membrane6_N']
COLORS=dict(zip(MODELS,['#24669B','#C86636','#6D7890','#3E917D']))
LABELS=dict(zip(MODELS,['GPR raw','GPR membrane','KRR raw','KRR membrane']))
GOOD='#3A927E';BAD='#CF7553';REJECT='#CBD2D8';DARK='#253644'
POLICIES=[m+'_'+c for m in MODELS for c in ['additive','proportional']]+['Mechanical_calibrated','Mechanical_unfitted']
summary=pd.read_csv(RESULT/'policy_summary.csv',float_precision='round_trip')
focus=summary[(summary.scope=='all')&(summary.weighting=='source_equal')&(summary.evaluation_domain=='nontrivial_feasible')].set_index('policy')
pair=pd.read_csv(RESULT/'comparison_paired_contrasts.csv',float_precision='round_trip')
beta=pd.read_csv(RESULT/'mechanical_fit_coefficients.csv',float_precision='round_trip')
data=[]
def record(panel,scope,policy,metric,value,lo=np.nan,hi=np.nan,source='',count=np.nan):
    data.append(dict(panel=panel,scope=scope,policy=policy,metric=metric,value=value,lower=lo,upper=hi,source=source,count=count))

fig,axes=plt.subplots(3,2,figsize=(17.5/2.54,23.0/2.54))
fig.subplots_adjust(left=.165,right=.98,top=.944,bottom=.130,hspace=.52,wspace=.80)
for ax in axes.flat:
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#76828B')
    ax.tick_params(width=.55,length=3,color='#76828B',pad=3)
    ax.set_axisbelow(True);ax.xaxis.grid(True,color='#E9EDF0',lw=.55)
for index,ax in enumerate(axes.flat):
    box=ax.get_position()
    fig.text(box.x0-.145,box.y1+.014,'('+chr(97+index)+')',fontweight='bold',fontsize=11,color='#132633')


ax=axes[0,0];y=np.arange(10);left=np.zeros(10)
for metric,color,label in [('adequate_selection',GOOD,'Adequate'),('insufficient_selection',BAD,'Insufficient'),('rejected',REJECT,'Rejected')]:
    v=100*focus.loc[POLICIES,metric].to_numpy()
    ax.barh(y,v,left=left,height=.68,color=color,edgecolor='white',linewidth=.3)
    for i,value in enumerate(v):
        if value>=12:ax.text(left[i]+value/2,i,f'{value:.1f}',ha='center',va='center',fontsize=7.0,color='white' if metric!='rejected' else DARK)
        record('a','all',POLICIES[i],metric,value)
    left+=v
short=[]
for policy in POLICIES:
    if policy.startswith('Mechanical'):short.append('Mechanical fit' if policy.endswith('calibrated') else r'Mechanical $\beta_{\Delta}=1$')
    else:
        m,method=policy.rsplit('_',1);short.append(LABELS[m].replace('membrane','mem.')+('  A' if method=='additive' else '  P'))
ax.set(yticks=y,yticklabels=short,xlim=(0,100),xticks=[0,25,50,75,100],xlabel='Requests (%)')
ax.invert_yaxis();ax.tick_params(axis='y',length=0)


ax=axes[0,1]
for i,m in enumerate(MODELS):
    row=pair[(pair.scope=='all')&(pair.left==m+'_proportional')&(pair.metric=='adequate_selection')].iloc[0]
    point,lo,hi=100*np.array([row.point,row.percentile_2_5,row.percentile_97_5])
    ax.errorbar(point,i,xerr=[[point-lo],[hi-point]],fmt='o',ms=4,color=COLORS[m],elinewidth=1.1,capsize=2.4)
    record('b','all',m,'adequate_selection_difference_pp',point,lo,hi)
ax.axvline(0,color='#6D7880',lw=.75,ls=(0,(3,2)))
ax.set(yticks=np.arange(4),yticklabels=[LABELS[m].replace('membrane','mem.') for m in MODELS],xlim=(-8.5,10.5),xticks=[-8,-4,0,4,8],xlabel='P − A adequate selections (pp)')
ax.invert_yaxis();ax.tick_params(axis='y',length=0)


ax=axes[1,0]
primary=['GPR_Membrane6_N','GPR_Raw_N']
for i,m in enumerate(primary):
    for metric,offset,color,marker in [('adequate_selection',-.11,GOOD,'o'),('insufficient_selection',.11,BAD,'s')]:
        row=pair[(pair.scope=='all')&(pair.role=='primary')&(pair.left==m+'_additive')&(pair.metric==metric)].iloc[0]
        point,lo,hi=100*np.array([row.point,row.percentile_2_5,row.percentile_97_5])
        ax.errorbar(point,i+offset,xerr=[[point-lo],[hi-point]],fmt=marker,ms=4,color=color,elinewidth=1.1,capsize=2.4)
        record('c','all',m+'_additive_minus_Mechanical_calibrated',metric+'_difference_pp',point,lo,hi)
ax.axvline(0,color='#6D7880',lw=.75,ls=(0,(3,2)))
ax.set(yticks=[0,1],yticklabels=['GPR mem. A','GPR raw A'],xlim=(-4,52),xticks=[0,10,20,30,40,50],ylim=(1.55,-.55),xlabel='Kernel − calibrated mechanical (pp)')
ax.tick_params(axis='y',length=0)
ax.legend([Line2D([0],[0],marker='o',color=GOOD,lw=1,ms=4),Line2D([0],[0],marker='s',color=BAD,lw=1,ms=4)],['Adequate','Insufficient'],frameon=False,ncol=1,fontsize=7.5,loc='upper left',bbox_to_anchor=(.0,1.04),borderaxespad=0,handlelength=1.2)


ax=axes[1,1]
source_label={'DengLi':'Deng / Li','Mohammed2025':'Mohammed','Ostrowski2020':'Ostrowski','Wei2014':'Wei'}
for i,row in enumerate(beta.itertuples(index=False)):
    ax.plot([0,row.beta],[i,i],color='#CAD6DE',lw=1.3)
    ax.scatter(row.beta,i,c='#405E73',s=20,zorder=3)
    ax.text(row.beta+.020,i,f'{row.beta:.4f}',va='center',fontsize=7.2,color=DARK)
    record('d','all','Mechanical_calibrated','beta',row.beta,source=row.held_out_source,count=row.training_sources)
ax.set(yticks=np.arange(len(beta)),yticklabels=[source_label.get(s,s) for s in beta.held_out_source],xlim=(0,.72),xticks=[0,.2,.4,.6],xlabel=r'Source-omission coefficient, $\beta_{\Delta}$')
ax.invert_yaxis();ax.tick_params(axis='y',length=0)
ax.text(.98,1.045,r'$n_{\mathrm{s}}=8$ training sources per fit',transform=ax.transAxes,ha='right',fontsize=7.2,color=DARK)


ax=axes[2,0]
for i,formula in enumerate(['Ding2018','Hassanein2023','Tao2007']):
    part=summary[(summary.scope==formula)&(summary.weighting=='source_equal')&(summary.evaluation_domain=='nontrivial_feasible')].set_index('policy')
    for metric,color,offset in [('adequate_selection',GOOD,-.12),('insufficient_selection',BAD,.12)]:
        points=[100*part.loc[formula+'_'+method,metric] for method in ['additive','proportional']]
        ax.plot(points,[i+offset]*2,color=color,lw=1)
        for j,(method,value) in enumerate(zip(['additive','proportional'],points)):
            ax.scatter(value,i+offset,s=23,facecolors='white' if j==0 else color,edgecolors=color,lw=.9,zorder=4)
            record('e',formula,formula+'_'+method,metric,value)
ax.set(yticks=[0,1,2],yticklabels=['Ding','Hassanein','Tao'],xlim=(-5,100),xticks=[0,25,50,75,100],ylim=(2.55,-.55),xlabel='Requests within matched scope (%)')
ax.tick_params(axis='y',length=0)
ax.legend([Line2D([0],[0],marker='o',mfc='white',mec=DARK,lw=0,ms=4),Line2D([0],[0],marker='o',mfc=DARK,mec=DARK,lw=0,ms=4)],['A','P'],frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.12),fontsize=7.5,columnspacing=1.2,handletextpad=.3)


ax=axes[2,1]
for m in MODELS:
    rows=focus.loc[[m+'_additive',m+'_proportional']]
    x=100*rows.adequate_selection.to_numpy();y=100*rows.insufficient_selection.to_numpy()
    ax.plot(x,y,color=COLORS[m],lw=.8,alpha=.8)
    for j,method in enumerate(['additive','proportional']):
        ax.scatter(x[j],y[j],s=28,marker='o' if j==0 else '^',facecolor='white' if j==0 else COLORS[m],edgecolor=COLORS[m],lw=.9,zorder=3)
        record('f','all',m+'_'+method,'adequate_selection_percent',x[j])
        record('f','all',m+'_'+method,'insufficient_selection_percent',y[j])
for policy,label,offset in [('Mechanical_calibrated',r'$\beta_{\Delta}^{(-s)}$',(7,-14)),('Mechanical_unfitted',r'$\beta_{\Delta}=1$',(-25,10))]:
    row=focus.loc[policy];x=100*row.adequate_selection;y=100*row.insufficient_selection
    ax.scatter(x,y,s=33,marker='D',facecolor=DARK,edgecolor='white',lw=.5,zorder=4)
    ax.annotate(label,(x,y),xytext=offset,textcoords='offset points',fontsize=8,color=DARK)
    record('f','all',policy,'adequate_selection_percent',x);record('f','all',policy,'insufficient_selection_percent',y)
ax.set(xlim=(37,87),ylim=(0,21),xticks=[40,50,60,70,80],yticks=[0,5,10,15,20],xlabel='Adequate selections (%)',ylabel='Insufficient selections (%)')
ax.yaxis.grid(True,color='#E9EDF0',lw=.55)
ax.text(.03,.97,'○ A   ▲ P',transform=ax.transAxes,ha='left',va='top',fontsize=7.4,color=DARK)

fig.legend([Patch(facecolor=GOOD),Patch(facecolor=BAD),Patch(facecolor=REJECT)],['Adequate','Insufficient','Rejected'],loc='upper center',bbox_to_anchor=(.52,.994),frameon=False,ncol=3,fontsize=8.3,columnspacing=1.8,handlelength=1.2)
fig.legend([Line2D([0],[0],color=COLORS[m],marker='o',lw=1,ms=3) for m in MODELS],[LABELS[m] for m in MODELS],loc='lower center',bbox_to_anchor=(.52,.014),frameon=False,ncol=2,fontsize=8.0,columnspacing=1.4,handlelength=1.3)
fig.text(.52,.057,'A: additive calibration    P: proportional calibration',ha='center',fontsize=8.0,color=DARK)
apply_style(fig,'Information_matched_policies',OUT)
fig.savefig(OUT/'Information_matched_policies.pdf')
with (OUT/'Information_matched_policies.mpl.pkl').open('wb') as f:pickle.dump(fig,f,pickle.HIGHEST_PROTOCOL)
pd.DataFrame(data).to_csv(OUT/'Information_matched_policies_plot_data.csv',index=False)
print(OUT/'Information_matched_policies.pdf')
