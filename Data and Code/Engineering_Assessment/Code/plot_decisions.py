from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Code'))
from journal_graphics import apply_style
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE=Path(__file__).resolve().parents[1]
OUT=HERE/'Figures'
OUT.mkdir(exist_ok=True)
DATA=HERE/'Results/Assessment'
cfg=json.loads((HERE/'Config/decision_config.json').read_text(encoding='utf-8'))
models=cfg['models']
policies=models+cfg['diagnostic_policies']
names={'GPR_Raw_N':'GPR raw','GPR_Membrane6_N':'GPR membrane','KRR_Raw_N':'KRR raw','KRR_Membrane6_N':'KRR membrane','Always_lowest':'Smallest jacket','Always_largest':'Largest jacket'}
modelcolors={'GPR_Raw_N':'#24669B','GPR_Membrane6_N':'#C86636','KRR_Raw_N':'#6D7890','KRR_Membrane6_N':'#3E917D','Always_lowest':'#969BA0','Always_largest':'#505963'}
metrics=['exact_adequate_selection','excess_adequate_selection','insufficient_selection','rejected']
outcolors=['#167D71','#B9D9CC','#CE714E','#CCD1D6']
outnames=['Exact adequate','Adequate, excess jacket','Insufficient','Rejected']
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.65,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
summary=pd.read_csv(DATA/'decision_summary.csv')
source=pd.read_csv(DATA/'decision_by_source.csv')
paired=pd.read_csv(DATA/'joint_paired_contrasts.csv')
focus=summary[(summary.weighting=='source_equal')&(summary.evaluation_domain=='nontrivial_feasible')].set_index(['scenario','policy'])
plotrecords=[]


def finish_axis(ax,label):
    ax.text(-.13,1.04,'('+label+')',transform=ax.transAxes,fontsize=11,fontweight='bold',ha='left',va='bottom')
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=3,width=.6)


def stack(ax,scenario,order,label):
    values=focus.loc[[(scenario,p) for p in order],metrics].to_numpy()*100
    left=np.zeros(len(order))
    for i,(metric,color) in enumerate(zip(metrics,outcolors)):
        ax.barh(np.arange(len(order)),values[:,i],left=left,color=color,height=.69,edgecolor='white',linewidth=.55)
        for j,value in enumerate(values[:,i]):
            if value>=6:
                ax.text(left[j]+value/2,j,f'{value:.1f}',ha='center',va='center',fontsize=7.5,color='white' if i in [0,2] else '#25313A')
            plotrecords.append(dict(panel=label,scenario=scenario,policy=order[j],metric=metric,value_percent=value))
        left+=values[:,i]
    ax.set(yticks=np.arange(len(order)),yticklabels=[names[p] for p in order],xlim=(0,100),xticks=[0,25,50,75,100],xlabel='Source-equal requests (%)')
    ax.invert_yaxis()
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0)
    finish_axis(ax,label)


def save(fig,name):
    apply_style(fig,name,OUT)
    fig.savefig(OUT/(name+'.pdf'),bbox_inches=None)
    fig.savefig(OUT/(name+'.svg'),bbox_inches=None)
    with (OUT/(name+'.mpl.pkl')).open('wb') as handle:
        pickle.dump(fig,handle,protocol=5)
    plt.close(fig)


sources=sorted(source.source.unique())
heat=np.array([[float(source[(source.source==s)&(source.scenario==scenario)&(source.policy==model)&(source.evaluation_domain=='nontrivial_feasible')].insufficient_selection.iloc[0])*100 for scenario in ['descriptor_only','anchored_matched'] for model in models] for s in sources])
fig,axes=plt.subplots(3,2,figsize=(9.2,9.5))
ax=axes[0,0]
levels=pd.read_csv(HERE/'Results/Primary/candidate_level_predictions.csv')
example=levels[(levels.source=='Ostrowski2020')&(levels.model=='GPR_Raw_N')].sort_values('Tf_mm')
x=example.Tf_mm.to_numpy()
observed=example.observed_mean_kN.to_numpy()
direct=example.predicted_mean_kN.to_numpy()
conditioned=observed[0]+direct-direct[0]
demand=1.5*example.nominal_capacity_kN.iloc[0]
ax.plot(x,observed,'o-',color='#25313A',lw=1.1,ms=4,label='Observed mean')
ax.plot(x,direct,'s--',color='#33658A',lw=1,ms=4,label='Descriptor prediction')
ax.plot(x,conditioned,'D-',color='#167D71',lw=1,ms=4,label='First-level conditioned')
ax.axhline(demand,color='#CE714E',ls=':',lw=1.1,label=r'Demand: $1.50N_{\mathrm{nom}}$')
ax.set(xlabel=r'Total jacket thickness, $T_{\mathrm{f}}$ (mm)',ylabel='Mean peak capacity (kN)',xticks=x,xlim=(.14,.53),ylim=(2000,3450))
ax.legend(frameon=False,fontsize=7.5,loc='upper left',ncol=2,columnspacing=.8,handlelength=1.7)
ax.annotate('Observed minimum',xy=(x[1],observed[1]),xytext=(.19,3010),fontsize=7.5,arrowprops={'arrowstyle':'-','lw':.6,'color':'#68747E'})
ax.annotate('Conditioned choice',xy=(x[2],conditioned[2]),xytext=(.35,2230),fontsize=7.5,arrowprops={'arrowstyle':'-','lw':.6,'color':'#68747E'})
ax.text(.98,.05,'Descriptor decision: reject',transform=ax.transAxes,ha='right',fontsize=7.5,color='#33658A')
finish_axis(ax,'a')
stack(axes[0,1],'descriptor_only',models,'b')
stack(axes[1,0],'anchored_matched',models,'c')
ax=axes[1,1]
transitions=pd.read_csv(DATA/'threshold_transitions_source_equal.csv').set_index('policy').loc[models]
keys=['insufficient_to_adequate','rejected_to_adequate','adequate_to_insufficient','adequate_to_rejected']
col=['#167D71','#8BC2B4','#CE714E','#D8AE9E']
positive=np.zeros(4)
negative=np.zeros(4)
for i,key in enumerate(keys):
    values=100*transitions[key].to_numpy()
    if i<2:
        ax.barh(np.arange(4),values,left=positive,height=.65,color=col[i],edgecolor='white',lw=.4)
        positive+=values
    else:
        ax.barh(np.arange(4),-values,left=negative,height=.65,color=col[i],edgecolor='white',lw=.4)
        negative-=values
ax.scatter(transitions.net_adequacy_change*100,np.arange(4),marker='D',s=20,c='#25313A',zorder=4)
ax.axvline(0,color='#78848D',lw=.7)
ax.set(yticks=np.arange(4),yticklabels=[names[m] for m in models],xlim=(-12,65),xlabel='Threshold transitions (percentage points)')
ax.invert_yaxis()
ax.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(col,['Insufficient → adequate','Rejected → adequate','Adequate → insufficient','Adequate → rejected'])]+[Line2D([0],[0],marker='D',color='#25313A',lw=0,label='Net adequate change')],frameon=False,fontsize=7,loc='lower center',bbox_to_anchor=(.5,1.03),ncol=2,columnspacing=.8,handlelength=1.2)
finish_axis(ax,'d')
ax=axes[2,0]
for index,model in enumerate(models):
    for metric,offset,marker,color in [('adequate_selection',-.13,'o','#167D71'),('insufficient_selection',.13,'s','#CE714E')]:
        row=paired[(paired.comparison=='same_demand_anchored_minus_descriptor')&(paired.policy==model)&(paired.metric==metric)].iloc[0]
        ax.errorbar(100*row.point,index+offset,xerr=[[100*(row.point-row.percentile_2_5)],[100*(row.percentile_97_5-row.point)]],fmt=marker,color=color,markersize=4,capsize=2,elinewidth=.8)
ax.axvline(0,color='#87919A',lw=.7)
ax.set(yticks=np.arange(4),yticklabels=[names[m] for m in models],xlabel='Conditioned − descriptor-only (percentage points)',xlim=(-85,85))
ax.invert_yaxis()
ax.legend(handles=[Line2D([0],[0],color='#167D71',marker='o',lw=1,label='Adequate'),Line2D([0],[0],color='#CE714E',marker='s',lw=1,label='Insufficient')],frameon=False,loc='lower center',bbox_to_anchor=(.5,1.03),ncol=2,fontsize=8)
finish_axis(ax,'e')
ax=axes[2,1]
for model in models+['Always_largest']:
    for scenario in ['descriptor_only','anchored_matched']:
        row=focus.loc[(scenario,model)]
        ax.scatter(row.adequate_selection*100,row.adequate_excess_Tf_mm,s=40,c=modelcolors[model] if scenario=='anchored_matched' else 'white',edgecolors=modelcolors[model],linewidths=1.2,marker='D' if model=='Always_largest' else 'o',zorder=3)
    if model in models:
        a=focus.loc[('descriptor_only',model)]
        b=focus.loc[('anchored_matched',model)]
        ax.plot([a.adequate_selection*100,b.adequate_selection*100],[a.adequate_excess_Tf_mm,b.adequate_excess_Tf_mm],color=modelcolors[model],lw=.8,alpha=.6)
ax.set(xlabel='Adequate selections (%)',ylabel='Excess jacket thickness (mm)',xlim=(10,105),ylim=(0,.085))
ax.grid(axis='y',color='#E5E9EC',lw=.5)
ax.legend(handles=[Line2D([0],[0],color=modelcolors[m],marker='o',lw=.8,label=names[m]) for m in models],frameon=False,fontsize=7.5,loc='upper left',ncol=2,columnspacing=.9)
ax.text(.03,.78,'Open: descriptors  |  Filled: known first level',transform=ax.transAxes,fontsize=7.4)
ax.annotate('Largest jacket',xy=(100,focus.loc[('descriptor_only','Always_largest'),'adequate_excess_Tf_mm']),xytext=(71,.054),fontsize=7.5,arrowprops={'arrowstyle':'-','lw':.6})
finish_axis(ax,'f')
fig.legend([Patch(facecolor=c) for c in outcolors],outnames,loc='upper center',bbox_to_anchor=(.51,.999),ncol=4,frameon=False,fontsize=9,columnspacing=1.4)
fig.subplots_adjust(left=.13,right=.98,bottom=.07,top=.93,wspace=.43,hspace=.66)
save(fig,'Engineering_decision_mechanism')
example.assign(conditioned_prediction_kN=conditioned,demand_kN=demand).to_csv(OUT/'selection_example_data.csv',index=False)

fig,axs=plt.subplots(2,2,figsize=(9.2,7.1))
ax=axs[0,0]
coverage=pd.read_csv(DATA/'demand_domain_coverage.csv')
coverage=coverage[coverage.scenario=='descriptor_only'].groupby(['source','truth_domain']).requests.sum().unstack(fill_value=0).reindex(sources)
domains=['lowest_level_sufficient','nontrivial_feasible','infeasible']
domain_colors=['#B9D9CC','#33658A','#CCD1D6']
left=np.zeros(len(sources))
for domain,color in zip(domains,domain_colors):
    vals=coverage[domain].to_numpy()
    ax.barh(np.arange(len(sources)),vals,left=left,height=.7,color=color,edgecolor='white',lw=.4)
    for i,value in enumerate(vals):
        if value>=10:
            ax.text(left[i]+value/2,i,str(value),ha='center',va='center',fontsize=7,color='white' if domain=='nontrivial_feasible' else '#27323A')
    left+=vals
ax.set(yticks=np.arange(len(sources)),yticklabels=[s.replace('2014','').replace('2025','').replace('2020','') for s in sources],xlabel='Group–demand cases',xlim=(0,left.max()*1.02))
ax.invert_yaxis()
ax.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(domain_colors,['First level sufficient','Nontrivial feasible','No candidate sufficient'])],loc='lower center',bbox_to_anchor=(.5,1.03),ncol=1,frameon=False,fontsize=8)
finish_axis(ax,'a')
ax=axs[0,1]
im=ax.pcolormesh(np.arange(9)-.5,np.arange(len(sources)+1)-.5,heat,cmap='YlOrBr',vmin=0,vmax=100,shading='flat',rasterized=False)
ax.set(xlim=(-.5,7.5),ylim=(len(sources)-.5,-.5))
for i in range(len(sources)):
    for j in range(8):
        ax.text(j,i,f'{heat[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if heat[i,j]>65 else '#272E35')
ax.axvline(3.5,color='white',lw=3)
ax.set(yticks=np.arange(len(sources)),yticklabels=[s.replace('2014','').replace('2025','').replace('2020','') for s in sources],xticks=np.arange(8),xticklabels=['GPR\nraw','GPR\nmem','KRR\nraw','KRR\nmem']*2)
ax.text(.25,-.27,'Descriptors',transform=ax.transAxes,ha='center',fontsize=9)
ax.text(.75,-.27,'Known first level',transform=ax.transAxes,ha='center',fontsize=9)
ax.tick_params(length=0)
finish_axis(ax,'b')
cbar=fig.colorbar(im,ax=ax,fraction=.035,pad=.025,ticks=[0,50,100])
cbar.solids.set_rasterized(False)
cbar.set_label('Insufficient requests (%)',fontsize=8)
stack(axs[1,0],'known_first_level',policies,'c')
ax=axs[1,1]
for i,model in enumerate(models):
    for scenario,dense,offset,marker,color in [('descriptor_only','descriptor_dense',-.12,'o','#33658A'),('anchored_matched','anchored_matched_dense',.12,'s','#167D71')]:
        difference=100*(focus.loc[(dense,model),'adequate_selection']-focus.loc[(scenario,model),'adequate_selection'])
        ax.scatter(difference,i+offset,marker=marker,c=color,s=27)
ax.axvline(0,color='#87919A',lw=.7)
ax.set(yticks=np.arange(4),yticklabels=[names[m] for m in models],xlabel='Grid refinement effect (percentage points)',xlim=(-3.2,3.2))
ax.invert_yaxis()
ax.legend(handles=[Line2D([0],[0],color='#33658A',marker='o',lw=0,label='Descriptors'),Line2D([0],[0],color='#167D71',marker='s',lw=0,label='Known first level')],frameon=False,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.03),ncol=2)
finish_axis(ax,'d')
fig.legend([Patch(facecolor=c) for c in outcolors],outnames,loc='lower center',bbox_to_anchor=(.5,.005),ncol=4,frameon=False,fontsize=8.5,columnspacing=1.3)
fig.subplots_adjust(left=.13,right=.98,bottom=.12,top=.87,wspace=.43,hspace=.7)
save(fig,'Engineering_decision_diagnostics')
