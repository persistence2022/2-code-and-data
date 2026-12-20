from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Code'))
from journal_graphics import apply_style
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Times New Roman','font.size':8,
 'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,
 'axes.linewidth':.65,'lines.linewidth':1.4,'axes.labelsize':8.5,
 'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.3,
 'savefig.facecolor':'white'})
BLUE='#25618A';TEAL='#278F85';ORANGE='#CE6A35';GREY='#B5BEC6';BLACK='#263743'
fig,axs=plt.subplots(2,2,figsize=(7.05,5.00))
fig.subplots_adjust(left=.17,right=.98,bottom=.10,top=.985,wspace=.56,hspace=.39)
for k,ax in enumerate(axs.flat):
    ax.text(-.20,1.045,f'({chr(97+k)})',transform=ax.transAxes,fontweight='bold',fontsize=10,
            va='top',color='black',clip_on=False)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=3,width=.6,pad=2)

summary=pd.read_csv(ROOT/'Results/policy_summary.csv')
summary=summary[(summary.scope=='all')&(summary.evaluation_domain=='nontrivial_feasible')&
                (summary.weighting=='source_equal')].set_index('policy')
policies=[f'{m}_{c}' for m in ['GPR_Raw_N','GPR_Membrane6_N','KRR_Raw_N','KRR_Membrane6_N']
          for c in ['additive','proportional']]+['Mechanical_calibrated','Mechanical_unfitted']
labels=['Raw GPR  +','Raw GPR  ×','Membrane GPR  +','Membrane GPR  ×',
        'Raw KRR  +','Raw KRR  ×','Membrane KRR  +','Membrane KRR  ×',
        'Mechanical fit','Mechanical unit']
ax=axs[0,0];left=np.zeros(len(policies));y=np.arange(len(policies))
for key,label,color in [('adequate_selection','Sufficient',TEAL),('insufficient_selection','Insufficient',ORANGE),('rejected','Rejected',GREY)]:
    v=100*summary.loc[policies,key].to_numpy()
    ax.barh(y,v,left=left,height=.67,color=color,label=label,edgecolor='white',linewidth=.25)
    left+=v
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,100)
ax.set_xlabel('Source-equal decisions (%)');ax.xaxis.set_major_locator(MultipleLocator(25))
ax.legend(loc='upper left',bbox_to_anchor=(-.48,-.18),ncol=3,frameon=False,
          handlelength=1,columnspacing=.8,handletextpad=.3)

contrasts=pd.read_csv(ROOT/'Results/comparison_paired_contrasts.csv')
contrasts=contrasts[(contrasts.scope=='all')&(contrasts.role=='primary')]
ax=axs[0,1]
for yi,(policy,label) in enumerate([('GPR_Membrane6_N_additive','Membrane GPR'),('GPR_Raw_N_additive','Raw GPR')]):
    for off,key,color in [(-.12,'adequate_selection',TEAL),(.12,'insufficient_selection',ORANGE)]:
        row=contrasts[(contrasts.left==policy)&(contrasts.metric==key)].iloc[0]
        x=100*row.point;lo=100*row.percentile_2_5;hi=100*row.percentile_97_5
        ax.errorbar(x,yi+off,xerr=[[x-lo],[hi-x]],fmt='o',color=color,markersize=4,
                    capsize=2,elinewidth=1.25)
        ax.text(hi+1.2,yi+off,f'{x:+.2f}',fontsize=7.3,va='center',color=color)
ax.axvline(0,color=GREY,linewidth=.7);ax.set_yticks([0,1],['Membrane GPR','Raw GPR'])
ax.set_ylim(1.5,-.5);ax.set_xlim(-3,60);ax.set_xlabel('Change from mechanical fit (pp)')
ax.text(.03,.99,'Same supplied first-level capacity',transform=ax.transAxes,fontsize=7.5,va='top')
ax.text(.03,.04,'Points and 95% paired intervals',transform=ax.transAxes,fontsize=7.4)

curve=pd.read_csv(ROOT/'Results/anchor_curve_summary.csv')
curve=curve[(curve.scope=='all')&(curve.truth_domain=='nontrivial_feasible')&(curve.weighting=='source_equal')]
linepolicies=[('GPR_Raw_N_additive','Raw GPR +',BLUE,'-'),
              ('GPR_Raw_N_proportional','Raw GPR ×',BLUE,'--'),
              ('GPR_Membrane6_N_additive','Membrane GPR +',ORANGE,'-'),
              ('GPR_Membrane6_N_proportional','Membrane GPR ×',ORANGE,'--')]
ax=axs[1,0]
for policy,label,color,style in linepolicies:
    t=curve[curve.policy==policy].sort_values('r')
    ax.plot(t.r*100,t.insufficient_selection*100,label=label,color=color,ls=style)
ax.axvline(0,color=GREY,lw=.7,zorder=0);ax.set_xlim(-10,10);ax.set_ylim(0,70)
ax.set_xlabel('First-level capacity error (%)');ax.set_ylabel('Insufficient selections (%)')
ax.xaxis.set_major_locator(MultipleLocator(5));ax.yaxis.set_major_locator(MultipleLocator(20))
ax.legend(loc='upper left',frameon=False,handlelength=2)

stability=pd.read_csv(ROOT/'Results/anchor_stability.csv')
stability=stability[(stability.scope=='all')&(stability.truth_domain=='nontrivial_feasible')]
ax=axs[1,1];rows=[]
for policy,label,color,style in linepolicies+[('Mechanical_calibrated','Mechanical fit',TEAL,':')]:
    t=stability[stability.policy==policy].copy()
    for radius in np.arange(0,101)/1000:


        t['unchanged']=(t.stable_lower_r<=-radius)&(t.stable_upper_r>radius)
        v=t.groupby(['source','group']).unchanged.mean().groupby('source').mean().mean()
        rows.append(dict(policy=policy,radius=radius,source_equal_unchanged_fraction=v))
    p=pd.DataFrame(rows);p=p[p.policy==policy]
    ax.plot(p.radius*100,p.source_equal_unchanged_fraction*100,color=color,ls=style,label=label)
ax.set_xlim(0,10);ax.set_ylim(0,102);ax.set_xlabel('Symmetric capacity-error bound (%)')
ax.set_ylabel('Unchanged selections (%)');ax.xaxis.set_major_locator(MultipleLocator(2))
ax.yaxis.set_major_locator(MultipleLocator(20))
ax.text(.98,.97,'Exact threshold intervals',ha='right',va='top',transform=ax.transAxes,fontsize=7.5)
ax.plot([],[],color=TEAL,ls=':',label='Mechanical fit')
ax.legend(handles=[ax.lines[-1]],loc='lower left',frameon=False)
summary.loc[policies].reset_index().to_csv(OUT/'Information_summary_policy_data.csv',index=False)
contrasts.to_csv(OUT/'Information_summary_contrast_data.csv',index=False)
curve.to_csv(OUT/'Information_summary_bias_data.csv',index=False)
pd.DataFrame(rows).to_csv(OUT/'Information_summary_stability_data.csv',index=False)
apply_style(fig,'Information_and_stability',OUT)
fig.savefig(OUT/'Information_and_stability.pdf')
fig.savefig(OUT/'Information_and_stability.svg')
with (OUT/'Information_and_stability.mpl.pkl').open('wb') as f:pickle.dump(fig,f)
plt.close(fig)
print(OUT/'Information_and_stability.pdf')
