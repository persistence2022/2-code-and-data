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
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D


HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
RESULTS=STUDY/'Results'
OUT=STUDY/'Figures';OUT.mkdir(exist_ok=True)
DATA=OUT/'Anchor_error_propagation_data';DATA.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Times New Roman','font.size':9.5,
                    'axes.labelsize':9.5,'xtick.labelsize':8.7,'ytick.labelsize':8.7,
                    'legend.fontsize':8,'axes.linewidth':0.65,'lines.linewidth':1.35,
                    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                    'mathtext.fontset':'custom','mathtext.rm':'Times New Roman',
                    'mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold',
                    'savefig.facecolor':'white','axes.facecolor':'white'})
POLICIES=['GPR_Raw_N_additive','GPR_Raw_N_proportional','GPR_Membrane6_N_additive',
          'GPR_Membrane6_N_proportional','Mechanical_calibrated','Mechanical_unfitted']
LABELS=['Raw GPR, additive','Raw GPR, proportional','Membrane GPR, additive',
        'Membrane GPR, proportional','Mechanical, calibrated','Mechanical, unfitted']
COLORS=['#24669B','#24669B','#C86636','#C86636','#7A638E','#3D4954']
STYLES=['-','--','-','--','-','-.']


def read(name):return pd.read_csv(RESULTS/name,float_precision='round_trip')


def style(ax,label):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(direction='out',width=.6,length=3)
    ax.grid(axis='y',color='#E4E9ED',lw=.5,zorder=0)
    ax.text(-.15,1.04,'('+label+')',transform=ax.transAxes,fontweight='bold',fontsize=13,ha='left',va='bottom')


def main():
    curve=read('anchor_curve_summary.csv')
    curve=curve[(curve.scope=='all')&(curve.truth_domain=='nontrivial_feasible')&(curve.weighting=='source_equal')]
    symmetric=read('anchor_symmetric_stability_summary.csv')
    symmetric=symmetric[(symmetric.scope=='all')&(symmetric.truth_domain=='nontrivial_feasible')&(symmetric.weighting=='source_equal')]
    intervals=read('anchor_choice_intervals.csv')
    intervals=intervals[(intervals.scope=='all')&(intervals.policy=='GPR_Membrane6_N_additive')&(intervals.group=='control_38')&(intervals.truth_domain=='nontrivial_feasible')]
    replicas=read('anchor_replicate_individual_summary.csv')
    replicas=replicas[(replicas.scope=='all')&(replicas.truth_domain=='nontrivial_feasible')]
    levels=read('policy_levels.csv')
    levels=levels[(levels.scope=='all')&(levels.level_index>0)&levels.policy.str.endswith('_proportional')]
    fig,axs=plt.subplots(3,2,figsize=(7.4,8.6))
    fig.subplots_adjust(left=.18,right=.98,bottom=.13,top=.86,wspace=.5,hspace=.75)
    for ax,label in zip(axs.flat,'abcdef'):style(ax,label)
    for panel,metric in [('a','adequate_selection'),('b','rejected')]:
        ax=axs.flat[ord(panel)-97]
        for p,label,color,ls in zip(POLICIES,LABELS,COLORS,STYLES):
            d=curve[curve.policy==p].sort_values('r')
            ax.plot(100*d.r,100*d[metric],color=color,ls=ls,label=label)
        ax.axvline(0,color='#A6B0B8',lw=.7,zorder=0)
        ax.set(xlim=(-10,10),ylim=(0,100),xticks=[-10,-5,0,5,10],yticks=[0,25,50,75,100],xlabel=r'$r_{\mathrm{a}}$ (%)',ylabel='Sufficient selection (%)' if panel=='a' else 'Rejected selection (%)')
    ax=axs[1,0]
    for p,label,color,ls in zip(POLICIES,LABELS,COLORS,STYLES):
        d=symmetric[symmetric.policy==p].sort_values('radius')
        ax.plot(100*d.radius,100*d.robust_adequate_fraction,color=color,ls=ls)
    ax.set(xlim=(0,10),ylim=(0,100),xticks=[0,2,4,6,8,10],yticks=[0,25,50,75,100],xlabel=r'Bias bound $\varepsilon_{\mathrm{a}}$ (%)',ylabel='Robustly sufficient (%)')
    ax.text(.97,.95,r'$-\varepsilon_{\mathrm{a}}\leq r_{\mathrm{a}}\leq\varepsilon_{\mathrm{a}}$',ha='right',va='top',transform=ax.transAxes,fontsize=9)
    ax=axs[1,1];ax.grid(False)
    state_colors={'exact_adequate':'#3E917D','excess_adequate':'#A9CEC0','insufficient':'#C86636','rejected':'#D6DDE3'}
    demands=sorted(intervals.demand_ratio.unique())
    patches=[]
    for i,ratio in enumerate(demands):
        for r in intervals[intervals.demand_ratio==ratio].itertuples():
            left=max(-10,100*r.lower_r);right=min(10,100*r.upper_r)
            if left<right:
                ax.add_patch(Rectangle((left,i-.43),right-left,.86,facecolor=state_colors[r.outcome],edgecolor='white',linewidth=.35))
                patches.append(dict(demand_ratio=ratio,lower_display_percent=left,upper_display_percent=right,outcome=r.outcome))
    ax.axvline(0,color='#27323A',lw=.7)
    actual=replicas[(replicas.source=='Ostrowski2020')&(replicas.policy==POLICIES[2])]
    for value in actual.r:
        ax.axvline(100*value,color='#27323A',lw=.7,ls=':',zorder=4)
    ax.set(xlim=(-10,10),ylim=(-.6,len(demands)-.4),xticks=[-10,-5,0,5,10],yticks=range(len(demands)),yticklabels=[f'{x:.2f}' for x in demands],xlabel=r'$r_{\mathrm{a}}$ (%)',ylabel='Nominal demand ratio')
    ax.legend(handles=[Patch(facecolor=state_colors[x],label=y) for x,y in [('exact_adequate','Exact sufficient'),('excess_adequate','Excess thickness'),('insufficient','Insufficient'),('rejected','Rejected')]],loc='upper center',bbox_to_anchor=(.48,-.32),ncol=2,frameon=False,fontsize=7.6,handlelength=.9,columnspacing=.9)
    ax=axs[2,0];ax.grid(axis='x');ax.set_axisbelow(True)
    replica_plot=[]
    for i,(policy,color) in enumerate(zip(POLICIES,COLORS)):
        y=len(POLICIES)-1-i
        for source,offset,marker in [('DengLi',.14,'o'),('Ostrowski2020',-.14,'s')]:
            d=replicas[(replicas.policy==policy)&(replicas.source==source)]
            values=100*d.adequate_selection.to_numpy()
            lower,upper,mean=values.min(),values.max(),values.mean()
            ax.plot([lower,upper],[y+offset,y+offset],color=color,lw=1.4)
            ax.scatter([mean],[y+offset],s=24,marker=marker,facecolor=color if source=='DengLi' else 'white',edgecolor=color,linewidth=.9,zorder=3)
            replica_plot.append(dict(policy=policy,source=source,n_anchors=len(d),mean_percent=mean,min_percent=lower,max_percent=upper))
    short=['Raw GPR +','Raw GPR ×','Membrane GPR +','Membrane GPR ×','Mechanics '+r'$\beta_{\Delta}$','Mechanics, '+r'$\beta_{\Delta}=1$']
    ax.set(xlim=(0,105),xticks=[0,25,50,75,100],ylim=(-.6,5.6),yticks=range(6),yticklabels=short[::-1],xlabel='Sufficient selection (%)')
    ax.tick_params(axis='y',labelsize=8.2)
    ax.legend(handles=[Line2D([],[],color='#27323A',marker='o',ls='None',markersize=4,label='Deng–Li (4 anchors)'),Line2D([],[],color='#27323A',marker='s',mfc='white',ls='None',markersize=4,label='Ostrowski (3 anchors)')],loc='upper left',bbox_to_anchor=(-.1,-.28),frameon=False,fontsize=7.9)
    ax=axs[2,1]
    model_names=['GPR_Raw_N','GPR_Membrane6_N','KRR_Raw_N','KRR_Membrane6_N']
    cols=['#24669B','#C86636','#6D7890','#3E917D']
    for i,(model,color) in enumerate(zip(model_names,cols)):
        values=levels[levels.policy==model+'_proportional'].sort_values(['source','group','level_index']).anchor_sensitivity.to_numpy()
        jitter=.15*np.sin(np.arange(len(values))*2.399963229728653)

        rgb=matplotlib.colors.to_rgb(color)
        pale=tuple(.68*v+.32 for v in rgb)
        ax.scatter(i+jitter,values,s=8,color=pale,edgecolors='none',zorder=2)
        ax.plot([i-.2,i+.2],[np.median(values)]*2,color=color,lw=2.1)
    ax.axhline(1,color='#27323A',lw=.9,ls='--')
    ax.text(.02,.96,'Additive: '+r'$\kappa_j=1$',ha='left',va='top',transform=ax.transAxes,fontsize=8.5)
    ax.set(xlim=(-.55,3.55),ylim=(.9,1.68),yticks=[1,1.2,1.4,1.6],xticks=range(4),xticklabels=['Raw\nGPR','Membrane\nGPR','Raw\nKRR','Membrane\nKRR'],ylabel=r'Capacity sensitivity $\kappa_j$')
    handles=[Line2D([],[],color=c,ls=ls,lw=1.5,label=l) for c,ls,l in zip(COLORS,STYLES,LABELS)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.978),ncol=2,frameon=False,columnspacing=2.2,handlelength=2.5,fontsize=8.5)
    apply_style(fig,'Anchor_error_propagation',OUT)
    fig.savefig(OUT/'Anchor_error_propagation.pdf')
    fig.savefig(OUT/'Anchor_error_propagation.png',dpi=220)
    with (OUT/'Anchor_error_propagation.mpl.pkl').open('wb') as f:pickle.dump(fig,f)
    curve.to_csv(DATA/'panels_a_b_all_policies.csv',index=False)
    symmetric.to_csv(DATA/'panel_c_symmetric_adequacy_all_policies.csv',index=False)
    intervals.to_csv(DATA/'panel_d_exact_intervals.csv',index=False)
    pd.DataFrame(patches).to_csv(DATA/'panel_d_display_segments.csv',index=False)
    replicas.to_csv(DATA/'panel_e_original_anchor_outcomes_all_policies.csv',index=False)
    pd.DataFrame(replica_plot).to_csv(DATA/'panel_e_plotted_ranges.csv',index=False)
    levels.to_csv(DATA/'panel_f_proportional_sensitivities.csv',index=False)
    assert b'/Subtype /Image' not in (OUT/'Anchor_error_propagation.pdf').read_bytes()
    print('Saved vector PDF, editable Matplotlib figure, preview, caption and panel data.')


if __name__=='__main__':main()
