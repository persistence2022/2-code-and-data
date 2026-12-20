from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Code'))
from journal_graphics import apply_style
import csv, pickle, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Figures'
FORMULAS=['Ding2018','Hassanein2023','Tao2007']
NAMES=['Ding','Hassanein','Tao']
MODELS=['Published formula','GPR_Raw_N','GPR_Membrane6_N','KRR_Raw_N','KRR_Membrane6_N']
LABELS=['Published formula','Raw GPR','Membrane GPR','Raw KRR','Membrane KRR']
COLORS=['#343C45','#24669B','#C86636','#6D7890','#3E917D']
MARKERS=['D','o','o','s','s']
SOURCE_LABELS={'Che':'Che','Ding':'Ding','Lu':'Lu','Mohammed2025':'Mohammed','Tao':'Tao','Wei2014':'Wei',
               'Ostrowski2020':'Ostrowski','DengLi':'Deng / Li','Hu':'Hu','Zeng':'Zeng','Xiong':'Xiong'}

def read(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    OUT.mkdir(exist_ok=True)
    font=font_manager.findfont('Times New Roman',fallback_to_default=False)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':7.5,'axes.labelsize':7.5,
        'axes.linewidth':.65,'xtick.labelsize':7.2,'ytick.labelsize':7.2,'pdf.fonttype':42,
        'ps.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','axes.facecolor':'white',
        'axes.labelcolor':'#202832','xtick.color':'#202832','ytick.color':'#202832','text.color':'#202832'})
    cap=[r for r in read('Results/capacity_metrics.csv') if r['Subset']=='NativeEligible']
    gains=[r for r in read('Results/gain_metrics.csv') if r['Subset']=='NativeEligible']
    eligibility=read('Data/formula_eligibility.csv')
    source=read('Results/gain_by_source.csv')
    fig,grid=plt.subplots(2,3,figsize=(17.5/2.54,14.7/2.54))
    axes=list(grid.flat)
    fig.subplots_adjust(left=.115,right=.985,bottom=.16,top=.835,wspace=.54,hspace=.9)
    legend=[Line2D([],[],marker=m,color=c,lw=0,markersize=4,label=l) for l,c,m in zip(LABELS,COLORS,MARKERS)]
    fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.55,.985),ncol=3,frameon=False,
        columnspacing=1.7,handletextpad=.5,fontsize=7.5)
    for label,ax in zip('abcdef',axes):
        ax.text(-.30,1.06,'('+label+')',transform=ax.transAxes,fontweight='bold',fontsize=10,
                ha='left',va='bottom',clip_on=False)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(length=3,width=.65)
    ax=axes[0]
    sources=sorted(SOURCE_LABELS)
    ax.set_xlim(-.5,2.5);ax.set_ylim(len(sources)-.5,-.5)
    ax.set_xticks(range(3),NAMES);ax.set_yticks(range(len(sources)),[SOURCE_LABELS[s] for s in sources])
    ax.tick_params(axis='both',length=0)
    for sp in ax.spines.values():sp.set_visible(False)
    matrix=[]
    for i,s in enumerate(sources):
        for j,f in enumerate(FORMULAS):
            rs=[r for r in eligibility if r['Formula']==f and r['SourceGroup']==s and r['Eligible']=='True']
            n=len(rs);over=bool(rs) and rs[0]['KnownFormulaSourceOverlap']=='True'
            color='#DFE6EB' if over else '#F4F6F7'
            ax.add_patch(Rectangle((j-.44,i-.40),.88,.80,facecolor=color if n else 'white',edgecolor='#E0E4E8',lw=.5))
            ax.text(j,i,str(n) if n else '–',ha='center',va='center',fontsize=7.2,fontweight='bold' if over else 'normal')
            if over:ax.plot(j+.30,i-.22,'o',ms=2.1,color='#556473',clip_on=False)
            matrix.append(dict(SourceGroup=s,Formula=f,EligibleN=n,KnownFormulaSourceOverlap=over))
    ax.set_xlabel('Eligible specimens',labelpad=6)
    ax.text(.5,-.42,'•  Formula development /\nassessment source',transform=ax.transAxes,ha='center',va='top',fontsize=7)

    def dots(ax,rows,key,xlabel):
        offsets=np.linspace(-.25,.25,5)
        for j,f in enumerate(FORMULAS):
            for k,m in enumerate(MODELS):
                actual=f if k==0 else m
                r=next(x for x in rows if x['Formula']==f and x['Model']==actual)
                value=float(r[key])
                ax.plot(value,j+offsets[k],marker=MARKERS[k],color=COLORS[k],ms=3.4,mew=.6,lw=0,zorder=3)
        ax.set_yticks(range(3),NAMES);ax.set_ylim(2.55,-.55);ax.set_xlim(left=0)
        ax.grid(axis='x',color='#E4E7EA',lw=.55);ax.set_axisbelow(True)
        ax.set_xlabel(xlabel,labelpad=5)
    dots(axes[1],cap,'MAPE_percent','Specimen-weighted\ncapacity MAPE (%)')
    dots(axes[2],cap,'SourceEqualMAPE_percent','Source-equal\ncapacity MAPE (%)')
    dots(axes[3],gains,'MAE_kN','Contrast-weighted\ngain MAE (kN)')
    dots(axes[4],gains,'SourceEqualMAE_kN','Source-equal\ngain MAE (kN)')
    for ax in axes[1:5]:
        ax.margins(x=.12)
    ax=axes[5]
    sources=sorted({r['SourceGroup'] for r in source})
    ax.set_xlim(-.5,2.5);ax.set_ylim(len(sources)-.5,-.5)
    ax.set_xticks(range(3),NAMES);ax.set_yticks(range(len(sources)),[SOURCE_LABELS[s] for s in sources])
    ax.tick_params(length=0)
    for sp in ax.spines.values():sp.set_visible(False)
    cmap=LinearSegmentedColormap.from_list('signed_difference',['#A2C6D8','#FFFFFF','#DEAF93'])
    norm=TwoSlopeNorm(vmin=-650,vcenter=0,vmax=150)
    difference=[]
    for i,s in enumerate(sources):
        for j,f in enumerate(FORMULAS):
            ref=next((r for r in source if r['SourceGroup']==s and r['Formula']==f and r['Model']==f),None)
            ml=next((r for r in source if r['SourceGroup']==s and r['Formula']==f and r['Model']=='GPR_Raw_N'),None)
            value=float(ml['MAE_kN'])-float(ref['MAE_kN']) if ref is not None else None
            ax.add_patch(Rectangle((j-.44,i-.40),.88,.80,facecolor=cmap(norm(value)) if value is not None else 'white',edgecolor='#E0E4E8',lw=.5))
            ax.text(j,i,format(value,'+.0f').replace('-','−') if value is not None else '–',ha='center',va='center',fontsize=7.2)
            difference.append(dict(SourceGroup=s,Formula=f,RawGPR_minus_formula_gainMAE_kN=value if value is not None else ''))
    ax.set_xlabel('Raw GPR − formula\ngain MAE (kN)',labelpad=6)
    ax.text(.5,-.43,'Negative values favour raw GPR',transform=ax.transAxes,ha='center',va='top',fontsize=7)
    apply_style(fig,'Classical_Benchmarks',OUT)
    fig.savefig(OUT/'Classical_Benchmarks.pdf',bbox_inches=None)
    fig.savefig(OUT/'Classical_Benchmarks.svg',bbox_inches=None)
    fig.savefig(OUT/'Classical_Benchmarks.png',dpi=240,bbox_inches=None)
    with (OUT/'Classical_Benchmarks.mpl.pkl').open('wb') as f:pickle.dump(fig,f)
    for name,rows in [('panel_a_eligibility',matrix),('panel_f_source_gain_difference',difference)]:
        with (OUT/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/'figure_parameters.json').write_text(json.dumps(dict(width_inches=540/72,height_inches=355/72,
        font='Times New Roman',PDF_fonttype=42,SVG_text='outlines',
        colors=dict(zip(LABELS,['#1B3244','#0072B2','#D55E00','#64748B','#008C83'])),gain_difference_color_scale_kN=[-650,0,150],
        input_files=['Data/formula_eligibility.csv','Results/capacity_metrics.csv','Results/gain_metrics.csv','Results/gain_by_source.csv']),indent=2),encoding='utf-8')
    plt.close(fig)

if __name__=='__main__':main()
