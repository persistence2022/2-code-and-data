from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Code'))
from journal_graphics import apply_style
import pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
R = Path(__file__).resolve().parents[2]
A = R / 'Expanded_database/Results/analysis'
O = R / 'figures_complete'
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 9, 'axes.labelsize': 9, 'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
m = pd.read_csv(A / 'complete_source_addition_metrics.csv')
s = pd.read_csv(A / 'source_addition_shapley.csv')
models = ['GPR_Raw_N', 'GPR_Membrane6_N', 'KRR_Raw_N', 'KRR_Membrane6_N']
labels = ['Raw\nGPR', 'Membrane\nGPR', 'Raw\nKRR', 'Membrane\nKRR']
names = ['DengLi', 'Hu', 'Ostrowski2020', 'Xiong', 'Zeng']
short = ['Deng / Li', 'Hu', 'Ostrowski', 'Xiong', 'Zeng']
cmap = LinearSegmentedColormap.from_list('signed', ['#C36F42', '#FAFAF8', '#24669B'])
fig = plt.figure(figsize=(7.3, 8.7))
gs = fig.add_gridspec(2, 2, height_ratios=[3.4, 1.3], hspace=0.37, wspace=0.38)
axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
for i, a in enumerate(axes):
    a.text(-0.2, 1.065, f'({chr(97 + i)})', transform=a.transAxes, fontweight='bold', fontsize=12, va='bottom')
for j, metric in enumerate(['capacity_specimen_MAPE_percent', 'gain_difference_MAE_kN']):
    q = m.pivot(index='mask', columns='model', values=metric)[models]
    change = q.loc[0] - q
    vmax = np.ceil(abs(change.values).max())
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    im = axes[j].pcolormesh(np.arange(5) - 0.5, np.arange(33) - 0.5, change.values, cmap=cmap, norm=norm, shading='flat', rasterized=False)
    axes[j].set_ylim(31.5, -0.5)
    axes[j].set(xticks=range(4), xticklabels=labels, yticks=range(32), yticklabels=[''.join((str(int(bool(k & 1 << b))) for b in range(5))) for k in range(32)])
    axes[j].tick_params(length=0, labelsize=8)
    axes[j].set_ylabel('Added-source mask: D H O X Z')
    for r in range(32):
        for c in range(4):
            v = change.iloc[r, c]
            axes[j].text(c, r, f'{v:.2f}', ha='center', va='center', fontsize=8, color='white' if abs(v) > vmax * 0.65 else '#24364A')
    cb = fig.colorbar(im, ax=axes[j], location='top', fraction=0.024, pad=0.035, aspect=35)
    cb.solids.set_rasterized(False)
    cb.set_label('Capacity MAPE reduction (pp)' if j == 0 else 'Gain MAE reduction (kN)', fontsize=9, labelpad=5)
    cb.ax.tick_params(labelsize=8, length=2)
    g = s[s.metric.eq(metric)].pivot(index='added_source', columns='model', values='error_reduction_contribution').reindex(index=names, columns=models)
    lim = np.ceil(abs(g.values).max())
    im = axes[j + 2].pcolormesh(np.arange(5) - 0.5, np.arange(6) - 0.5, g.values, cmap=cmap, norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), shading='flat', rasterized=False)
    axes[j + 2].set_ylim(4.5, -0.5)
    axes[j + 2].set(xticks=range(4), xticklabels=labels, yticks=range(5), yticklabels=short)
    axes[j + 2].tick_params(length=0, labelsize=8)
    for r in range(5):
        for c in range(4):
            v = g.iloc[r, c]
            axes[j + 2].text(c, r, f'{v:.2f}', ha='center', va='center', fontsize=8, color='white' if abs(v) > lim * 0.65 else '#24364A')
    cb = fig.colorbar(im, ax=axes[j + 2], location='top', fraction=0.055, pad=0.085, aspect=35)
    cb.solids.set_rasterized(False)
    cb.set_label('Order-averaged contribution (pp)' if j == 0 else 'Order-averaged contribution (kN)', fontsize=9, labelpad=4)
    cb.ax.tick_params(labelsize=8, length=2)
fig.subplots_adjust(left=0.15, right=0.98, bottom=0.07, top=0.92)
O.mkdir(exist_ok=True)
apply_style(fig,"Source_composition_effects",O)
for ext in ['pdf', 'svg', 'png']:
    fig.savefig(O / ('Source_composition_effects.' + ext), dpi=240, facecolor='white')
with (O / 'Source_composition_effects.mpl.pkl').open('wb') as f:
    pickle.dump(fig, f)
print('Exported source-composition figure')
