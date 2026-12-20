from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Code'))
from journal_graphics import apply_style
import pickle
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]
E = R / 'Expanded_database'
A = E / 'Results/analysis'
O = R / 'figures_complete'
O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 10, 'axes.labelsize': 10, 'axes.linewidth': 0.7, 'lines.linewidth': 1.3, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.transparent': False})
models = ['GPR_Raw_N', 'GPR_Membrane6_N', 'KRR_Raw_N', 'KRR_Membrane6_N']
labels = ['Raw GPR', 'Membrane GPR', 'Raw KRR', 'Membrane KRR']
colors = ['#24669B', '#C86636', '#6D7890', '#3E917D']
markers = ['o', 's', '^', 'D']
t = pd.read_csv(E / 'Data/experimental_database.csv')
cap = pd.read_csv(A / 'capacity_by_source.csv')
gain = pd.read_csv(A / 'increment_by_source.csv')
order = ['Che', 'Ding', 'Lu', 'Mohammed2025', 'Tao', 'Wei2014', 'DengLi', 'Hu', 'Ostrowski2020', 'Xiong', 'Zeng']
short = {'Mohammed2025': 'Mohammed', 'Wei2014': 'Wei', 'DengLi': 'Deng / Li', 'Ostrowski2020': 'Ostrowski'}

def style(axes):
    for i, a in enumerate(np.ravel(axes)):
        a.spines[['top', 'right']].set_visible(False)
        a.tick_params(direction='out', length=3, width=0.65)
        a.text(-0.17, 1.075, f'({chr(97 + i)})', transform=a.transAxes, fontsize=12, fontweight='bold', va='bottom')

def save(fig, name):
    apply_style(fig,name,O)
    for ext in ['pdf', 'svg', 'png']:
        fig.savefig(O / (name + '.' + ext), dpi=240, facecolor='white')
    with (O / (name + '.mpl.pkl')).open('wb') as f:
        pickle.dump(fig, f)
fig, axs = plt.subplots(3, 2, figsize=(7.3, 8.0))
ax = axs.ravel()
style(ax)
count = pd.crosstab(t.SourceGroup, t.FRPType).reindex(order).fillna(0)
left = np.zeros(len(order))
for mat, col in [('CFRP', '#24669B'), ('GFRP', '#C86636'), ('BFRP', '#3E917D')]:
    v = count[mat].to_numpy()
    ax[0].barh(np.arange(len(order)), v, left=left, height=0.62, color=col, label=mat)
    left += v
for i, n in enumerate(left):
    ax[0].text(n + 0.35, i, str(int(n)), va='center', fontsize=8)
ax[0].axhline(5.5, color='#AAB1B8', lw=0.7, ls=':')
ax[0].set(yticks=range(len(order)), yticklabels=[short.get(s, s) for s in order], xlabel='Physical specimens', xlim=(0, 32))
ax[0].invert_yaxis()
ax[0].legend(frameon=False, fontsize=7.5, ncol=3, loc='lower right', bbox_to_anchor=(1.02, -0.4), columnspacing=0.9, handlelength=1)
old = t[t.Cohort == 'Original experimental cohort']
new = t[t.Cohort != 'Original experimental cohort']
ax[1].scatter(old.D / old.ts, old.NativeFC, s=17, color='#BBC3CC', edgecolor='white', lw=0.35, label='Original 79')
for source, col, marker in [('DengLi', '#3E917D', 'D'), ('Hu', '#C86636', 's'), ('Ostrowski2020', '#142F4D', '^'), ('Xiong', '#B49645', 'P'), ('Zeng', '#735B9B', 'o')]:
    q = new[new.SourceGroup == source]
    ax[1].scatter(q.D / q.ts, q.NativeFC, s=35, color=col, marker=marker, edgecolor='white', lw=0.5, label=short.get(source, source))
ax[1].set(xlabel='Diameter-to-steel-thickness ratio', ylabel='Concrete-strength\ncoordinate (MPa)', xlim=(10, 215), ylim=(10, 88))
ax[1].legend(loc='upper right', frameon=False, fontsize=8, handletextpad=0.25)
for axis, frame, field, srcs in [(ax[2], cap, 'MAPE_percent', order), (ax[3], gain, 'MAE_kN', [s for s in order if s in gain.source.unique()])]:
    q = frame.pivot(index='source', columns='model', values=field).reindex(srcs)
    for j, src in enumerate(srcs):
        axis.plot(q.loc[src, models[:2]], [j, j], color='#AAB1B8', lw=1)
    for model, col, marker in zip(models[:2], colors[:2], markers[:2]):
        axis.scatter(q[model], np.arange(len(srcs)), s=24, color=col, marker=marker, zorder=3)
    axis.set(yticks=range(len(srcs)), yticklabels=[short.get(s, s) for s in srcs])
    axis.invert_yaxis()
    axis.grid(axis='x', color='#E4E7EB', lw=0.5)
ax[2].set(xlabel='Source-held-out capacity MAPE (%)', xlim=(0, 65))
ax[3].set(xlabel='Source-held-out gain MAE (kN)', xlim=(0, 260))
co = pd.read_csv(A / 'capacity_overall.csv').set_index('model')
go = pd.read_csv(A / 'increment_overall.csv').set_index('model')
for j, (m, col, mark) in enumerate(zip(models, colors, markers)):
    x = co.loc[m, 'source_equal_MAPE_percent']
    y = go.loc[m, 'source_equal_MAE_kN']
    ax[4].scatter(x, y, color=col, marker=mark, s=55, zorder=3)
    dx, dy = [(-0.1, -6), (0.1, -6), (0.1, 6), (-0.1, 6)][j]
    ax[4].annotate(f"{int(round(48 * go.loc[m, 'direction_fraction']))}/48", (x, y), xytext=(dx * 50, dy), textcoords='offset points', fontsize=8, ha='right' if dx < 0 else 'left', va='top' if dy < 0 else 'bottom')
ax[4].set(xlabel='Source-equal capacity MAPE (%)', ylabel='Source-equal gain MAE (kN)', xlim=(11.7, 18.2), ylim=(65, 155))
ax[4].grid(color='#E4E7EB', lw=0.5)
ch = pd.read_csv(A / 'original79_capacity_change.csv').set_index('model').reindex(models)
xx = np.arange(4)
ax[5].bar(xx - 0.18, ch.original_MAPE_percent, width=0.32, color='#CBD1D8', label='Original training')
ax[5].bar(xx + 0.18, ch.expanded_MAPE_percent, width=0.32, color=colors, label='Expanded training')
ax[5].set(xticks=xx, xticklabels=['Raw\nGPR', 'Membrane\nGPR', 'Raw\nKRR', 'Membrane\nKRR'], ylabel='Capacity MAPE (%)\nOriginal 79 tests', ylim=(0, 39))
ax[5].legend(frameon=False, fontsize=8, loc='upper center', ncol=1)
handles = [plt.Line2D([0], [0], color=c, marker=m, linestyle='none', label=l, markersize=5) for c, m, l in zip(colors, markers, labels)]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.52, 0.004), fontsize=9, columnspacing=1.2, handletextpad=0.4)
fig.subplots_adjust(left=0.14, right=0.98, top=0.96, bottom=0.1, hspace=0.62, wspace=0.5)
save(fig, 'Expanded_experimental_assessment')
inc = pd.read_csv(A / 'matched_increment_predictions.csv')
p = pd.read_csv(E / 'Results/formal/predictions.csv')
p = p[p.scheme == 'source']
groups = inc[(inc.model == models[0]) & inc.source.isin(['DengLi', 'Hu', 'Ostrowski2020', 'Xiong'])].group.unique()
fig, axs = plt.subplots(2, 3, figsize=(7.3, 5.1))
ax = axs.ravel()
style(ax)
for axis, gid in zip(ax, groups):
    q = inc[(inc.model == models[0]) & (inc.group == gid)]
    ids = set('|'.join(q.low_ids.tolist() + q.high_ids.tolist()).split('|'))
    obs = t[t.UniqueID.isin(ids)]
    for tf, sub in obs.groupby('Tf'):
        axis.scatter(np.full(len(sub), tf), sub.NuTest, color='#9BA4AF', s=15, edgecolor='white', lw=0.4, zorder=3)
    lv = obs.groupby('Tf').NuTest.agg(['mean', 'std'])
    axis.errorbar(lv.index, lv['mean'], yerr=lv['std'].fillna(0), fmt='k_', elinewidth=0.8, capsize=2, markersize=7, zorder=4)
    for model, col, mark in zip(models, colors, markers):
        pp = p[(p.model == model) & p.UniqueID.isin(ids)].merge(obs[['UniqueID', 'Tf']], on='UniqueID').groupby('Tf').predicted_kN.mean()
        axis.plot(pp.index, pp.values, color=col, marker=mark, markersize=3.5, lw=1)
    axis.set(xlabel='Jacket thickness (mm)', ylabel='Axial capacity (kN)', xticks=lv.index)
fig.legend(handles=handles, frameon=False, loc='lower center', ncol=4, fontsize=9, bbox_to_anchor=(0.53, 0.002), columnspacing=1.2, handletextpad=0.3)
fig.subplots_adjust(left=0.1, right=0.985, top=0.92, bottom=0.18, wspace=0.5, hspace=0.65)
save(fig, 'Additional_control_groups')
print('Exported two editable quantitative figures')
