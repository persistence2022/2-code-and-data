from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Code'))
from journal_graphics import apply_style
import pickle, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
R = Path(__file__).resolve().parents[2]
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 10, 'axes.labelsize': 10, 'axes.linewidth': 0.7, 'lines.linewidth': 1.5, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'savefig.transparent': False})
models = ['GPR_Raw_N', 'GPR_Membrane6_N', 'KRR_Raw_N', 'KRR_Membrane6_N']
labels = ['Raw GPR', 'Membrane GPR', 'Raw KRR', 'Membrane KRR']
cols = ['#24669B', '#C86636', '#6D7890', '#3E917D']
marks = ['o', 's', '^', 'D']
styles = ['-', '-', '--', '--']
t = pd.read_csv(R / 'Data/Original/eligible_external_observations.csv')
train = pd.read_csv(R / 'Comparison/Data/main79.csv')
p = pd.read_csv(R / 'Frozen_transfer/Results/external_capacity_errors.csv')
g = pd.read_csv(R / 'Frozen_transfer/Results/external_increment_errors.csv')
cm = pd.read_csv(R / 'Frozen_transfer/Results/capacity_metrics_by_source.csv')
gm = pd.read_csv(R / 'Frozen_transfer/Results/increment_metrics_by_source.csv')
fig, ax = plt.subplots(3, 2, figsize=(7.3, 8.25))
axes = ax.ravel()
for i, a in enumerate(axes):
    a.spines[['top', 'right']].set_visible(False)
    a.tick_params(direction='out', length=3, width=0.65)
    a.grid(axis='y', color='#E5E8EC', linewidth=0.5, zorder=0)
    a.text(-0.18, 1.035, f'({chr(97 + i)})', transform=a.transAxes, fontsize=12, fontweight='bold', va='bottom')
a = axes[0]
a.scatter(train.L / train.D, train.NativeFC, s=15, c='#C8CDD3', edgecolor='white', linewidth=0.35, label='Development (79 tests)')
for src, col, mark, lab in [('Ostrowski2020', '#142F4D', 's', 'Independent source (9 tests)'), ('Li2018', '#B86132', 'D', 'Related programme (1 test)')]:
    q = t[t.Campaign == src].iloc[0]
    a.scatter([q.L / q.D], [q.NativeFC], s=60, color=col, marker=mark, edgecolor='white', linewidth=0.7, label=lab, zorder=5)
a.set(xlabel='Length-to-diameter ratio', ylabel='Model concrete strength (MPa)', xlim=(1.8, 3.7), ylim=(12, 82))
a.annotate('9 tests', (400 / 159, 0.4 * 86.5 ** (7 / 6)), xytext=(7, 3), textcoords='offset points', fontsize=8)
a.annotate('1 test', (3.5, 0.4 * 47.5 ** (7 / 6)), xytext=(-8, 10), textcoords='offset points', ha='right', fontsize=8)
a = axes[1]
obs = t[t.Campaign == 'Ostrowski2020']
for tf, q in obs.groupby('Tf'):
    jitter = np.linspace(-0.006, 0.006, len(q))
    a.scatter(q.Tf + jitter, q.NuTest, s=22, c='#66717D', edgecolor='white', linewidth=0.5, zorder=4)
q = obs.groupby('Tf').NuTest.agg(['mean', 'std'])
a.errorbar(q.index, q['mean'], yerr=q['std'], fmt='k_', capsize=3, elinewidth=0.9, markersize=9, zorder=5)
for name, col, mark, ls in zip(models, cols, marks, styles):
    q = p[(p.Model == name) & (p.Campaign == 'Ostrowski2020')].groupby('Tf').Prediction_kN.mean()
    a.plot(q.index, q.values, color=col, marker=mark, linestyle=ls, markersize=4)
a.set(xlabel='Jacket thickness (mm)', ylabel='Axial capacity (kN)', xticks=[0.167, 0.334, 0.501], ylim=(1800, 4400))
a = axes[2]
means = g[g.Model == models[0]].sort_values('Tf_low_mm').observed_gain_kN
a.scatter([0, 1], means, s=65, marker='_', color='black', zorder=5)
for i, (name, col, mark) in enumerate(zip(models, cols, marks)):
    v = g[g.Model == name].sort_values('Tf_low_mm').predicted_gain_kN
    a.scatter(np.array([0, 1]) + (i - 1.5) * 0.12, v, s=28, marker=mark, color=col, zorder=4)
a.set(xticks=[0, 1], xticklabels=['1 to 2 layers', '2 to 3 layers'], ylabel='Capacity gain (kN)', xlim=(-0.45, 1.45), ylim=(0, 600))
a = axes[3]
for name, col, mark in zip(models, cols, marks):
    x = cm[(cm.Model == name) & (cm.Campaign == 'Ostrowski2020')].MAE_kN.iloc[0]
    y = gm[gm.Model == name].MAE_kN.iloc[0]
    a.scatter(x, y, s=60, color=col, marker=mark, edgecolor='white', linewidth=0.7, zorder=5)
a.set(xlabel='Capacity MAE (kN)', ylabel='Increment MAE (kN)', xlim=(150, 920), ylim=(0, 220))
a = axes[4]
for name, col, mark, ls in zip(models, cols, marks, styles):
    q = p[(p.Model == name) & (p.Campaign == 'Ostrowski2020')].groupby('Tf').SignedError_kN.mean()
    a.plot(q.index, q.values, color=col, marker=mark, linestyle=ls, markersize=4)
a.axhline(0, color='#424A54', linewidth=0.7)
a.set(xlabel='Jacket thickness (mm)', ylabel='Mean signed capacity error (kN)', xticks=[0.167, 0.334, 0.501], ylim=(-650, 1050))
a = axes[5]
vals = []
for name in models:
    vals.append(p[(p.Model == name) & (p.Campaign == 'Li2018')].Prediction_kN.iloc[0])
a.bar(np.arange(4), vals, color=cols, width=0.58, zorder=3)
a.axhline(2360, color='#263645', linewidth=1, linestyle='--', zorder=4)
a.text(1.5, 3450, 'Measured: 2360 kN', va='bottom', ha='center', fontsize=9, color='#263645')
a.set(xticks=np.arange(4), xticklabels=['Raw\nGPR', 'Membrane\nGPR', 'Raw\nKRR', 'Membrane\nKRR'], ylabel='Axial capacity (kN)', ylim=(0, 3700))
for x, y in enumerate(vals):
    a.text(x, y + 50, f'{y:.1f}', ha='center', va='bottom', fontsize=8.5)
handles = [plt.Line2D([0], [0], color=c, marker=m, linestyle=ls, markersize=4, label=l) for c, m, ls, l in zip(cols, marks, styles, labels)]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.52, 0.008), fontsize=9, columnspacing=1.5, handlelength=2)
fig.subplots_adjust(left=0.115, right=0.985, top=0.96, bottom=0.105, wspace=0.38, hspace=0.53)
out = R / 'Figures'
out.mkdir(exist_ok=True)
apply_style(fig,"Frozen_external_validation",out)
for ext in ['pdf', 'svg', 'png']:
    fig.savefig(out / f'Frozen_external_validation.{ext}', dpi=220, facecolor='white')
with (out / 'Frozen_external_validation.mpl.pkl').open('wb') as f:
    pickle.dump(fig, f)
print(out)
