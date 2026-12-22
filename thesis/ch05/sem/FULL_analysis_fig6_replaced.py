# -*- coding: utf-8 -*-
"""
Complete Hydraulic Fracture Morphology Analysis
================================================
Part A: Physical parameter analysis (Fig 1–9)
Part B: Structural Equation Modeling  (Fig SEM1–5)

Changes vs original:
  - Fig 6(c): Circular network with grouped shading, straight lines, dy included
  - All figures saved as both PNG (600 dpi) and SVG

Run:
    pip install semopy openpyxl scikit-learn matplotlib seaborn --break-system-packages
    python3 FULL_analysis.py

Output: G:\JL\孔隙压裂结果\可解释机器学习\full_output\
"""

import os, re, warnings, sys
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Ellipse
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
from scipy.interpolate import RectBivariateSpline, NearestNDInterpolator
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.covariance import GraphicalLassoCV
from sklearn.linear_model import LinearRegression
import seaborn as sns

warnings.filterwarnings('ignore')

try:
    import semopy
    print(f"[OK] semopy {semopy.__version__}")
except ImportError:
    os.system("pip install semopy --break-system-packages -q")
    import semopy
    print(f"[OK] semopy installed")

# ══════════════════════════════════════════════════════════════
# GLOBAL CONFIG
# ══════════════════════════════════════════════════════════════
EXCEL = r"G:\JL\孔隙压裂结果\可解释机器学习\数据.xlsx"
OUT = Path(r"G:\JL\孔隙压裂结果\可解释机器学习\full_output3434526423657624572")
OUT.mkdir(exist_ok=True)
SEED = 42
np.random.seed(SEED)

# Color palettes
C_WSDA6 = ['#2166AC','#4393C3','#92C5DE','#FDAE61','#D6604D','#B2182B']
C_DSH4  = ['#2166AC','#67A9CF','#EF8A62','#B2182B']
C_CLU5  = ['#E64B35','#F39B7F','#3C5488','#4DBBD5','#00A087']
MODE_C  = ['#E64B35','#4DBBD5','#00A087']

WO = [0, 15, 30, 45, 60, 75]
DO = [-5, 0, 5, 10]
WL = ['0°','15°','30°','45°','60°','75°']
DL = ['−5','0','5','10']

FIRST = ["projected area","dx","dy","dz","surface area","width","cross-line"]
SH = {"projected area":"$A_{proj}$","dx":"$d_x$","dy":"$d_y$","dz":"$d_z$",
      "surface area":"$A_{surf}$","width":"$w$","cross-line":"$L_{cl}$",
      "D":"$D$","R":"$R$","V":"$V$","C":"$C$"}

def pn(x):
    if pd.isna(x): return np.nan
    if isinstance(x, (int, float, np.number)): return float(x)
    m = re.search(r"[-+]?\d*\.?\d+", str(x))
    return float(m.group()) if m else np.nan

def setup_rc():
    plt.rcParams.update({
        "figure.dpi":150, "savefig.dpi":600,
        "font.size":7.5, "axes.titlesize":8, "axes.labelsize":7.5,
        "xtick.labelsize":6.5, "ytick.labelsize":6.5, "legend.fontsize":6,
        "axes.linewidth":0.5, "xtick.major.width":0.5, "ytick.major.width":0.5,
        "xtick.direction":"in", "ytick.direction":"in",
        "xtick.major.size":2.5, "ytick.major.size":2.5,
        "xtick.major.pad":2, "ytick.major.pad":2,
        "font.family":"sans-serif",
        "font.sans-serif":["Arial","DejaVu Sans"],
        "mathtext.fontset":"dejavusans",
        "axes.spines.top":True, "axes.spines.right":True,
        "legend.frameon":False, "legend.borderpad":0.2,
        "legend.handlelength":1.2, "legend.handletextpad":0.3,
        "svg.fonttype":"path",
    })

def sv(name, fig=None):
    """Save figure as both PNG and SVG."""
    if fig is None: fig = plt.gcf()
    # Save PNG
    fig.savefig(OUT / name, bbox_inches='tight', dpi=600,
                facecolor='white', edgecolor='none', pad_inches=0.03)
    # Save SVG (replace .png extension with .svg)
    svg_name = name.replace('.png', '.svg')
    fig.savefig(OUT / svg_name, bbox_inches='tight', format='svg',
                facecolor='white', edgecolor='none', pad_inches=0.03)
    plt.close(fig)
    print(f"  ✓ {name} + {svg_name}")

setup_rc()

# ══════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  LOADING DATA")
print("═"*60)

df = pd.read_excel(EXCEL, sheet_name="Sheet1")
df['dsh'] = df['Δσh'].apply(pn)
df['wsda'] = df['WSDA'].apply(pn)
print(f"  Samples: {len(df)}")

# ══════════════════════════════════════════════════════════════
# PCA + CLUSTERING (needed for multiple figures)
# ══════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  PCA + CLUSTERING")
print("═"*60)

X = df[FIRST].values.astype(float)
sc = StandardScaler()
Xz = sc.fit_transform(X)
pca_full = PCA(random_state=SEED).fit(Xz)
pca = PCA(n_components=4, random_state=SEED).fit(Xz)
scores = pca.transform(Xz)
for i in range(4):
    df[f'PC{i+1}'] = scores[:, i]

Z_pca = scores[:, :3]
km = KMeans(n_clusters=3, random_state=SEED, n_init=30)
df['mode'] = km.fit_predict(Z_pca)
sil_k3 = silhouette_score(Z_pca, df['mode'])

sil_ks = {}
for k in range(2, 7):
    labs = KMeans(n_clusters=k, random_state=SEED, n_init=20).fit_predict(Z_pca)
    sil_ks[k] = silhouette_score(Z_pca, labs)

# Sort modes by mean wsda
proto = df.groupby('mode')[FIRST + ['D','R','V','C','dsh','wsda']].mean()
mode_order = proto['wsda'].sort_values().index.tolist()
mode_map = {old: new for new, old in enumerate(mode_order)}
df['mode'] = df['mode'].map(mode_map)
proto = df.groupby('mode')[FIRST + ['D','R','V','C','dsh','wsda']].mean()

MN = {0:'Longitudinal-planar', 1:'Deflected-contained', 2:'Deflected-penetrating'}
for m in range(3):
    p = proto.loc[m]
    print(f"  M{m} ({MN[m]}): wsda={p['wsda']:.0f}°, dsh={p['dsh']:.1f}, "
          f"dz={p['dz']:.1f}, dx={p['dx']:.1f}, w={p['width']:.5f}, C={p['C']:.2f}")

# ══════════════════════════════════════════════════════════════
#                    PART A: Fig 1 – 9
# ══════════════════════════════════════════════════════════════
print("\n" + "█"*60)
print("  PART A: PHYSICAL PARAMETER FIGURES (Fig 1–9)")
print("█"*60)

# ─────────────────────────────────────
# FIG 1: Core physical parameter evolution (2×3)
# ─────────────────────────────────────
print("\n── Fig 1 ──")

def plot_lines_wsda(ax, met, ylabel, scale=1, legend=False):
    for iw, w in enumerate(WO):
        sub = df[df['wsda'] == w]
        ms = [sub[sub['dsh'] == d][met].mean() * scale for d in DO]
        ax.plot(range(4), ms, 'o-', color=C_WSDA6[iw], markersize=3, lw=0.9,
                markeredgecolor='white', markeredgewidth=0.2, label=f'{w}°')
    ax.set_xticks(range(4)); ax.set_xticklabels(DL, fontsize=6)
    ax.set_xlabel('$\\Delta\\sigma_h$ (MPa)', fontsize=7)
    ax.set_ylabel(ylabel, fontsize=7)
    if legend:
        ax.legend(title='WSDA', fontsize=5, title_fontsize=5.5, ncol=3,
                  handlelength=1, columnspacing=0.4, labelspacing=0.25,
                  loc='upper right', borderpad=0.2)

def plot_lines_dsh(ax, met, ylabel, scale=1, legend=False):
    for id_, d in enumerate(DO):
        sub = df[df['dsh'] == d]
        ms = [sub[sub['wsda'] == w][met].mean() * scale for w in WO]
        ax.plot(range(6), ms, 'o-', color=C_DSH4[id_], markersize=3, lw=0.9,
                markeredgecolor='white', markeredgewidth=0.2, label=f'{d} MPa')
    ax.set_xticks(range(6)); ax.set_xticklabels(WL, fontsize=6)
    ax.set_xlabel('WSDA', fontsize=7)
    ax.set_ylabel(ylabel, fontsize=7)
    if legend:
        ax.legend(title='$\\Delta\\sigma_h$', fontsize=5, title_fontsize=5.5, ncol=2,
                  handlelength=1, columnspacing=0.4, labelspacing=0.25,
                  loc='best', borderpad=0.2)

fig, axes = plt.subplots(2, 3, figsize=(7.08, 4.2))
plot_lines_wsda(axes[0,0], 'dz', 'Fracture height $d_z$ (m)', legend=True)
axes[0,0].text(-0.16, 1.05, 'a', transform=axes[0,0].transAxes, fontsize=10, fontweight='bold')

plot_lines_wsda(axes[0,1], 'width', 'Width $w$ (×$10^{-3}$ m)', scale=1000)
axes[0,1].text(-0.16, 1.05, 'b', transform=axes[0,1].transAxes, fontsize=10, fontweight='bold')

plot_lines_dsh(axes[0,2], 'width', 'Width $w$ (×$10^{-3}$ m)', scale=1000, legend=True)
axes[0,2].axvspan(2.7, 3.3, alpha=0.08, color='red', zorder=0)
axes[0,2].text(-0.16, 1.05, 'c', transform=axes[0,2].transAxes, fontsize=10, fontweight='bold')

plot_lines_dsh(axes[1,0], 'dx', 'Lateral deflection $d_x$ (m)')
axes[1,0].text(-0.16, 1.05, 'd', transform=axes[1,0].transAxes, fontsize=10, fontweight='bold')

plot_lines_dsh(axes[1,1], 'dy', 'Longitudinal extent $d_y$ (m)')
axes[1,1].text(-0.16, 1.05, 'e', transform=axes[1,1].transAxes, fontsize=10, fontweight='bold')

plot_lines_dsh(axes[1,2], 'C', 'C $C$ = $d_y/d_x$')
axes[1,2].text(-0.16, 1.05, 'f', transform=axes[1,2].transAxes, fontsize=10, fontweight='bold')

fig.tight_layout(h_pad=2.0, w_pad=2.0)
sv("Fig1_Parameter_evolution.png", fig)

# ─────────────────────────────────────
# FIG 2: Cluster position effects (1×4 boxplots)
# ─────────────────────────────────────
print("── Fig 2 ──")
fig, axes = plt.subplots(1, 4, figsize=(7.08, 2.2))
mets_c = [('width','Width $w$ (×$10^{-3}$ m)',1000),
           ('dx','$d_x$ (m)',1),
           ('D','Planarity $D$',1),
           ('C','C $C$',1)]
for mi, (met, yl, sc2) in enumerate(mets_c):
    ax = axes[mi]
    data = [df[df['Index'] == ci][met].values * sc2 for ci in range(1, 6)]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                    medianprops=dict(color='#2C3E50', lw=1),
                    whiskerprops=dict(lw=0.4), capprops=dict(lw=0.4),
                    flierprops=dict(marker='.', markersize=1.5, alpha=0.4))
    for j, patch in enumerate(bp['boxes']):
        patch.set_facecolor(C_CLU5[j]); patch.set_alpha(0.7)
        patch.set_edgecolor('#2C3E50'); patch.set_linewidth(0.3)
    ax.set_xticklabels(['C1','C2','C3','C4','C5'], fontsize=5.5)
    ax.set_ylabel(yl, fontsize=6.5); ax.set_xlabel('Cluster', fontsize=6.5)
    ax.tick_params(axis='y', labelsize=5.5)
    ax.text(-0.2, 1.06, chr(97+mi), transform=ax.transAxes, fontsize=9, fontweight='bold')
fig.tight_layout(w_pad=1.5)
sv("Fig2_Cluster_effects.png", fig)

# ─────────────────────────────────────
# FIG 3: WSDA × Δσh heatmaps (2×3)
# ─────────────────────────────────────
print("── Fig 3 ──")
mets_h = [('dz','$d_z$ (m)','%.1f'), ('width','$w$ (m)','%.4f'),
           ('dx','$d_x$ (m)','%.1f'), ('D','$D$','%.3f'),
           ('V','$V$ (m³)','%.1f'), ('C','$C$','%.2f')]
cmap_g = LinearSegmentedColormap.from_list('cg', ['#F7FCF5','#C7E9C0','#74C476','#238B45','#00441B'])
cmap_rb = LinearSegmentedColormap.from_list('crb', ['#2166AC','#92C5DE','#F7F7F7','#EF8A62','#B2182B'])

fig, axes = plt.subplots(2, 3, figsize=(7.08, 4.0))
axes_flat = axes.flatten()
for mi, (met, tit, fmt) in enumerate(mets_h):
    ax = axes_flat[mi]
    pv = df.pivot_table(values=met, index='wsda', columns='dsh', aggfunc='mean')
    pv = pv.reindex(index=WO, columns=DO)
    v = pv.values
    cm = cmap_rb if met == 'C' else cmap_g
    im = ax.imshow(v, cmap=cm, aspect='auto', interpolation='nearest')
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            val = v[i, j]
            bg = (val - v.min()) / (v.max() - v.min() + 1e-12)
            tc = 'white' if (bg > 0.6 or bg < 0.2) else 'black'
            ax.text(j, i, fmt % val, ha='center', va='center', fontsize=5, color=tc, fontweight='bold')
    ax.set_xticks(range(4)); ax.set_xticklabels(DL, fontsize=5.5)
    ax.set_yticks(range(6)); ax.set_yticklabels(WL, fontsize=5.5)
    ax.set_xlabel('$\\Delta\\sigma_h$ (MPa)', fontsize=6.5)
    ax.set_ylabel('WSDA', fontsize=6.5)
    ax.set_title(tit, fontsize=7, fontweight='bold', pad=3)
    cb = plt.colorbar(im, ax=ax, shrink=0.75, aspect=12, pad=0.04)
    cb.ax.tick_params(labelsize=5)
    ax.text(-0.3, 1.06, chr(97+mi), transform=ax.transAxes, fontsize=9, fontweight='bold')
fig.tight_layout(h_pad=2.2, w_pad=3.0)
sv("Fig3_Heatmaps.png", fig)

# ─────────────────────────────────────
# FIG 4: PCA + Clustering (2×3)
# ─────────────────────────────────────
print("── Fig 4 ──")
fig = plt.figure(figsize=(7.08, 5.0))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.45)
expl = pca_full.explained_variance_ratio_
cum = np.cumsum(expl)

# (a) Scree
ax = fig.add_subplot(gs[0, 0])
x_idx = np.arange(1, len(expl) + 1)
ax.bar(x_idx, expl*100, color='#3C5488', alpha=0.85, width=0.55, edgecolor='#2C3E50', lw=0.3)
ax2 = ax.twinx()
ax2.plot(x_idx, cum*100, 'o-', color='#E64B35', markersize=3, lw=0.9, mec='white', mew=0.2)
ax2.axhline(90, color='gray', ls='--', lw=0.3, alpha=0.5)
ax.set_xlabel('PC index'); ax.set_ylabel('Variance (%)')
ax2.set_ylabel('Cumulative (%)'); ax.set_xticks(x_idx); ax2.set_ylim(0, 105)
ax.text(-0.2, 1.06, 'a', transform=ax.transAxes, fontsize=10, fontweight='bold')

# (b) Biplot
ax = fig.add_subplot(gs[0, 1])
ld = pca.components_.T
th_c = np.linspace(0, 2*np.pi, 100)
ax.plot(np.cos(th_c), np.sin(th_c), 'k-', lw=0.2, alpha=0.2)
ax.axhline(0, color='k', lw=0.2, alpha=0.3); ax.axvline(0, color='k', lw=0.2, alpha=0.3)
offsets = {"projected area":(5,-8), "dx":(-25,5), "dy":(5,-8), "dz":(5,3),
           "surface area":(5,5), "width":(-35,3), "cross-line":(-30,-5)}
for i, nm in enumerate(FIRST):
    ax.annotate('', xy=(ld[i,0], ld[i,1]), xytext=(0,0),
                arrowprops=dict(arrowstyle='->', color='#3C5488', lw=1))
    ox, oy = offsets.get(nm, (4, 3))
    ax.annotate(SH[nm], (ld[i,0], ld[i,1]), fontsize=6, textcoords='offset points',
                xytext=(ox, oy), color='#2C3E50')
ax.set_xlabel(f'PC1 ({expl[0]*100:.1f}%)'); ax.set_ylabel(f'PC2 ({expl[1]*100:.1f}%)')
ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_aspect('equal')
ax.text(-0.2, 1.06, 'b', transform=ax.transAxes, fontsize=10, fontweight='bold')

# (c) PC scatter
ax = fig.add_subplot(gs[0, 2])
for m in range(3):
    mask = df['mode'] == m
    ax.scatter(df.loc[mask,'PC1'], df.loc[mask,'PC2'], c=MODE_C[m], s=16, alpha=0.8,
               edgecolors='#2C3E50', linewidths=0.15, label=MN[m], zorder=3)
ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
ax.legend(fontsize=5, markerscale=0.7, handletextpad=0.2, borderpad=0.2, loc='best')
ax.text(-0.2, 1.06, 'c', transform=ax.transAxes, fontsize=10, fontweight='bold')

# (d) Silhouette vs k
ax = fig.add_subplot(gs[1, 0])
ks = sorted(sil_ks.keys()); ss = [sil_ks[k] for k in ks]
ax.plot(ks, ss, 'o-', color='#3C5488', markersize=4, lw=1, mec='white', mew=0.2)
ax.axvline(3, color='#E64B35', ls='--', lw=0.6, alpha=0.6)
ax.set_xlabel('Number of clusters $k$'); ax.set_ylabel('Silhouette score')
ax.set_xticks(ks)
ax.text(-0.2, 1.06, 'd', transform=ax.transAxes, fontsize=10, fontweight='bold')

# (e) Mode fraction by WSDA
ax = fig.add_subplot(gs[1, 1])
tab = pd.crosstab(df['wsda'], df['mode'], normalize='index').reindex(index=WO)
bot = np.zeros(len(tab)); x_b = np.arange(len(tab))
for m in range(3):
    v = tab[m].values if m in tab.columns else np.zeros(len(tab))
    ax.bar(x_b, v, bottom=bot, width=0.55, color=MODE_C[m], alpha=0.85,
           edgecolor='white', lw=0.3, label=MN[m])
    for j, vv in enumerate(v):
        if vv > 0.12:
            ax.text(x_b[j], bot[j]+vv/2, f'{vv*100:.0f}%', ha='center', va='center',
                    fontsize=4.5, color='white', fontweight='bold')
    bot += v
ax.set_xticks(x_b); ax.set_xticklabels(WL); ax.set_xlabel('WSDA'); ax.set_ylabel('Fraction')
ax.set_ylim(0, 1.02)
ax.text(-0.2, 1.06, 'e', transform=ax.transAxes, fontsize=10, fontweight='bold')

# (f) Mode fraction by Δσh
ax = fig.add_subplot(gs[1, 2])
tab2 = pd.crosstab(df['dsh'], df['mode'], normalize='index').reindex(index=DO)
bot = np.zeros(len(tab2)); x_b = np.arange(len(tab2))
for m in range(3):
    v = tab2[m].values if m in tab2.columns else np.zeros(len(tab2))
    ax.bar(x_b, v, bottom=bot, width=0.55, color=MODE_C[m], alpha=0.85,
           edgecolor='white', lw=0.3, label=MN[m])
    for j, vv in enumerate(v):
        if vv > 0.12:
            ax.text(x_b[j], bot[j]+vv/2, f'{vv*100:.0f}%', ha='center', va='center',
                    fontsize=4.5, color='white', fontweight='bold')
    bot += v
ax.set_xticks(x_b); ax.set_xticklabels(DL)
ax.set_xlabel('$\\Delta\\sigma_h$ (MPa)'); ax.set_ylabel('Fraction')
ax.set_ylim(0, 1.02)
ax.legend(fontsize=5, ncol=1, loc='upper right', handletextpad=0.2, borderpad=0.2)
ax.text(-0.2, 1.06, 'f', transform=ax.transAxes, fontsize=10, fontweight='bold')

sv("Fig4_PCA_Clustering.png", fig)

# ─────────────────────────────────────
# FIG 5: Mode prototype radar
# ─────────────────────────────────────
print("── Fig 5 ──")
fig, ax = plt.subplots(figsize=(3.54, 3.2), subplot_kw=dict(polar=True))
rcols = FIRST + ['D','R','V','C']
rlabels = [SH[c] for c in rcols]
pr = df.groupby('mode')[rcols].mean()
prn = (pr - pr.min()) / (pr.max() - pr.min() + 1e-12)
N_r = len(rcols)
ang = np.linspace(0, 2*np.pi, N_r, endpoint=False).tolist() + [0]
ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
for m in range(3):
    vals = prn.loc[m].values.tolist() + [prn.loc[m].values[0]]
    ax.plot(ang, vals, 'o-', color=MODE_C[m], lw=1, markersize=2.5, label=MN[m])
    ax.fill(ang, vals, color=MODE_C[m], alpha=0.06)
ax.set_xticks(ang[:-1]); ax.set_xticklabels(rlabels, fontsize=5.5)
ax.set_ylim(0, 1.1); ax.set_yticks([0.25,0.5,0.75,1.0])
ax.set_yticklabels(['0.25','0.5','0.75','1.0'], fontsize=4.5, color='gray')
ax.legend(loc='upper right', bbox_to_anchor=(1.42,1.12), fontsize=5.5, frameon=False)
ax.grid(True, lw=0.2, alpha=0.4)
sv("Fig5_Radar.png", fig)

# ─────────────────────────────────────
# FIG 6: Correlation (Spearman + Partial + Circular Network)
# ─────────────────────────────────────
# ═══════════════════════════════════════════════════════════════
# FIG 6: Combined Spearman/Partial heatmap (a) + Circular Network (b)
# ═══════════════════════════════════════════════════════════════
# INTEGRATION: In your FULL_analysis.py, replace everything from
#   print("── Fig 6 ──")
# down to (and including)
#   edf.to_csv(OUT / "Table_edges.csv", ...)
# with the code below.
#
# ALSO ADD to imports at top of file:
#   from matplotlib.patches import Ellipse
#   (Polygon is already imported)
# ═══════════════════════════════════════════════════════════════

print("── Fig 6 ──")

# Variable order: envelope → geometry → physical (contiguous on circle)
FIG6_V = ["dx","dy","dz",
          "projected area","surface area","width","cross-line",
          "D","R","V","C"]
FIG6_L = [SH[v] for v in FIG6_V]
_n6 = len(FIG6_V)
GRP_ENV = [0,1,2]       # dx, dy, dz — envelope
GRP_GEO = [3,4,5,6]     # Aproj, Asurf, w, Lcl — geometry
GRP_PHY = [7,8,9,10]    # D, R, V, C — physical

# Compute Spearman
spearman6 = df[FIG6_V].corr(method='spearman').values

# Compute Partial (GraphicalLasso)
_X6 = df[FIG6_V].values.astype(float)
_sc6 = StandardScaler(); _Xz6 = _sc6.fit_transform(_X6)
_glcv6 = GraphicalLassoCV(cv=5, max_iter=500); _glcv6.fit(_Xz6)
_P6 = _glcv6.precision_; _dd6 = np.sqrt(np.diag(_P6))
pcorr6 = -_P6 / np.outer(_dd6, _dd6); np.fill_diagonal(pcorr6, 1.0)

# ── Figure: side-by-side ──
fig = plt.figure(figsize=(7.48, 4.5))
gs6 = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.15], wspace=0.30)

# ════════════════════════════════════════
# (a) Combined heatmap: lower-left=Spearman, upper-right=Partial
# ════════════════════════════════════════
ax_h = fig.add_subplot(gs6[0])

cmap_spear = LinearSegmentedColormap.from_list('spear', [
    '#2166AC','#4393C3','#92C5DE','#D1E5F0','#F7F7F7',
    '#FDDBC7','#F4A582','#D6604D','#B2182B'])
cmap_partial = LinearSegmentedColormap.from_list('partial', [
    '#40004B','#762A83','#9970AB','#C2A5CF','#F7F7F7',
    '#A6DBA0','#5AAE61','#1B7837','#00441B'])
_norm11 = mcolors.Normalize(-1, 1)

for i in range(_n6):
    for j in range(_n6):
        if i == j:
            tri_l = plt.Polygon([[j,_n6-i],[j+1,_n6-i],[j,_n6-i-1]],
                                color=cmap_spear(_norm11(1.0)))
            tri_u = plt.Polygon([[j,_n6-i-1],[j+1,_n6-i],[j+1,_n6-i-1]],
                                color=cmap_partial(_norm11(1.0)))
            ax_h.add_patch(tri_l); ax_h.add_patch(tri_u)
        elif i > j:
            val = spearman6[i,j]
            rect = plt.Rectangle((j,_n6-i-1),1,1, facecolor=cmap_spear(_norm11(val)),
                                 edgecolor='white', lw=0.3)
            ax_h.add_patch(rect)
            tc = 'white' if abs(val) > 0.55 else 'black'
            ax_h.text(j+0.5, _n6-i-0.5, f'{val:.2f}', ha='center', va='center',
                      fontsize=4.0, color=tc, fontweight='bold')
        else:
            val = pcorr6[i,j]
            rect = plt.Rectangle((j,_n6-i-1),1,1, facecolor=cmap_partial(_norm11(val)),
                                 edgecolor='white', lw=0.3)
            ax_h.add_patch(rect)
            tc = 'white' if abs(val) > 0.55 else 'black'
            ax_h.text(j+0.5, _n6-i-0.5, f'{val:.2f}', ha='center', va='center',
                      fontsize=4.0, color=tc, fontweight='bold')

ax_h.set_xlim(0,_n6); ax_h.set_ylim(0,_n6); ax_h.set_aspect('equal')
ax_h.set_xticks([i+0.5 for i in range(_n6)])
ax_h.set_xticklabels(FIG6_L, rotation=45, ha='left', fontsize=5.5)
ax_h.xaxis.set_ticks_position('top'); ax_h.xaxis.set_label_position('top')
ax_h.set_yticks([i+0.5 for i in range(_n6)])
ax_h.set_yticklabels(FIG6_L[::-1], fontsize=5.5)
ax_h.tick_params(axis='both', length=0)
for sp in ax_h.spines.values(): sp.set_visible(False)
ax_h.plot([0,_n6],[_n6,0], color='#555', lw=0.5, alpha=0.3, zorder=10)
ax_h.text(-0.08, 1.08, 'a', transform=ax_h.transAxes, fontsize=11, fontweight='bold')

# ════════════════════════════════════════
# (b) Circular network with 3 ellipse groups
# ════════════════════════════════════════
ax_n = fig.add_subplot(gs6[1]); ax_n.set_aspect('equal'); ax_n.axis('off')

_ethr = 0.15
_angles6 = np.linspace(np.pi/2, np.pi/2 - 2*np.pi, _n6, endpoint=False)
_xy6 = np.column_stack([np.cos(_angles6), np.sin(_angles6)])

_imp6 = np.array([sum(abs(pcorr6[i,j]) for j in range(_n6)
                       if j!=i and abs(pcorr6[i,j])>=_ethr)
                   for i in range(_n6)])
_imp6_min, _imp6_max = _imp6.min(), _imp6.max()

_cm_n6 = LinearSegmentedColormap.from_list('ni6',
    ['#FFFFCC','#FED976','#FD8D3C','#E31A1C','#BD0026'])
_cm_ep6 = LinearSegmentedColormap.from_list('ep6',
    ['#D1ECE0','#66C2A5','#1B7837'])
_cm_en6 = LinearSegmentedColormap.from_list('en6',
    ['#F5CBCB','#E08080','#C0392B'])
_norm_n6 = mcolors.Normalize(vmin=_imp6_min, vmax=_imp6_max)

_edges6 = []
for i in range(_n6):
    for j in range(i+1, _n6):
        w = pcorr6[i,j]
        if abs(w) >= _ethr: _edges6.append((i,j,w))
_max_ew6 = max(abs(e[2]) for e in _edges6) if _edges6 else 1.0
_norm_e6 = mcolors.Normalize(vmin=0, vmax=_max_ew6)
_edges6.sort(key=lambda e: abs(e[2]))

# ── Ellipse group backgrounds ──
def _draw_ell(ax, idxs, xy, color, label, label_color,
              pad=0.32, alpha=0.10, label_offset=None):
    pts = xy[idxs]; cx, cy = pts.mean(axis=0)
    if len(idxs) >= 3:
        cov = np.cov(pts.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        angle = np.degrees(np.arctan2(eigvecs[1,1], eigvecs[0,1]))
        w = 2.2*np.sqrt(eigvals[1])+pad*2
        h = 2.2*np.sqrt(eigvals[0])+pad*2
    else:
        dx_r = pts[:,0].max()-pts[:,0].min()
        dy_r = pts[:,1].max()-pts[:,1].min()
        w = max(dx_r+pad*2, 0.6); h = max(dy_r+pad*2, 0.6); angle = 0
    w = max(w, 0.75); h = max(h, 0.55)
    ax.add_patch(Ellipse((cx,cy), w, h, angle=angle, fc=color,
                          alpha=alpha, ec=color, lw=1.0, zorder=0))
    if label_offset:
        lx, ly = label_offset
    else:
        d = np.hypot(cx, cy)
        if d < 0.01: lx, ly = cx, cy-h/2-0.22
        else:
            dr = np.array([cx,cy])/d
            lx = cx+dr[0]*(max(w,h)/2+0.18)
            ly = cy+dr[1]*(max(w,h)/2+0.18)
    ax.text(lx, ly, label, ha='center', va='center', fontsize=5.5,
            fontweight='bold', color=label_color, fontstyle='italic',
            bbox=dict(boxstyle='round,pad=0.12', fc='white',
                      ec=label_color, lw=0.6, alpha=0.90), zorder=10)

_draw_ell(ax_n, GRP_ENV, _xy6, '#E67E22',
          'Fracture Envelope\nParameters', '#E67E22',
          label_offset=(1.55, 1.40))
_draw_ell(ax_n, GRP_GEO, _xy6, '#2980B9',
          'Fracture Geometry\nParameters', '#2980B9',
          label_offset=(1.55, -1.35))
_draw_ell(ax_n, GRP_PHY, _xy6, '#C0392B',
          'Fracture Physical\nCharacterization', '#C0392B',
          label_offset=(-1.55, 0.60))

# ── Edges (straight lines) ──
for i, j, w in _edges6:
    x1,y1 = _xy6[i]; x2,y2 = _xy6[j]; aw = abs(w)
    cm = _cm_ep6 if w >= 0 else _cm_en6
    ec = cm(_norm_e6(aw))
    lw = 0.4+4.0*(aw/(_max_ew6+1e-12))
    alp = 0.20+0.65*(aw/(_max_ew6+1e-12))
    ax_n.plot([x1,x2],[y1,y2], color=ec, lw=lw, alpha=alp,
              solid_capstyle='round', zorder=1)

# ── Nodes ──
for i in range(_n6):
    sn = (_imp6[i]-_imp6_min)/(_imp6_max-_imp6_min+1e-12)
    sz = 100+400*sn
    nc = _cm_n6(_norm_n6(_imp6[i]))
    ax_n.scatter(_xy6[i,0], _xy6[i,1], s=sz, c=[nc],
                 edgecolors='#444', linewidths=0.7, zorder=5)

# ── Labels ──
_lr6 = 1.22
for i in range(_n6):
    a = _angles6[i]; lx, ly = np.cos(a)*_lr6, np.sin(a)*_lr6
    ca, sa = np.cos(a), np.sin(a)
    ha = 'center' if abs(ca)<0.2 else ('left' if ca>0 else 'right')
    va = 'center' if abs(sa)<0.2 else ('bottom' if sa>0 else 'top')
    ax_n.text(lx, ly, FIG6_L[i], ha=ha, va=va, fontsize=7,
              fontweight='bold', color='#2C3E50', zorder=6)

ax_n.set_xlim(-1.90, 1.90); ax_n.set_ylim(-1.70, 1.70)
ax_n.text(-0.03, 1.02, 'b', transform=ax_n.transAxes,
          fontsize=11, fontweight='bold')

# ════════════════════════════════════════
# Colorbars
# ════════════════════════════════════════
fig.subplots_adjust(bottom=0.16)
fig.canvas.draw()

bh = ax_h.get_position()
cax_s = fig.add_axes([bh.x0, bh.y0-0.065, bh.width*0.45, 0.015])
sm_s = plt.cm.ScalarMappable(cmap=cmap_spear, norm=_norm11); sm_s.set_array([])
cb_s = fig.colorbar(sm_s, cax=cax_s, orientation='horizontal')
cb_s.ax.tick_params(labelsize=5, length=1.5, width=0.3)
cb_s.outline.set_linewidth(0.3); cb_s.set_ticks([-1,-0.5,0,0.5,1])
cax_s.set_title('Spearman $\\rho_s$', fontsize=6, pad=2, color='#B2182B')

cax_p = fig.add_axes([bh.x0+bh.width*0.55, bh.y0-0.065, bh.width*0.45, 0.015])
sm_p = plt.cm.ScalarMappable(cmap=cmap_partial, norm=_norm11); sm_p.set_array([])
cb_p = fig.colorbar(sm_p, cax=cax_p, orientation='horizontal')
cb_p.ax.tick_params(labelsize=5, length=1.5, width=0.3)
cb_p.outline.set_linewidth(0.3); cb_p.set_ticks([-1,-0.5,0,0.5,1])
cax_p.set_title('Partial $\\rho$', fontsize=6, pad=2, color='#1B7837')

bn = ax_n.get_position()
cax_n1 = fig.add_axes([bn.x0+0.01, bn.y0-0.065, bn.width*0.35, 0.015])
sm_n1 = plt.cm.ScalarMappable(cmap=_cm_n6, norm=_norm_n6); sm_n1.set_array([])
cb_n1 = fig.colorbar(sm_n1, cax=cax_n1, orientation='horizontal')
cb_n1.ax.tick_params(labelsize=5, length=1.5, width=0.3)
cb_n1.outline.set_linewidth(0.3)
cax_n1.set_title('Centrality\nLow → High', fontsize=5, pad=2)

cax_n2 = fig.add_axes([bn.x0+bn.width*0.55, bn.y0-0.065, bn.width*0.35, 0.015])
_cm_comb6 = LinearSegmentedColormap.from_list('ecomb6',
    ['#C0392B','#F5CBCB','#F0F0F0','#D1ECE0','#1B7837'])
_norm_cb6 = mcolors.Normalize(vmin=-_max_ew6, vmax=_max_ew6)
sm_n2 = plt.cm.ScalarMappable(cmap=_cm_comb6, norm=_norm_cb6); sm_n2.set_array([])
cb_n2 = fig.colorbar(sm_n2, cax=cax_n2, orientation='horizontal')
cb_n2.ax.tick_params(labelsize=5, length=1.5, width=0.3)
cb_n2.outline.set_linewidth(0.3)
cax_n2.set_title('Partial $\\rho$\nNeg ↔ Pos', fontsize=5, pad=2)

sv("Fig6_Correlation_Network.png", fig)

# Save edge table
el = []
for i, j, w in _edges6:
    el.append([FIG6_V[i], FIG6_V[j], w, abs(w)])
edf = pd.DataFrame(el, columns=['Var_i','Var_j','Partial_rho','Abs_rho'])
edf = edf.sort_values('Abs_rho', ascending=False)
edf.to_csv(OUT / "Table_edges.csv", index=False, encoding='utf-8-sig')

# ─────────────────────────────────────
# FIG 7: Engineering Phase Diagram
# ─────────────────────────────────────
print("── Fig 7 ──")
fig = plt.figure(figsize=(7.08, 5.5))
gs7 = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.35, height_ratios=[1.2, 1])

md = np.zeros((6,4), dtype=int)
mf = np.zeros((6,4,3))
for iw, w in enumerate(WO):
    for id_, d in enumerate(DO):
        sub = df[(df['wsda']==w) & (df['dsh']==d)]
        ct = sub['mode'].value_counts()
        md[iw, id_] = ct.idxmax()
        for m in range(3):
            mf[iw, id_, m] = (sub['mode']==m).sum() / len(sub)

# (a) Phase diagram with pie charts
ax = fig.add_subplot(gs7[0, :])
mc = ListedColormap([MODE_C[m] for m in range(3)])
ax.imshow(md, cmap=mc, aspect='auto', alpha=0.3, interpolation='nearest', extent=[-0.5,3.5,5.5,-0.5])
for iw in range(6):
    for id_ in range(4):
        fracs = mf[iw, id_]
        sz = 0.32
        inset = ax.inset_axes([id_/4+0.025, 1-(iw+1)/6+0.015, sz/4*1.05, sz/6*1.05],
                              transform=ax.transAxes)
        nonzero = [(f, MODE_C[m]) for m, f in enumerate(fracs) if f > 0]
        if nonzero:
            inset.pie([f for f,_ in nonzero], colors=[c for _,c in nonzero],
                      startangle=90, counterclock=False,
                      wedgeprops=dict(linewidth=0.2, edgecolor='white'))
        inset.set_aspect('equal')

for iw in range(6): ax.axhline(iw-0.5, color='white', lw=0.6)
for id_ in range(4): ax.axvline(id_-0.5, color='white', lw=0.6)
ax.set_xticks(range(4)); ax.set_xticklabels([f'{d} MPa' for d in DL], fontsize=7)
ax.set_yticks(range(6)); ax.set_yticklabels(WL, fontsize=7)
ax.set_xlabel('Interlayer stress differential $\\Delta\\sigma_h$', fontsize=8)
ax.set_ylabel('Well azimuth (WSDA)', fontsize=8)
ax.set_title('Fracture Morphology Phase Diagram', fontsize=9, fontweight='bold', pad=6)
lp = [mpatches.Patch(facecolor=MODE_C[m], alpha=0.55, edgecolor='#2C3E50',
                      label=f'M{m}: {MN[m]}') for m in range(3)]
ax.legend(handles=lp, loc='upper left', fontsize=5.5, frameon=True, fancybox=True,
          framealpha=0.9, edgecolor='gray', borderpad=0.3)
ax.text(-0.06, 1.04, 'a', transform=ax.transAxes, fontsize=11, fontweight='bold')

# (b) Width contour
ax = fig.add_subplot(gs7[1, 0])
wp = df.pivot_table(values='width', index='wsda', columns='dsh', aggfunc='mean').reindex(index=WO, columns=DO)
Zw = wp.values * 1000
xi = np.linspace(-5, 10, 50); yi = np.linspace(0, 75, 50)
Xi, Yi = np.meshgrid(xi, yi)
spl = RectBivariateSpline(WO, DO, Zw); Zi = spl(yi, xi)
cf = ax.contourf(Xi, Yi, Zi, levels=12, cmap='RdYlBu_r', alpha=0.85)
cs = ax.contour(Xi, Yi, Zi, levels=6, colors='#2C3E50', linewidths=0.3, alpha=0.4)
ax.clabel(cs, inline=True, fontsize=4.5, fmt='%.1f')
cb = plt.colorbar(cf, ax=ax, shrink=0.85, aspect=12, pad=0.04)
cb.set_label('$w$ (×$10^{-3}$ m)', fontsize=6); cb.ax.tick_params(labelsize=5)
Xg, Yg = np.meshgrid(DO, WO); ax.scatter(Xg.flatten(), Yg.flatten(), c='k', s=6, zorder=5)
ax.set_xlabel('$\\Delta\\sigma_h$ (MPa)'); ax.set_ylabel('WSDA (°)')
ax.set_title('Fracture width', fontsize=7.5, fontweight='bold', pad=3)
ax.text(-0.18, 1.04, 'b', transform=ax.transAxes, fontsize=10, fontweight='bold')

# (c) dz contour
ax = fig.add_subplot(gs7[1, 1])
dp = df.pivot_table(values='dz', index='wsda', columns='dsh', aggfunc='mean').reindex(index=WO, columns=DO)
Zdz = dp.values
spl2 = RectBivariateSpline(WO, DO, Zdz); Zi2 = spl2(yi, xi)
cf2 = ax.contourf(Xi, Yi, Zi2, levels=12, cmap='YlGnBu', alpha=0.85)
cs2 = ax.contour(Xi, Yi, Zi2, levels=6, colors='#2C3E50', linewidths=0.3, alpha=0.4)
ax.clabel(cs2, inline=True, fontsize=4.5, fmt='%.1f')
cb2 = plt.colorbar(cf2, ax=ax, shrink=0.85, aspect=12, pad=0.04)
cb2.set_label('$d_z$ (m)', fontsize=6); cb2.ax.tick_params(labelsize=5)
ax.scatter(Xg.flatten(), Yg.flatten(), c='k', s=6, zorder=5)
ax.set_xlabel('$\\Delta\\sigma_h$ (MPa)'); ax.set_ylabel('WSDA (°)')
ax.set_title('Fracture height', fontsize=7.5, fontweight='bold', pad=3)
ax.text(-0.18, 1.04, 'c', transform=ax.transAxes, fontsize=10, fontweight='bold')

sv("Fig7_Phase_Diagram.png", fig)

# ─────────────────────────────────────
# FIG 8: Classification chart
# ─────────────────────────────────────
print("── Fig 8 ──")

from scipy.ndimage import gaussian_filter
from matplotlib.colors import to_rgb

fig, ax = plt.subplots(figsize=(4.5, 3.8))

x_lo, x_hi = -8, 13
y_lo, y_hi = 0, 90

xi2 = np.linspace(x_lo, x_hi, 500)
yi2 = np.linspace(y_lo, y_hi, 500)
Xi2, Yi2 = np.meshgrid(xi2, yi2)

cc_arr = []; cm_arr = []
for iw, w in enumerate(WO):
    for id_, d in enumerate(DO):
        cc_arr.append([d, w]); cm_arr.append(md[iw, id_])

interp = NearestNDInterpolator(cc_arr, cm_arr)
Zm = interp(Xi2, Yi2)

mode_bg_deep = {0:'#E74C3C', 1:'#2E86C1', 2:'#27AE60'}

rgb_img = np.zeros((*Zm.shape, 3))
for m in range(3):
    mask_m = (Zm == m).astype(float)
    r, g, b = to_rgb(mode_bg_deep[m])
    rgb_img[..., 0] += mask_m * r
    rgb_img[..., 1] += mask_m * g
    rgb_img[..., 2] += mask_m * b

for ch in range(3):
    rgb_img[..., ch] = gaussian_filter(rgb_img[..., ch], sigma=12)

alpha_bg = 0.40
rgb_blended = rgb_img * alpha_bg + (1 - alpha_bg) * 1.0

ax.imshow(rgb_blended, extent=[x_lo, x_hi, y_lo, y_hi],
          origin='lower', aspect='auto', zorder=0, interpolation='bilinear')

spl3 = RectBivariateSpline(WO, DO, Zw, kx=3, ky=3)
Ziw_raw = spl3(yi2, xi2)
Ziw_smooth = gaussian_filter(Ziw_raw, sigma=6)

contour_levels = [4, 5, 6, 7, 8, 9]
csw = ax.contour(Xi2, Yi2, Ziw_smooth, levels=contour_levels,
                  colors='#444444', linewidths=0.7, linestyles='--', alpha=0.6)
ax.clabel(csw, inline=True, fontsize=5.5,
          fmt=lambda x: f'$w$={int(x)}', inline_spacing=4)

grid_data = []
for iw, w in enumerate(WO):
    for id_, d in enumerate(DO):
        sub = df[(df['wsda'] == w) & (df['dsh'] == d)]
        if len(sub) == 0: continue
        dominant = sub['mode'].value_counts().idxmax()
        mean_v = sub['V'].mean()
        grid_data.append((d, w, dominant, mean_v))

all_v = np.array([g[3] for g in grid_data])
v_min, v_max = all_v.min(), all_v.max()
s_min, s_max = 25, 220; power = 1.8

mode_dot_colors = {0:'#C0392B', 1:'#1A5276', 2:'#1E8449'}

for d_val, w_val, dominant, mean_v in grid_data:
    v_norm = (mean_v - v_min) / (v_max - v_min + 1e-12)
    s = s_min + (s_max - s_min) * (v_norm ** power)
    ax.scatter(d_val, w_val, c=mode_dot_colors[dominant], s=s, alpha=0.9,
               edgecolors='#1C2833', linewidths=0.6, zorder=5)

ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_lo, y_hi)
ax.set_xticks(DO)
ax.set_yticks([0, 15, 30, 45, 60, 75, 90])
ax.set_yticklabels(['0°','15°','30°','45°','60°','75°','90°'])
ax.set_xlabel('$\\Delta\\sigma_h$ (MPa)', fontsize=8)
ax.set_ylabel('WSDA (°)', fontsize=8)
ax.set_title('Fracture Morphology Classification Chart', fontsize=9, fontweight='bold', pad=6)
ax.grid(False)
ax.tick_params(axis='both', labelsize=7, direction='in', length=3, width=0.5)
for spine in ax.spines.values():
    spine.set_visible(True); spine.set_linewidth(0.8); spine.set_color('black')

legend_handles = []
for m in range(3):
    n_samples = (df['mode'] == m).sum()
    legend_handles.append(
        plt.scatter([], [], c=mode_dot_colors[m], s=45, alpha=0.9,
                    edgecolors='#1C2833', linewidths=0.6,
                    label=f'{MN[m]} (n={n_samples})'))

ax.legend(handles=legend_handles, fontsize=5.5, loc='upper center',
          bbox_to_anchor=(0.5, -0.15), ncol=1, markerscale=0.8,
          frameon=True, fancybox=True, framealpha=0.95, edgecolor='gray',
          borderpad=0.4, handletextpad=0.3, labelspacing=0.35)

fig.tight_layout(); fig.subplots_adjust(bottom=0.28)
sv("Fig8_Classification_Chart.png", fig)

# ─────────────────────────────────────
# FIG 9: Cluster × WSDA interaction (1×3)
# ─────────────────────────────────────
print("── Fig 9 ──")
fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.5))

ax = axes[0]
pwc = df.pivot_table(values='width', index='wsda', columns='Index', aggfunc='mean').reindex(index=WO) * 1000
x_b = np.arange(6); bw = 0.13
for ci in range(5):
    ax.bar(x_b + (ci-2)*bw, pwc[ci+1].values, bw, color=C_CLU5[ci], alpha=0.8,
           edgecolor='white', lw=0.2, label=f'C{ci+1}')
ax.set_xticks(x_b); ax.set_xticklabels(WL, fontsize=5.5)
ax.set_xlabel('WSDA'); ax.set_ylabel('$w$ (×$10^{-3}$ m)')
ax.legend(fontsize=4.5, ncol=5, loc='upper right', handletextpad=0.15, columnspacing=0.3, borderpad=0.15)
ax.axvspan(2.65, 3.35, alpha=0.08, color='red', zorder=0)
ax.text(-0.18, 1.06, 'a', transform=ax.transAxes, fontsize=9, fontweight='bold')

ax = axes[1]
pdx = df.pivot_table(values='dx', index='wsda', columns='Index', aggfunc='mean').reindex(index=WO)
for ci in range(5):
    ax.plot(range(6), pdx[ci+1].values, 'o-', color=C_CLU5[ci], markersize=2.5, lw=0.7,
            mec='white', mew=0.15, label=f'C{ci+1}')
ax.set_xticks(range(6)); ax.set_xticklabels(WL, fontsize=5.5)
ax.set_xlabel('WSDA'); ax.set_ylabel('$d_x$ (m)')
ax.legend(fontsize=4.5, ncol=5, loc='upper left', handletextpad=0.15, columnspacing=0.3, borderpad=0.15)
ax.text(-0.18, 1.06, 'b', transform=ax.transAxes, fontsize=9, fontweight='bold')

ax = axes[2]
pD = df.pivot_table(values='D', index='wsda', columns='Index', aggfunc='mean').reindex(index=WO)
for ci in range(5):
    ax.plot(range(6), pD[ci+1].values, 'o-', color=C_CLU5[ci], markersize=2.5, lw=0.7,
            mec='white', mew=0.15, label=f'C{ci+1}')
ax.set_xticks(range(6)); ax.set_xticklabels(WL, fontsize=5.5)
ax.set_xlabel('WSDA'); ax.set_ylabel('Planarity $D$')
ax.text(-0.18, 1.06, 'c', transform=ax.transAxes, fontsize=9, fontweight='bold')

fig.tight_layout(w_pad=1.5)
sv("Fig9_Cluster_interaction.png", fig)

# Save mode tables
proto.to_csv(OUT / "Table_mode_prototypes.csv", encoding='utf-8-sig')
mode_dist = pd.crosstab(df['wsda'], df['mode']).reindex(index=WO)
mode_dist.to_csv(OUT / "Table_mode_by_WSDA.csv", encoding='utf-8-sig')

print("\n  ✅ Part A complete: Fig 1–9 generated")


# ══════════════════════════════════════════════════════════════
#                    PART B: SEM ANALYSIS
# ══════════════════════════════════════════════════════════════
print("\n" + "█"*60)
print("  PART B: STRUCTURAL EQUATION MODELING (Fig SEM1–5)")
print("█"*60)

# ── Prepare SEM data ──
df_sem = pd.DataFrame({
    'wsda':    df['wsda'].values,
    'dsh':     df['dsh'].values,
    'cluster': df['Index'].astype(float).values,
    'Aproj':   df['projected area'].astype(float).values,
    'dx':      df['dx'].astype(float).values,
    'dy':      df['dy'].astype(float).values,
    'dz':      df['dz'].astype(float).values,
    'Asurf':   df['surface area'].astype(float).values,
    'w':       df['width'].astype(float).values,
    'Lcl':     df['cross-line'].astype(float).values,
    'D':       df['D'].astype(float).values,
    'R':       df['R'].astype(float).values,
    'V':       df['V'].astype(float).values,
    'kappa':   df['C'].astype(float).values,
})
df_sem['wsda2'] = (df_sem['wsda'] - 45.0)**2

sem_cols = list(df_sem.columns)
scaler_sem = StandardScaler()
Zsem = pd.DataFrame(scaler_sem.fit_transform(df_sem[sem_cols]), columns=sem_cols)

# ── Model specification ──
MODEL = """
dx    ~ wsda + cluster
dy    ~ wsda
dz    ~ dsh
w     ~ dsh + dz + wsda2
Asurf ~ dz + dx
Aproj ~ dy + dz
Lcl   ~ dz + dx
D     ~ Aproj + Asurf
R     ~ dz + Lcl
V     ~ w + Asurf
kappa ~ dx + dy
"""

# ── Fit ──
print("\n  Fitting SEM (ML)...")
mod = semopy.Model(MODEL)
res = mod.fit(Zsem)
print(f"  Optimization: {res}")

est = mod.inspect()
paths_df = est[est['op'] == '~'][['lval','rval','Estimate','Std. Err','z-value','p-value']].copy()
paths_df.columns = ['to','from','beta','se','z','pval']
paths_df = paths_df.reset_index(drop=True)

print("\n  Path coefficients:")
print(f"  {'From':>10s} → {'To':<8s}  {'β':>8s}  {'SE':>7s}  {'z':>7s}  {'p':>8s}  Sig")
print("  " + "─"*68)
for _, r in paths_df.iterrows():
    p = r['pval']
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    print(f"  {r['from']:>10s} → {r['to']:<8s}  {r['beta']:>8.4f}  {r['se']:>7.4f}  {r['z']:>7.3f}  {p:>8.4f}  {sig}")

B = {}
for _, r in paths_df.iterrows():
    B[(r['from'], r['to'])] = r['beta']

def beta(fr, to):
    return B.get((fr, to), 0.0)

# ── Fit indices ──
try:
    stats = semopy.calc_stats(mod)
    print("\n  Fit indices:")
    print(stats.T.to_string())
except Exception as e:
    print(f"  (calc_stats: {e})")

# ── R² ──
pred_map = {}
for line in MODEL.strip().split('\n'):
    s = line.strip()
    if '~' in s and not s.startswith('#'):
        lhs, rhs = s.split('~')
        pred_map[lhs.strip()] = [p.strip() for p in rhs.split('+')]

R2 = {}
for var, preds in pred_map.items():
    reg = LinearRegression().fit(Zsem[preds].values, Zsem[var].values)
    R2[var] = reg.score(Zsem[preds].values, Zsem[var].values)

print("\n  R² values:")
for var in sorted(R2, key=R2.get, reverse=True):
    q = 'strong' if R2[var] >= 0.67 else 'moderate' if R2[var] >= 0.33 else 'weak'
    print(f"    {var:>8s}: R² = {R2[var]:.4f}  ({q})")

# ── Bootstrap ──
print("\n  Bootstrap (1000 resamples)...")
NBOOT = 1000
boot_betas = {(r['from'], r['to']): [] for _, r in paths_df.iterrows()}
n_ok = 0
for b in range(NBOOT):
    if (b+1) % 250 == 0: print(f"    ... {b+1}/{NBOOT}")
    idx = np.random.choice(len(Zsem), len(Zsem), replace=True)
    Zb = Zsem.iloc[idx].reset_index(drop=True)
    try:
        mb = semopy.Model(MODEL)
        mb.fit(Zb)
        eb = mb.inspect()
        pb = eb[eb['op'] == '~']
        for _, row in pb.iterrows():
            key = (row['rval'], row['lval'])
            if key in boot_betas:
                boot_betas[key].append(row['Estimate'])
        n_ok += 1
    except:
        pass
print(f"  Successful: {n_ok}/{NBOOT}")

boot_rows = []
for (fr, to), vals in boot_betas.items():
    if len(vals) < 50: continue
    arr = np.array(vals)
    mn = np.mean(arr); sd = np.std(arr)
    ci_lo = np.percentile(arr, 2.5); ci_hi = np.percentile(arr, 97.5)
    pval = 2 * max(np.mean(arr < 0) if mn >= 0 else np.mean(arr > 0), 1/len(arr))
    sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else 'ns'
    boot_rows.append({'from': fr, 'to': to, 'beta_orig': beta(fr,to),
                       'beta_boot': mn, 'boot_sd': sd,
                       'ci_lo': ci_lo, 'ci_hi': ci_hi, 'boot_p': pval, 'sig': sig})

bootdf = pd.DataFrame(boot_rows)
bootdf.to_csv(OUT / "Table_SEM_bootstrap.csv", index=False, encoding='utf-8-sig')

SIG = {}
for _, r in bootdf.iterrows():
    SIG[(r['from'], r['to'])] = r['sig']

print("\n  Bootstrap summary:")
for _, r in bootdf.iterrows():
    print(f"    {r['from']:>10s}→{r['to']:<8s}  β={r['beta_orig']:.3f}  "
          f"CI=[{r['ci_lo']:.3f},{r['ci_hi']:.3f}]  {r['sig']}")

# ── Effect decomposition ──
dir1  = beta('dsh','w')
ind1  = beta('dsh','dz') * beta('dz','w')
tot1  = dir1 + ind1
med1  = abs(ind1/tot1)*100 if tot1 != 0 else 0

ind2a = beta('wsda','dx') * beta('dx','kappa')
ind2b = beta('wsda','dy') * beta('dy','kappa')
tot2  = ind2a + ind2b

ind3  = beta('dsh','dz') * beta('dz','Asurf') * beta('Asurf','D')

print(f"\n  Effect decomposition:")
print(f"    Δσh→w: direct={dir1:.4f}, indirect(via dz)={ind1:.4f}, total={tot1:.4f}, mediation={med1:.1f}%")
print(f"    WSDA→C: via dx={ind2a:.4f}, via dy={ind2b:.4f}, total={tot2:.4f}")
print(f"    Δσh→dz→Asurf→D: {ind3:.4f}")
print(f"    45° anomaly (wsda²→w): {beta('wsda2','w'):.4f}")

decomp = pd.DataFrame([
    {'chain':'Δσh→w direct','effect':dir1,'type':'direct'},
    {'chain':'Δσh→dz→w indirect','effect':ind1,'type':'indirect'},
    {'chain':'Δσh→w total','effect':tot1,'type':'total'},
    {'chain':'WSDA→dx→C','effect':ind2a,'type':'indirect'},
    {'chain':'WSDA→dy→C','effect':ind2b,'type':'indirect'},
    {'chain':'WSDA→C total','effect':tot2,'type':'total'},
    {'chain':'Δσh→dz→Asurf→D','effect':ind3,'type':'indirect 3-step'},
    {'chain':'wsda²→w','effect':beta('wsda2','w'),'type':'direct quadratic'},
    {'chain':'Aproj→D','effect':beta('Aproj','D'),'type':'direct'},
    {'chain':'Asurf→D','effect':beta('Asurf','D'),'type':'direct'},
    {'chain':'w→V','effect':beta('w','V'),'type':'direct'},
])
decomp.to_csv(OUT / "Table_SEM_decomposition.csv", index=False, encoding='utf-8-sig')

# ══════════════════════════════════════════════════════════════
# SEM FIGURES
# ══════════════════════════════════════════════════════════════
LABELS = {
    'wsda':'WSDA', 'dsh':'$\\Delta\\sigma_h$', 'cluster':'Cluster', 'wsda2':'WSDA$^2$',
    'dx':'$d_x$', 'dy':'$d_y$', 'dz':'$d_z$', 'w':'$w$',
    'Asurf':'$A_{surf}$', 'Aproj':'$A_{proj}$', 'Lcl':'$L_{cl}$',
    'D':'$D$', 'R':'$R$', 'V':'$V$', 'kappa':'$C$'
}
def lab(v): return LABELS.get(v, v)

# ─────────────────────────────────────
# FIG SEM-1: Main path diagram
# ─────────────────────────────────────
print("\n── Fig SEM-1 ──")
fig, ax = plt.subplots(figsize=(7.48, 5.2))
ax.set_xlim(-1.0, 11.0); ax.set_ylim(-0.5, 9.0); ax.axis('off')

POS = {
    'wsda':(0.5,7.0), 'wsda2':(0.5,5.5), 'dsh':(0.5,3.5), 'cluster':(0.5,1.5),
    'dx':(3.5,7.5), 'dy':(3.5,5.5), 'dz':(3.5,3.5), 'w':(3.5,1.5),
    'Asurf':(6.5,6.5), 'Aproj':(6.5,4.5), 'Lcl':(6.5,2.5),
    'D':(9.5,6.0), 'R':(9.5,3.5), 'V':(9.5,1.5), 'kappa':(9.5,8.0),
}
NCOL = {**{k:'#FDEBD0' for k in ['wsda','wsda2','dsh','cluster']},
        **{k:'#D4E6F1' for k in ['dx','dy','dz','w']},
        **{k:'#D5F5E3' for k in ['Asurf','Aproj','Lcl']},
        **{k:'#FADBD8' for k in ['D','R','V','kappa']}}
ECOL = {**{k:'#E67E22' for k in ['wsda','wsda2','dsh','cluster']},
        **{k:'#2980B9' for k in ['dx','dy','dz','w']},
        **{k:'#27AE60' for k in ['Asurf','Aproj','Lcl']},
        **{k:'#C0392B' for k in ['D','R','V','kappa']}}

bw_n, bh_n = 1.05, 0.6
for nm, (x, y) in POS.items():
    rect = FancyBboxPatch((x-bw_n/2, y-bh_n/2), bw_n, bh_n,
                           boxstyle="round,pad=0.06", facecolor=NCOL[nm],
                           edgecolor=ECOL[nm], linewidth=0.8, zorder=5)
    ax.add_patch(rect)
    ax.text(x, y+0.06, lab(nm), ha='center', va='center', fontsize=7.5,
            fontweight='bold', color='#2C3E50', zorder=6)
    if nm in R2:
        ax.text(x, y-0.16, f'$R^2$={R2[nm]:.2f}', ha='center', va='center',
                fontsize=5, color='#555', zorder=6)

for _, r in paths_df.iterrows():
    fr, to, b_val = r['from'], r['to'], r['beta']
    if fr not in POS or to not in POS: continue
    x1, y1 = POS[fr]; x2, y2 = POS[to]
    sig = SIG.get((fr,to), 'ns')
    if sig == 'ns':
        acol, alp = '#BBBBBB', 0.35
    elif b_val > 0:
        acol, alp = '#C0392B', 0.25 + 0.55*min(abs(b_val),1)
    else:
        acol, alp = '#2980B9', 0.25 + 0.55*min(abs(b_val),1)
    lw = 0.4 + 2.8*min(abs(b_val),1)

    ddx, ddy = x2-x1, y2-y1
    dist = np.hypot(ddx, ddy)
    if dist < 0.01: continue
    sh = 0.58
    rad = 0.08
    if (fr,to) in [('dz','w'),('dz','Asurf'),('dz','Aproj'),('dz','Lcl')]: rad = 0.12
    if (fr,to) in [('dx','Lcl'),('dx','Asurf')]: rad = -0.10

    arrow = FancyArrowPatch(
        (x1+sh*ddx/dist, y1+sh*ddy/dist), (x2-sh*ddx/dist, y2-sh*ddy/dist),
        arrowstyle='->', mutation_scale=9, lw=lw, color=acol, alpha=alp,
        connectionstyle=f'arc3,rad={rad}', zorder=3)
    ax.add_patch(arrow)

    t = 0.5
    mx = (x1+sh*ddx/dist) + t*((x2-sh*ddx/dist)-(x1+sh*ddx/dist)) + (-ddy/dist)*0.22
    my = (y1+sh*ddy/dist) + t*((y2-sh*ddy/dist)-(y1+sh*ddy/dist)) + (ddx/dist)*0.22
    stars = sig.replace('ns','')
    ax.text(mx, my, f'{b_val:.2f}{stars}', ha='center', va='center', fontsize=5,
            color='#2C3E50', fontweight='bold', zorder=7,
            bbox=dict(boxstyle='round,pad=0.08', fc='white', ec='none', alpha=0.88))

for hx, hy, htxt, hc in [(0.5,8.5,'Exogenous','#E67E22'),(3.5,8.5,'Primary geometry','#2980B9'),
                           (6.5,8.2,'Derived geometry','#27AE60'),(9.5,8.5,'Physical indices','#C0392B')]:
    ax.text(hx, hy, htxt, ha='center', va='center', fontsize=7, fontweight='bold', color=hc,
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec=hc, lw=0.6, alpha=0.8))

legs = [Line2D([0],[0],color='#C0392B',lw=2,label='Positive (+)'),
        Line2D([0],[0],color='#2980B9',lw=2,label='Negative (−)'),
        Line2D([0],[0],color='#BBBBBB',lw=1,label='Non-significant'),
        Line2D([0],[0],lw=0,label='*** p<0.001  ** p<0.01  * p<0.05')]
ax.legend(handles=legs, loc='lower left', fontsize=5.5, frameon=True, fancybox=True,
          framealpha=0.92, edgecolor='gray', bbox_to_anchor=(-0.03,-0.06))
ax.set_title('Structural Equation Model — Hydraulic Fracture Morphology Pathways',
             fontsize=9.5, fontweight='bold', pad=8)
sv("Fig_SEM1_Path_Diagram.png", fig)

# ─────────────────────────────────────
# FIG SEM-2: R² bar + Forest plot
# ─────────────────────────────────────
print("── Fig SEM-2 ──")
fig, axes = plt.subplots(1, 2, figsize=(7.48, 3.8), gridspec_kw={'width_ratios':[1,1.3]})

ax = axes[0]
sorted_r2 = sorted(R2.items(), key=lambda x: x[1], reverse=True)
names_r2 = [lab(n) for n,_ in sorted_r2]
vals_r2 = [v for _,v in sorted_r2]
bc = []
for n,_ in sorted_r2:
    if n in ['D','R','V','kappa']: bc.append('#FADBD8')
    elif n in ['Asurf','Aproj','Lcl']: bc.append('#D5F5E3')
    else: bc.append('#D4E6F1')
ax.barh(range(len(names_r2)), vals_r2, color=bc, edgecolor='#2C3E50', linewidth=0.3, height=0.6)
ax.set_yticks(range(len(names_r2))); ax.set_yticklabels(names_r2, fontsize=6.5)
ax.set_xlabel('$R^2$', fontsize=7); ax.set_xlim(0, 1.08); ax.invert_yaxis()
for i, v in enumerate(vals_r2):
    ax.text(v+0.015, i, f'{v:.3f}', va='center', fontsize=5.5)
for thr, c, lbl in [(0.67,'#27AE60','Strong'),(0.33,'#F39C12','Moderate')]:
    ax.axvline(thr, ls='--', lw=0.4, color=c, alpha=0.5)
    ax.text(thr+0.01, len(names_r2)-0.5, lbl, fontsize=4.5, color=c)
ax.text(-0.18, 1.04, 'a', transform=ax.transAxes, fontsize=10, fontweight='bold')

ax = axes[1]
bs = bootdf.sort_values('beta_orig', key=abs, ascending=True).reset_index(drop=True)
for i, (_, r) in enumerate(bs.iterrows()):
    col = '#C0392B' if r['beta_orig'] > 0 else '#2980B9'
    if r['sig'] == 'ns': col = '#AAAAAA'
    ax.plot([r['ci_lo'],r['ci_hi']], [i,i], color=col, lw=1.8, alpha=0.55, solid_capstyle='round')
    ax.plot(r['beta_orig'], i, 'o', color=col, ms=4, mec='white', mew=0.3, zorder=5)
    lbl = f"{lab(r['from'])}→{lab(r['to'])}"
    ax.text(-1.65, i, lbl, va='center', ha='right', fontsize=5, color='#2C3E50')
    ax.text(r['ci_hi']+0.04, i, r['sig'], va='center', fontsize=5, color=col)
ax.axvline(0, lw=0.4, color='black', alpha=0.3)
ax.set_yticks([]); ax.set_xlabel('Standardized β (95% Bootstrap CI)', fontsize=7)
ax.set_xlim(-1.6, 1.6); ax.invert_yaxis()
ax.text(-0.25, 1.04, 'b', transform=ax.transAxes, fontsize=10, fontweight='bold')
fig.tight_layout(w_pad=3)
sv("Fig_SEM2_R2_Forest.png", fig)

# ─────────────────────────────────────
# FIG SEM-3: Effect decomposition
# ─────────────────────────────────────
print("── Fig SEM-3 ──")
fig, axes = plt.subplots(1, 3, figsize=(7.48, 2.8))

ax = axes[0]
eff_a = [dir1, ind1, tot1]
ax.bar(range(3), eff_a, width=0.52, color=['#2980B9','#C0392B','#2C3E50'], alpha=0.8,
       edgecolor='#2C3E50', lw=0.3)
ax.set_xticks(range(3)); ax.set_xticklabels(['Direct\n$\\Delta\\sigma_h$→$w$',
    'Indirect\n$\\Delta\\sigma_h$→$d_z$→$w$','Total'], fontsize=5)
ax.set_ylabel('Standardized β', fontsize=6.5); ax.axhline(0, lw=0.3, color='k')
for i, v in enumerate(eff_a):
    ax.text(i, v+0.015*np.sign(v), f'{v:.3f}', ha='center', fontsize=5.5, fontweight='bold')
ax.set_title('(a) $\\Delta\\sigma_h$ → Width', fontsize=7.5, fontweight='bold')

ax = axes[1]
eff_b = [ind2a, ind2b, tot2]
ax.bar(range(3), eff_b, width=0.52, color=['#2980B9','#C0392B','#2C3E50'], alpha=0.8,
       edgecolor='#2C3E50', lw=0.3)
ax.set_xticks(range(3)); ax.set_xticklabels(['Via $d_x$\nWSDA→$d_x$→$C$',
    'Via $d_y$\nWSDA→$d_y$→$C$','Total'], fontsize=5)
ax.set_ylabel('Standardized β', fontsize=6.5); ax.axhline(0, lw=0.3, color='k')
for i, v in enumerate(eff_b):
    off = 0.015 if v >= 0 else -0.04
    ax.text(i, v+off, f'{v:.3f}', ha='center', fontsize=5.5, fontweight='bold')
ax.set_title('(b) WSDA → $C$', fontsize=7.5, fontweight='bold')

ax = axes[2]
eff_c = [beta('Aproj','D'), beta('Asurf','D')]
ax.bar(range(2), eff_c, width=0.45, color=['#C0392B','#2980B9'], alpha=0.8,
       edgecolor='#2C3E50', lw=0.3)
ax.set_xticks(range(2)); ax.set_xticklabels(['$A_{proj}$→$D$\n(+ planar)',
    '$A_{surf}$→$D$\n(− planar)'], fontsize=5)
ax.set_ylabel('Standardized β', fontsize=6.5); ax.axhline(0, lw=0.3, color='k')
for i, v in enumerate(eff_c):
    off = 0.015 if v >= 0 else -0.04
    ax.text(i, v+off, f'{v:.3f}', ha='center', fontsize=5.5, fontweight='bold')
ax.set_title('(c) Competing effects on $D$', fontsize=7.5, fontweight='bold')

fig.tight_layout(w_pad=2)
sv("Fig_SEM3_Decomposition.png", fig)

# ─────────────────────────────────────
# FIG SEM-4: Partial corr vs SEM comparison
# ─────────────────────────────────────
print("── Fig SEM-4 ──")
fig, axes = plt.subplots(1, 2, figsize=(7.48, 3.5))

# (a) Partial correlation network
ax = axes[0]; ax.set_aspect('equal'); ax.axis('off')
PC_V2 = ["Aproj","dx","dz","Asurf","w","Lcl","D","R","V","kappa"]
PC_V2_map = {"Aproj":"projected area","dx":"dx","dz":"dz","Asurf":"surface area",
             "w":"width","Lcl":"cross-line","D":"D","R":"R","V":"V","kappa":"C"}
Xpc2 = df[[PC_V2_map[v] for v in PC_V2]].values.astype(float)
sc3 = StandardScaler(); Xpc2_z = sc3.fit_transform(Xpc2)
glcv2 = GraphicalLassoCV(cv=5, max_iter=500); glcv2.fit(Xpc2_z)
P2 = glcv2.precision_; dd2 = np.sqrt(np.diag(P2))
pcorr2 = -P2/np.outer(dd2,dd2); np.fill_diagonal(pcorr2, 1.0)

n2 = len(PC_V2)
th2 = np.linspace(0, 2*np.pi, n2, endpoint=False) - np.pi/2
xy2 = np.c_[np.cos(th2), np.sin(th2)]
for i in range(n2):
    for j in range(i+1, n2):
        wt = float(pcorr2[i,j])
        if abs(wt) >= 0.15:
            c = '#C0392B' if wt > 0 else '#2980B9'
            ax.plot([xy2[i,0],xy2[j,0]], [xy2[i,1],xy2[j,1]],
                    lw=0.3+3*abs(wt), alpha=0.15+0.6*abs(wt), color=c, zorder=1)
nc2 = np.array([sum(abs(pcorr2[i,j]) for j in range(n2) if j!=i and abs(pcorr2[i,j])>=0.15) for i in range(n2)])
nsz2 = 50+120*(nc2-nc2.min())/(nc2.max()-nc2.min()+1e-12)
ax.scatter(xy2[:,0], xy2[:,1], s=nsz2, c='white', edgecolors='#2C3E50', lw=0.6, zorder=3)
for i, nm in enumerate(PC_V2):
    a = th2[i]; ha='left' if -np.pi/2<a<np.pi/2 else 'right'
    if abs(abs(a)-np.pi/2)<0.15: ha='center'
    ax.text(xy2[i,0]*1.22, xy2[i,1]*1.22, lab(nm), fontsize=6, ha=ha, va='center', color='#2C3E50')
ax.set_xlim(-1.6,1.6); ax.set_ylim(-1.6,1.6)
ax.set_title('(a) Partial correlation network\n(Exploratory, undirected)', fontsize=7, fontweight='bold')

# (b) SEM directed
ax = axes[1]; ax.set_aspect('equal'); ax.axis('off')
spos = {'dx':(-0.9,0.9),'dz':(-0.9,-0.2),'w':(-0.9,-1.0),
        'Asurf':(0.0,0.6),'Aproj':(0.0,-0.1),'Lcl':(0.0,-0.7),
        'D':(1.0,0.35),'R':(1.0,-0.35),'V':(1.0,-1.0),'kappa':(1.0,1.1)}
for _, r in paths_df.iterrows():
    fr, to = r['from'], r['to']
    if fr in spos and to in spos:
        sig = SIG.get((fr,to),'ns')
        if sig == 'ns': continue
        x1,y1 = spos[fr]; x2,y2 = spos[to]
        c = '#C0392B' if r['beta']>0 else '#2980B9'
        ddx,ddy = x2-x1, y2-y1; d = np.hypot(ddx,ddy)
        if d < 0.01: continue
        sh = 0.18
        arrow = FancyArrowPatch((x1+sh*ddx/d,y1+sh*ddy/d),(x2-sh*ddx/d,y2-sh*ddy/d),
                                 arrowstyle='->',mutation_scale=8,
                                 lw=0.4+2.5*min(abs(r['beta']),1),
                                 color=c,alpha=0.25+0.55*min(abs(r['beta']),1),
                                 connectionstyle='arc3,rad=0.06',zorder=3)
        ax.add_patch(arrow)
        mx = (x1+x2)/2 + (-ddy/d)*0.12
        my = (y1+y2)/2 + (ddx/d)*0.12
        ax.text(mx,my, f'{r["beta"]:.2f}', ha='center',va='center',fontsize=4.5,
                color='#2C3E50',fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.05',fc='white',ec='none',alpha=0.85),zorder=5)
for nm,(x,y) in spos.items():
    ax.scatter(x,y,s=90,c='white',edgecolors='#2C3E50',lw=0.6,zorder=4)
    ax.text(x,y,lab(nm),ha='center',va='center',fontsize=6,fontweight='bold',color='#2C3E50',zorder=5)
ax.set_xlim(-1.4,1.5); ax.set_ylim(-1.4,1.5)
ax.set_title('(b) SEM path model\n(Confirmatory, directed)', fontsize=7, fontweight='bold')

le = [Line2D([0],[0],color='#C0392B',lw=1.5,label='Positive'),
      Line2D([0],[0],color='#2980B9',lw=1.5,label='Negative')]
fig.legend(handles=le, loc='lower center', ncol=2, fontsize=6, bbox_to_anchor=(0.5,-0.01))
fig.tight_layout(w_pad=1); fig.subplots_adjust(bottom=0.07)
sv("Fig_SEM4_Comparison.png", fig)

# ─────────────────────────────────────
# FIG SEM-5: Mechanism chain synthesis
# ─────────────────────────────────────
print("── Fig SEM-5 ──")
fig, ax = plt.subplots(figsize=(7.48, 4.5))
ax.set_xlim(-0.5, 10.5); ax.set_ylim(-0.5, 7.5); ax.axis('off')

def draw_box(ax, x, y, txt, fc, ec='#2C3E50', w=1.4, h=0.9):
    rect = FancyBboxPatch((x-w/2,y-h/2), w, h, boxstyle="round,pad=0.08",
                           fc=fc, ec=ec, lw=1, alpha=0.88, zorder=3)
    ax.add_patch(rect)
    ax.text(x, y, txt, ha='center', va='center', fontsize=6, color='#2C3E50',
            fontweight='bold', zorder=4, linespacing=1.1)

def draw_arr(ax, x1, y1, x2, y2, bv, color, rad=0.0):
    ddx, ddy = x2-x1, y2-y1; d = np.hypot(ddx,ddy); sh=0.75
    arr = FancyArrowPatch((x1+sh*ddx/d,y1+sh*ddy/d),(x2-sh*ddx/d,y2-sh*ddy/d),
                           arrowstyle='->',mutation_scale=12,lw=1.8,color=color,
                           connectionstyle=f'arc3,rad={rad}',zorder=2,alpha=0.8)
    ax.add_patch(arr)
    if bv is not None:
        mx, my = (x1+x2)/2, (y1+y2)/2+0.3
        ax.text(mx, my, f'β={bv:.2f}', ha='center', fontsize=5.5, color=color, fontweight='bold', zorder=5)

# Chain I
y1c = 6.2; c1 = '#C0392B'
ax.text(-0.3, y1c, 'Chain I\nHeight-Width\nTrade-off', ha='right', va='center',
        fontsize=6.5, fontweight='bold', color=c1, linespacing=1.1)
draw_box(ax, 1.5,y1c, '$\\Delta\\sigma_h$ ↑', '#FDEBD0', ec=c1)
draw_box(ax, 4.0,y1c, '$d_z$ ↓\nHeight\ncontainment', '#D4E6F1', ec=c1)
draw_box(ax, 6.5,y1c, '$w$ ↑\nWidth\ncompensation', '#D4E6F1', ec=c1)
draw_box(ax, 9.0,y1c, '$V$ ↑\nVolume gain', '#FADBD8', ec=c1)
draw_arr(ax, 1.5,y1c, 4.0,y1c, beta('dsh','dz'), c1)
draw_arr(ax, 4.0,y1c, 6.5,y1c, beta('dz','w'), c1)
draw_arr(ax, 6.5,y1c, 9.0,y1c, beta('w','V'), c1)

# Chain II
y2c = 3.5; c2 = '#2980B9'
ax.text(-0.3, y2c, 'Chain II\nDeflection\nControl', ha='right', va='center',
        fontsize=6.5, fontweight='bold', color=c2, linespacing=1.1)
draw_box(ax, 1.5,y2c, 'WSDA ↑', '#FDEBD0', ec=c2)
draw_box(ax, 4.0,y2c+0.7, '$d_x$ ↑\nLateral\ndeflection', '#D4E6F1', ec=c2)
draw_box(ax, 4.0,y2c-0.7, '$d_y$ ↓\nLongitudinal\nretraction', '#D4E6F1', ec=c2)
draw_box(ax, 6.5,y2c, '$C$ ↓\nC\ndecrease', '#FADBD8', ec=c2)
draw_box(ax, 9.0,y2c, '$A_{surf}$ ↑\n→ $D$ ↓\nPlanarity loss', '#FADBD8', ec=c2, h=1.1)
draw_arr(ax, 1.5,y2c, 4.0,y2c+0.7, beta('wsda','dx'), c2, rad=0.15)
draw_arr(ax, 1.5,y2c, 4.0,y2c-0.7, beta('wsda','dy'), c2, rad=-0.15)
draw_arr(ax, 4.0,y2c+0.7, 6.5,y2c, beta('dx','kappa'), c2, rad=0.1)
draw_arr(ax, 4.0,y2c-0.7, 6.5,y2c, beta('dy','kappa'), c2, rad=-0.1)
draw_arr(ax, 4.0,y2c+0.7, 9.0,y2c, None, c2, rad=0.25)

# Chain III
y3c = 0.8; c3 = '#27AE60'
ax.text(-0.3, y3c, 'Chain III\n45° Width\nAnomaly', ha='right', va='center',
        fontsize=6.5, fontweight='bold', color=c3, linespacing=1.1)
draw_box(ax, 1.5,y3c, 'WSDA=45°\n(symmetric)', '#FDEBD0', ec=c3)
draw_box(ax, 4.0,y3c, 'Stress shadow\nmaximized', '#FCF3CF', ec=c3)
draw_box(ax, 6.5,y3c, '$w$ ↓↓\nWidth\nsuppression', '#D4E6F1', ec=c3)
draw_box(ax, 9.0,y3c, '$V$ ↓↓\nVolume loss', '#FADBD8', ec=c3)
draw_arr(ax, 1.5,y3c, 4.0,y3c, None, c3)
draw_arr(ax, 4.0,y3c, 6.5,y3c, beta('wsda2','w'), c3)
draw_arr(ax, 6.5,y3c, 9.0,y3c, beta('w','V'), c3)

ax.set_title('SEM-Validated Mechanism Chain Synthesis', fontsize=9.5, fontweight='bold', pad=8)
sv("Fig_SEM5_Chains.png", fig)

# ── Save remaining tables ──
paths_df.to_csv(OUT / "Table_SEM_paths.csv", index=False, encoding='utf-8-sig')
r2_tab = pd.DataFrame([{'variable':lab(k),'R2':v} for k,v in sorted(R2.items(),key=lambda x:x[1],reverse=True)])
r2_tab.to_csv(OUT / "Table_SEM_R2.csv", index=False, encoding='utf-8-sig')

# ══════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  ALL DONE — Output files")
print("═"*60)
for f in sorted(OUT.iterdir()):
    print(f"  {f.name:50s} {f.stat().st_size/1024:.0f} KB")

print(f"\n  KEY SEM RESULTS:")
print(f"    β(Δσh→dz)    = {beta('dsh','dz'):.4f}    ← height containment")
print(f"    β(dz→w)      = {beta('dz','w'):.4f}    ← width compensation")
print(f"    β(wsda→dx)   = {beta('wsda','dx'):.4f}    ← lateral deflection")
print(f"    β(wsda→dy)   = {beta('wsda','dy'):.4f}    ← longitudinal retraction")
print(f"    β(wsda²→w)   = {beta('wsda2','w'):.4f}    ← 45° anomaly")
print(f"    β(Aproj→D)   = {beta('Aproj','D'):.4f}    ← planarity (+)")
print(f"    β(Asurf→D)   = {beta('Asurf','D'):.4f}    ← planarity (−)")
print(f"    β(w→V)       = {beta('w','V'):.4f}    ← volume driver")
print(f"    Mediation: Δσh→dz→w = {med1:.1f}% of total Δσh→w effect")