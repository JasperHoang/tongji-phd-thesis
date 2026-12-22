# -*- coding: utf-8 -*-
"""
Hydraulic Fracture Morphology Analysis — Part B Only
===================================================
This script keeps only Part B (Structural Equation Modeling, Fig SEM1–5)
from the original FULL_analysis.py and removes all Part A plotting (Fig 1–9).

Input:
    EXCEL -> Sheet1 in the Excel workbook

Output:
    SEM-only figures and tables in OUT

Run:
    pip install semopy openpyxl scikit-learn matplotlib --break-system-packages
    python3 FULL_analysis_PartB_only.py
"""

import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.covariance import GraphicalLassoCV

warnings.filterwarnings('ignore')

try:
    import semopy
    print(f"[OK] semopy {semopy.__version__}")
except ImportError:
    os.system("pip install semopy --break-system-packages -q")
    import semopy
    print("[OK] semopy installed")

# ══════════════════════════════════════════════════════════════
# GLOBAL CONFIG
# ══════════════════════════════════════════════════════════════
EXCEL = r"G:\JL\孔隙压裂结果\可解释机器学习\数据.xlsx"
OUT = Path(r"G:\JL\孔隙压裂结果\可解释机器学习\sem_only_output")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
np.random.seed(SEED)

# Basic labels
WO = [0, 15, 30, 45, 60, 75]
DO = [-5, 0, 5, 10]
WL = ['0°', '15°', '30°', '45°', '60°', '75°']
DL = ['−5', '0', '5', '10']


def pn(x):
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x)
    m = re.search(r"[-+]?\d*\.?\d+", str(x))
    return float(m.group()) if m else np.nan


def setup_rc():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "legend.frameon": False,
        "legend.borderpad": 0.2,
        "legend.handlelength": 1.2,
        "legend.handletextpad": 0.3,
        "svg.fonttype": "path",
    })


def sv(name, fig=None):
    if fig is None:
        fig = plt.gcf()
    fig.savefig(OUT / name, bbox_inches='tight', dpi=600,
                facecolor='white', edgecolor='none', pad_inches=0.03)
    svg_name = name.replace('.png', '.svg')
    fig.savefig(OUT / svg_name, bbox_inches='tight', format='svg',
                facecolor='white', edgecolor='none', pad_inches=0.03)
    plt.close(fig)
    print(f"  ✓ {name} + {svg_name}")


setup_rc()

# ══════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════
print("\n" + "═" * 60)
print("  LOADING DATA")
print("═" * 60)

df = pd.read_excel(EXCEL, sheet_name="Sheet1")
df['dsh'] = df['Δσh'].apply(pn)
df['wsda'] = df['WSDA'].apply(pn)
print(f"  Samples: {len(df)}")

# ══════════════════════════════════════════════════════════════
#                    PART B: SEM ANALYSIS
# ══════════════════════════════════════════════════════════════
print("\n" + "█" * 60)
print("  PART B: STRUCTURAL EQUATION MODELING (Fig SEM1–5)")
print("█" * 60)

# ── Prepare SEM data ──
df_sem = pd.DataFrame({
    'wsda': df['wsda'].values,
    'dsh': df['dsh'].values,
    'cluster': df['Index'].astype(float).values,
    'Aproj': df['projected area'].astype(float).values,
    'dx': df['dx'].astype(float).values,
    'dy': df['dy'].astype(float).values,
    'dz': df['dz'].astype(float).values,
    'Asurf': df['surface area'].astype(float).values,
    'w': df['width'].astype(float).values,
    'Lcl': df['cross-line'].astype(float).values,
    'D': df['D'].astype(float).values,
    'R': df['R'].astype(float).values,
    'V': df['V'].astype(float).values,
    'kappa': df['C'].astype(float).values,
})
df_sem['wsda2'] = (df_sem['wsda'] - 45.0) ** 2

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
paths_df = est[est['op'] == '~'][['lval', 'rval', 'Estimate', 'Std. Err', 'z-value', 'p-value']].copy()
paths_df.columns = ['to', 'from', 'beta', 'se', 'z', 'pval']
paths_df = paths_df.reset_index(drop=True)

print("\n  Path coefficients:")
print(f"  {'From':>10s} → {'To':<8s}  {'β':>8s}  {'SE':>7s}  {'z':>7s}  {'p':>8s}  Sig")
print("  " + "─" * 68)
for _, r in paths_df.iterrows():
    p = r['pval']
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    print(f"  {r['from']:>10s} → {r['to']:<8s}  {r['beta']:>8.4f}  {r['se']:>7.4f}  {r['z']:>7.3f}  {p:>8.4f}  {sig}")

B = {(r['from'], r['to']): r['beta'] for _, r in paths_df.iterrows()}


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
    if (b + 1) % 250 == 0:
        print(f"    ... {b + 1}/{NBOOT}")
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
    except Exception:
        pass
print(f"  Successful: {n_ok}/{NBOOT}")

boot_rows = []
for (fr, to), vals in boot_betas.items():
    if len(vals) < 50:
        continue
    arr = np.array(vals)
    mn = np.mean(arr)
    sd = np.std(arr)
    ci_lo = np.percentile(arr, 2.5)
    ci_hi = np.percentile(arr, 97.5)
    pval = 2 * max(np.mean(arr < 0) if mn >= 0 else np.mean(arr > 0), 1 / len(arr))
    sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else 'ns'
    boot_rows.append({
        'from': fr,
        'to': to,
        'beta_orig': beta(fr, to),
        'beta_boot': mn,
        'boot_sd': sd,
        'ci_lo': ci_lo,
        'ci_hi': ci_hi,
        'boot_p': pval,
        'sig': sig,
    })

bootdf = pd.DataFrame(boot_rows)
bootdf.to_csv(OUT / "Table_SEM_bootstrap.csv", index=False, encoding='utf-8-sig')
SIG = {(r['from'], r['to']): r['sig'] for _, r in bootdf.iterrows()}

print("\n  Bootstrap summary:")
for _, r in bootdf.iterrows():
    print(f"    {r['from']:>10s}→{r['to']:<8s}  β={r['beta_orig']:.3f}  CI=[{r['ci_lo']:.3f},{r['ci_hi']:.3f}]  {r['sig']}")

# ── Effect decomposition ──
dir1 = beta('dsh', 'w')
ind1 = beta('dsh', 'dz') * beta('dz', 'w')
tot1 = dir1 + ind1
med1 = abs(ind1 / tot1) * 100 if tot1 != 0 else 0

ind2a = beta('wsda', 'dx') * beta('dx', 'kappa')
ind2b = beta('wsda', 'dy') * beta('dy', 'kappa')
tot2 = ind2a + ind2b

ind3 = beta('dsh', 'dz') * beta('dz', 'Asurf') * beta('Asurf', 'D')

print(f"\n  Effect decomposition:")
print(f"    Δσh→w: direct={dir1:.4f}, indirect(via dz)={ind1:.4f}, total={tot1:.4f}, mediation={med1:.1f}%")
print(f"    WSDA→C: via dx={ind2a:.4f}, via dy={ind2b:.4f}, total={tot2:.4f}")
print(f"    Δσh→dz→Asurf→D: {ind3:.4f}")
print(f"    45° anomaly (wsda²→w): {beta('wsda2', 'w'):.4f}")

decomp = pd.DataFrame([
    {'chain': 'Δσh→w direct', 'effect': dir1, 'type': 'direct'},
    {'chain': 'Δσh→dz→w indirect', 'effect': ind1, 'type': 'indirect'},
    {'chain': 'Δσh→w total', 'effect': tot1, 'type': 'total'},
    {'chain': 'WSDA→dx→C', 'effect': ind2a, 'type': 'indirect'},
    {'chain': 'WSDA→dy→C', 'effect': ind2b, 'type': 'indirect'},
    {'chain': 'WSDA→C total', 'effect': tot2, 'type': 'total'},
    {'chain': 'Δσh→dz→Asurf→D', 'effect': ind3, 'type': 'indirect 3-step'},
    {'chain': 'wsda²→w', 'effect': beta('wsda2', 'w'), 'type': 'direct quadratic'},
    {'chain': 'Aproj→D', 'effect': beta('Aproj', 'D'), 'type': 'direct'},
    {'chain': 'Asurf→D', 'effect': beta('Asurf', 'D'), 'type': 'direct'},
    {'chain': 'w→V', 'effect': beta('w', 'V'), 'type': 'direct'},
])
decomp.to_csv(OUT / "Table_SEM_decomposition.csv", index=False, encoding='utf-8-sig')

# ══════════════════════════════════════════════════════════════
# SEM FIGURES
# ══════════════════════════════════════════════════════════════
LABELS = {
    'wsda': 'WSDA', 'dsh': '$\\Delta\\sigma_h$', 'cluster': 'Cluster', 'wsda2': 'WSDA$^2$',
    'dx': '$d_x$', 'dy': '$d_y$', 'dz': '$d_z$', 'w': '$w$',
    'Asurf': '$A_{surf}$', 'Aproj': '$A_{proj}$', 'Lcl': '$L_{cl}$',
    'D': '$D$', 'R': '$R$', 'V': '$V$', 'kappa': '$C$'
}


def lab(v):
    return LABELS.get(v, v)


# ─────────────────────────────────────
# FIG SEM-1: Main path diagram
# ─────────────────────────────────────
print("\n── Fig SEM-1 ──")
fig, ax = plt.subplots(figsize=(7.48, 5.2))
ax.set_xlim(-1.0, 11.0)
ax.set_ylim(-0.5, 9.0)
ax.axis('off')

POS = {
    'wsda': (0.5, 7.0), 'wsda2': (0.5, 5.5), 'dsh': (0.5, 3.5), 'cluster': (0.5, 1.5),
    'dx': (3.5, 7.5), 'dy': (3.5, 5.5), 'dz': (3.5, 3.5), 'w': (3.5, 1.5),
    'Asurf': (6.5, 6.5), 'Aproj': (6.5, 4.5), 'Lcl': (6.5, 2.5),
    'D': (9.5, 6.0), 'R': (9.5, 3.5), 'V': (9.5, 1.5), 'kappa': (9.5, 8.0),
}
NCOL = {
    **{k: '#FDEBD0' for k in ['wsda', 'wsda2', 'dsh', 'cluster']},
    **{k: '#D4E6F1' for k in ['dx', 'dy', 'dz', 'w']},
    **{k: '#D5F5E3' for k in ['Asurf', 'Aproj', 'Lcl']},
    **{k: '#FADBD8' for k in ['D', 'R', 'V', 'kappa']},
}
ECOL = {
    **{k: '#E67E22' for k in ['wsda', 'wsda2', 'dsh', 'cluster']},
    **{k: '#2980B9' for k in ['dx', 'dy', 'dz', 'w']},
    **{k: '#27AE60' for k in ['Asurf', 'Aproj', 'Lcl']},
    **{k: '#C0392B' for k in ['D', 'R', 'V', 'kappa']},
}

bw_n, bh_n = 1.05, 0.6
for nm, (x, y) in POS.items():
    rect = FancyBboxPatch((x - bw_n / 2, y - bh_n / 2), bw_n, bh_n,
                          boxstyle="round,pad=0.06", facecolor=NCOL[nm],
                          edgecolor=ECOL[nm], linewidth=0.8, zorder=5)
    ax.add_patch(rect)
    ax.text(x, y + 0.06, lab(nm), ha='center', va='center', fontsize=7.5,
            fontweight='bold', color='#2C3E50', zorder=6)
    if nm in R2:
        ax.text(x, y - 0.16, f'$R^2$={R2[nm]:.2f}', ha='center', va='center',
                fontsize=5, color='#555', zorder=6)

for _, r in paths_df.iterrows():
    fr, to, b_val = r['from'], r['to'], r['beta']
    if fr not in POS or to not in POS:
        continue
    x1, y1 = POS[fr]
    x2, y2 = POS[to]
    sig = SIG.get((fr, to), 'ns')
    if sig == 'ns':
        acol, alp = '#BBBBBB', 0.35
    elif b_val > 0:
        acol, alp = '#C0392B', 0.25 + 0.55 * min(abs(b_val), 1)
    else:
        acol, alp = '#2980B9', 0.25 + 0.55 * min(abs(b_val), 1)
    lw = 0.4 + 2.8 * min(abs(b_val), 1)

    ddx, ddy = x2 - x1, y2 - y1
    dist = np.hypot(ddx, ddy)
    if dist < 0.01:
        continue
    sh = 0.58
    rad = 0.08
    if (fr, to) in [('dz', 'w'), ('dz', 'Asurf'), ('dz', 'Aproj'), ('dz', 'Lcl')]:
        rad = 0.12
    if (fr, to) in [('dx', 'Lcl'), ('dx', 'Asurf')]:
        rad = -0.10

    arrow = FancyArrowPatch(
        (x1 + sh * ddx / dist, y1 + sh * ddy / dist),
        (x2 - sh * ddx / dist, y2 - sh * ddy / dist),
        arrowstyle='->', mutation_scale=9, lw=lw, color=acol, alpha=alp,
        connectionstyle=f'arc3,rad={rad}', zorder=3)
    ax.add_patch(arrow)

    t = 0.5
    mx = (x1 + sh * ddx / dist) + t * ((x2 - sh * ddx / dist) - (x1 + sh * ddx / dist)) + (-ddy / dist) * 0.22
    my = (y1 + sh * ddy / dist) + t * ((y2 - sh * ddy / dist) - (y1 + sh * ddy / dist)) + (ddx / dist) * 0.22
    stars = sig.replace('ns', '')
    ax.text(mx, my, f'{b_val:.2f}{stars}', ha='center', va='center', fontsize=5,
            color='#2C3E50', fontweight='bold', zorder=7,
            bbox=dict(boxstyle='round,pad=0.08', fc='white', ec='none', alpha=0.88))

for hx, hy, htxt, hc in [
    (0.5, 8.5, 'Exogenous', '#E67E22'),
    (3.5, 8.5, 'Primary geometry', '#2980B9'),
    (6.5, 8.2, 'Derived geometry', '#27AE60'),
    (9.5, 8.5, 'Physical indices', '#C0392B')
]:
    ax.text(hx, hy, htxt, ha='center', va='center', fontsize=7, fontweight='bold', color=hc,
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec=hc, lw=0.6, alpha=0.8))

legs = [
    Line2D([0], [0], color='#C0392B', lw=2, label='Positive (+)'),
    Line2D([0], [0], color='#2980B9', lw=2, label='Negative (−)'),
    Line2D([0], [0], color='#BBBBBB', lw=1, label='Non-significant'),
    Line2D([0], [0], lw=0, label='*** p<0.001  ** p<0.01  * p<0.05')
]
ax.legend(handles=legs, loc='lower left', fontsize=5.5, frameon=True, fancybox=True,
          framealpha=0.92, edgecolor='gray', bbox_to_anchor=(-0.03, -0.06))
ax.set_title('Structural Equation Model — Hydraulic Fracture Morphology Pathways',
             fontsize=9.5, fontweight='bold', pad=8)
sv("Fig_SEM1_Path_Diagram.png", fig)

# ─────────────────────────────────────
# FIG SEM-2: R² bar + Forest plot
# ─────────────────────────────────────
print("── Fig SEM-2 ──")
fig, axes = plt.subplots(1, 2, figsize=(7.48, 3.8), gridspec_kw={'width_ratios': [1, 1.3]})

ax = axes[0]
sorted_r2 = sorted(R2.items(), key=lambda x: x[1], reverse=True)
names_r2 = [lab(n) for n, _ in sorted_r2]
vals_r2 = [v for _, v in sorted_r2]
bc = []
for n, _ in sorted_r2:
    if n in ['D', 'R', 'V', 'kappa']:
        bc.append('#FADBD8')
    elif n in ['Asurf', 'Aproj', 'Lcl']:
        bc.append('#D5F5E3')
    else:
        bc.append('#D4E6F1')
ax.barh(range(len(names_r2)), vals_r2, color=bc, edgecolor='#2C3E50', linewidth=0.3, height=0.6)
ax.set_yticks(range(len(names_r2)))
ax.set_yticklabels(names_r2, fontsize=6.5)
ax.set_xlabel('$R^2$', fontsize=7)
ax.set_xlim(0, 1.08)
ax.invert_yaxis()
for i, v in enumerate(vals_r2):
    ax.text(v + 0.015, i, f'{v:.3f}', va='center', fontsize=5.5)
for thr, c, lbl in [(0.67, '#27AE60', 'Strong'), (0.33, '#F39C12', 'Moderate')]:
    ax.axvline(thr, ls='--', lw=0.4, color=c, alpha=0.5)
    ax.text(thr + 0.01, len(names_r2) - 0.5, lbl, fontsize=4.5, color=c)
ax.text(-0.18, 1.04, 'a', transform=ax.transAxes, fontsize=10, fontweight='bold')

ax = axes[1]
bs = bootdf.sort_values('beta_orig', key=abs, ascending=True).reset_index(drop=True)
for i, (_, r) in enumerate(bs.iterrows()):
    col = '#C0392B' if r['beta_orig'] > 0 else '#2980B9'
    if r['sig'] == 'ns':
        col = '#AAAAAA'
    ax.plot([r['ci_lo'], r['ci_hi']], [i, i], color=col, lw=1.8, alpha=0.55, solid_capstyle='round')
    ax.plot(r['beta_orig'], i, 'o', color=col, ms=4, mec='white', mew=0.3, zorder=5)
    lbl = f"{lab(r['from'])}→{lab(r['to'])}"
    ax.text(-1.65, i, lbl, va='center', ha='right', fontsize=5, color='#2C3E50')
    ax.text(r['ci_hi'] + 0.04, i, r['sig'], va='center', fontsize=5, color=col)
ax.axvline(0, lw=0.4, color='black', alpha=0.3)
ax.set_yticks([])
ax.set_xlabel('Standardized β (95% Bootstrap CI)', fontsize=7)
ax.set_xlim(-1.6, 1.6)
ax.invert_yaxis()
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
ax.bar(range(3), eff_a, width=0.52, color=['#2980B9', '#C0392B', '#2C3E50'], alpha=0.8,
       edgecolor='#2C3E50', lw=0.3)
ax.set_xticks(range(3))
ax.set_xticklabels(['Direct\n$\\Delta\\sigma_h$→$w$', 'Indirect\n$\\Delta\\sigma_h$→$d_z$→$w$', 'Total'], fontsize=5)
ax.set_ylabel('Standardized β', fontsize=6.5)
ax.axhline(0, lw=0.3, color='k')
for i, v in enumerate(eff_a):
    ax.text(i, v + 0.015 * np.sign(v), f'{v:.3f}', ha='center', fontsize=5.5, fontweight='bold')
ax.set_title('(a) $\\Delta\\sigma_h$ → Width', fontsize=7.5, fontweight='bold')

ax = axes[1]
eff_b = [ind2a, ind2b, tot2]
ax.bar(range(3), eff_b, width=0.52, color=['#2980B9', '#C0392B', '#2C3E50'], alpha=0.8,
       edgecolor='#2C3E50', lw=0.3)
ax.set_xticks(range(3))
ax.set_xticklabels(['Via $d_x$\nWSDA→$d_x$→$C$', 'Via $d_y$\nWSDA→$d_y$→$C$', 'Total'], fontsize=5)
ax.set_ylabel('Standardized β', fontsize=6.5)
ax.axhline(0, lw=0.3, color='k')
for i, v in enumerate(eff_b):
    off = 0.015 if v >= 0 else -0.04
    ax.text(i, v + off, f'{v:.3f}', ha='center', fontsize=5.5, fontweight='bold')
ax.set_title('(b) WSDA → $C$', fontsize=7.5, fontweight='bold')

ax = axes[2]
eff_c = [beta('Aproj', 'D'), beta('Asurf', 'D')]
ax.bar(range(2), eff_c, width=0.45, color=['#C0392B', '#2980B9'], alpha=0.8,
       edgecolor='#2C3E50', lw=0.3)
ax.set_xticks(range(2))
ax.set_xticklabels(['$A_{proj}$→$D$\n(+ planar)', '$A_{surf}$→$D$\n(− planar)'], fontsize=5)
ax.set_ylabel('Standardized β', fontsize=6.5)
ax.axhline(0, lw=0.3, color='k')
for i, v in enumerate(eff_c):
    off = 0.015 if v >= 0 else -0.04
    ax.text(i, v + off, f'{v:.3f}', ha='center', fontsize=5.5, fontweight='bold')
ax.set_title('(c) Competing effects on $D$', fontsize=7.5, fontweight='bold')

fig.tight_layout(w_pad=2)
sv("Fig_SEM3_Decomposition.png", fig)

# ─────────────────────────────────────
# FIG SEM-4: Partial corr vs SEM comparison
# ─────────────────────────────────────
print("── Fig SEM-4 ──")
fig, axes = plt.subplots(1, 2, figsize=(7.48, 3.5))

# (a) Partial correlation network
ax = axes[0]
ax.set_aspect('equal')
ax.axis('off')
PC_V2 = ["Aproj","dx","dz","Asurf","w","Lcl","D","R","V","kappa"]
PC_V2_map = {"Aproj":"projected area","dx":"dx","dz":"dz","Asurf":"surface area",
             "w":"width","Lcl":"cross-line","D":"D","R":"R","V":"V","kappa":"C"}
Xpc2 = df[[PC_V2_map[v] for v in PC_V2]].values.astype(float)
sc3 = StandardScaler()
Xpc2_z = sc3.fit_transform(Xpc2)
glcv2 = GraphicalLassoCV(cv=5, max_iter=500)
glcv2.fit(Xpc2_z)
P2 = glcv2.precision_
dd2 = np.sqrt(np.diag(P2))
pcorr2 = -P2 / np.outer(dd2, dd2)
np.fill_diagonal(pcorr2, 1.0)

n2 = len(PC_V2)
th2 = np.linspace(0, 2 * np.pi, n2, endpoint=False) - np.pi / 2
xy2 = np.c_[np.cos(th2), np.sin(th2)]
for i in range(n2):
    for j in range(i + 1, n2):
        wt = float(pcorr2[i, j])
        if abs(wt) >= 0.15:
            c = '#C0392B' if wt > 0 else '#2980B9'
            ax.plot([xy2[i, 0], xy2[j, 0]], [xy2[i, 1], xy2[j, 1]],
                    lw=0.3 + 3 * abs(wt), alpha=0.15 + 0.6 * abs(wt), color=c, zorder=1)
nc2 = np.array([sum(abs(pcorr2[i, j]) for j in range(n2) if j != i and abs(pcorr2[i, j]) >= 0.15) for i in range(n2)])
nsz2 = 50 + 120 * (nc2 - nc2.min()) / (nc2.max() - nc2.min() + 1e-12)
ax.scatter(xy2[:, 0], xy2[:, 1], s=nsz2, c='white', edgecolors='#2C3E50', lw=0.6, zorder=3)
for i, nm in enumerate(PC_V2):
    a = th2[i]
    ha = 'left' if -np.pi / 2 < a < np.pi / 2 else 'right'
    if abs(abs(a) - np.pi / 2) < 0.15:
        ha = 'center'
    ax.text(xy2[i, 0] * 1.22, xy2[i, 1] * 1.22, lab(nm), fontsize=6, ha=ha, va='center', color='#2C3E50')
ax.set_xlim(-1.6, 1.6)
ax.set_ylim(-1.6, 1.6)
ax.set_title('(a) Partial correlation network\n(Exploratory, undirected)', fontsize=7, fontweight='bold')

# (b) SEM directed
ax = axes[1]
ax.set_aspect('equal')
ax.axis('off')
spos = {
    'dx': (-0.9, 0.9), 'dz': (-0.9, -0.2), 'w': (-0.9, -1.0),
    'Asurf': (0.0, 0.6), 'Aproj': (0.0, -0.1), 'Lcl': (0.0, -0.7),
    'D': (1.0, 0.35), 'R': (1.0, -0.35), 'V': (1.0, -1.0), 'kappa': (1.0, 1.1)
}
for _, r in paths_df.iterrows():
    fr, to = r['from'], r['to']
    if fr in spos and to in spos:
        sig = SIG.get((fr, to), 'ns')
        if sig == 'ns':
            continue
        x1, y1 = spos[fr]
        x2, y2 = spos[to]
        c = '#C0392B' if r['beta'] > 0 else '#2980B9'
        ddx, ddy = x2 - x1, y2 - y1
        d = np.hypot(ddx, ddy)
        if d < 0.01:
            continue
        sh = 0.18
        arrow = FancyArrowPatch((x1 + sh * ddx / d, y1 + sh * ddy / d), (x2 - sh * ddx / d, y2 - sh * ddy / d),
                                arrowstyle='->', mutation_scale=8,
                                lw=0.4 + 2.5 * min(abs(r['beta']), 1),
                                color=c, alpha=0.25 + 0.55 * min(abs(r['beta']), 1),
                                connectionstyle='arc3,rad=0.06', zorder=3)
        ax.add_patch(arrow)
        mx = (x1 + x2) / 2 + (-ddy / d) * 0.12
        my = (y1 + y2) / 2 + (ddx / d) * 0.12
        ax.text(mx, my, f'{r["beta"]:.2f}', ha='center', va='center', fontsize=4.5,
                color='#2C3E50', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.05', fc='white', ec='none', alpha=0.85), zorder=5)
for nm, (x, y) in spos.items():
    ax.scatter(x, y, s=90, c='white', edgecolors='#2C3E50', lw=0.6, zorder=4)
    ax.text(x, y, lab(nm), ha='center', va='center', fontsize=6, fontweight='bold', color='#2C3E50', zorder=5)
ax.set_xlim(-1.4, 1.5)
ax.set_ylim(-1.4, 1.5)
ax.set_title('(b) SEM path model\n(Confirmatory, directed)', fontsize=7, fontweight='bold')

le = [
    Line2D([0], [0], color='#C0392B', lw=1.5, label='Positive'),
    Line2D([0], [0], color='#2980B9', lw=1.5, label='Negative')
]
fig.legend(handles=le, loc='lower center', ncol=2, fontsize=6, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(w_pad=1)
fig.subplots_adjust(bottom=0.07)
sv("Fig_SEM4_Comparison.png", fig)

# ─────────────────────────────────────
# FIG SEM-5: Mechanism chain synthesis
# ─────────────────────────────────────
print("── Fig SEM-5 ──")
fig, ax = plt.subplots(figsize=(7.48, 4.5))
ax.set_xlim(-0.5, 10.5)
ax.set_ylim(-0.5, 7.5)
ax.axis('off')


def draw_box(ax, x, y, txt, fc, ec='#2C3E50', w=1.4, h=0.9):
    rect = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.08",
                          fc=fc, ec=ec, lw=1, alpha=0.88, zorder=3)
    ax.add_patch(rect)
    ax.text(x, y, txt, ha='center', va='center', fontsize=6, color='#2C3E50',
            fontweight='bold', zorder=4, linespacing=1.1)


def draw_arr(ax, x1, y1, x2, y2, bv, color, rad=0.0):
    ddx, ddy = x2 - x1, y2 - y1
    d = np.hypot(ddx, ddy)
    sh = 0.75
    arr = FancyArrowPatch((x1 + sh * ddx / d, y1 + sh * ddy / d), (x2 - sh * ddx / d, y2 - sh * ddy / d),
                          arrowstyle='->', mutation_scale=12, lw=1.8, color=color,
                          connectionstyle=f'arc3,rad={rad}', zorder=2, alpha=0.8)
    ax.add_patch(arr)
    if bv is not None:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + 0.3
        ax.text(mx, my, f'β={bv:.2f}', ha='center', fontsize=5.5, color=color, fontweight='bold', zorder=5)

# Chain I
y1c = 6.2
c1 = '#C0392B'
ax.text(-0.3, y1c, 'Chain I\nHeight-Width\nTrade-off', ha='right', va='center',
        fontsize=6.5, fontweight='bold', color=c1, linespacing=1.1)
draw_box(ax, 1.5, y1c, '$\\Delta\\sigma_h$ ↑', '#FDEBD0', ec=c1)
draw_box(ax, 4.0, y1c, '$d_z$ ↓\nHeight\ncontainment', '#D4E6F1', ec=c1)
draw_box(ax, 6.5, y1c, '$w$ ↑\nWidth\ncompensation', '#D4E6F1', ec=c1)
draw_box(ax, 9.0, y1c, '$V$ ↑\nVolume gain', '#FADBD8', ec=c1)
draw_arr(ax, 1.5, y1c, 4.0, y1c, beta('dsh', 'dz'), c1)
draw_arr(ax, 4.0, y1c, 6.5, y1c, beta('dz', 'w'), c1)
draw_arr(ax, 6.5, y1c, 9.0, y1c, beta('w', 'V'), c1)

# Chain II
y2c = 3.5
c2 = '#2980B9'
ax.text(-0.3, y2c, 'Chain II\nDeflection\nControl', ha='right', va='center',
        fontsize=6.5, fontweight='bold', color=c2, linespacing=1.1)
draw_box(ax, 1.5, y2c, 'WSDA ↑', '#FDEBD0', ec=c2)
draw_box(ax, 4.0, y2c + 0.7, '$d_x$ ↑\nLateral\ndeflection', '#D4E6F1', ec=c2)
draw_box(ax, 4.0, y2c - 0.7, '$d_y$ ↓\nLongitudinal\nretraction', '#D4E6F1', ec=c2)
draw_box(ax, 6.5, y2c, '$C$ ↓\nC\ndecrease', '#FADBD8', ec=c2)
draw_box(ax, 9.0, y2c, '$A_{surf}$ ↑\n→ $D$ ↓\nPlanarity loss', '#FADBD8', ec=c2, h=1.1)
draw_arr(ax, 1.5, y2c, 4.0, y2c + 0.7, beta('wsda', 'dx'), c2, rad=0.15)
draw_arr(ax, 1.5, y2c, 4.0, y2c - 0.7, beta('wsda', 'dy'), c2, rad=-0.15)
draw_arr(ax, 4.0, y2c + 0.7, 6.5, y2c, beta('dx', 'kappa'), c2, rad=0.1)
draw_arr(ax, 4.0, y2c - 0.7, 6.5, y2c, beta('dy', 'kappa'), c2, rad=-0.1)
draw_arr(ax, 4.0, y2c + 0.7, 9.0, y2c, None, c2, rad=0.25)

# Chain III
y3c = 0.8
c3 = '#27AE60'
ax.text(-0.3, y3c, 'Chain III\n45° Width\nAnomaly', ha='right', va='center',
        fontsize=6.5, fontweight='bold', color=c3, linespacing=1.1)
draw_box(ax, 1.5, y3c, 'WSDA=45°\n(symmetric)', '#FDEBD0', ec=c3)
draw_box(ax, 4.0, y3c, 'Stress shadow\nmaximized', '#FCF3CF', ec=c3)
draw_box(ax, 6.5, y3c, '$w$ ↓↓\nWidth\nsuppression', '#D4E6F1', ec=c3)
draw_box(ax, 9.0, y3c, '$V$ ↓↓\nVolume loss', '#FADBD8', ec=c3)
draw_arr(ax, 1.5, y3c, 4.0, y3c, None, c3)
draw_arr(ax, 4.0, y3c, 6.5, y3c, beta('wsda2', 'w'), c3)
draw_arr(ax, 6.5, y3c, 9.0, y3c, beta('w', 'V'), c3)

ax.set_title('SEM-Validated Mechanism Chain Synthesis', fontsize=9.5, fontweight='bold', pad=8)
sv("Fig_SEM5_Chains.png", fig)

# ── Save remaining tables ──
paths_df.to_csv(OUT / "Table_SEM_paths.csv", index=False, encoding='utf-8-sig')
r2_tab = pd.DataFrame([
    {'variable': lab(k), 'R2': v} for k, v in sorted(R2.items(), key=lambda x: x[1], reverse=True)
])
r2_tab.to_csv(OUT / "Table_SEM_R2.csv", index=False, encoding='utf-8-sig')

# ══════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════
print("\n" + "═" * 60)
print("  ALL DONE — Output files")
print("═" * 60)
for f in sorted(OUT.iterdir()):
    print(f"  {f.name:50s} {f.stat().st_size / 1024:.0f} KB")

print(f"\n  KEY SEM RESULTS:")
print(f"    β(Δσh→dz)    = {beta('dsh', 'dz'):.4f}    ← height containment")
print(f"    β(dz→w)      = {beta('dz', 'w'):.4f}    ← width compensation")
print(f"    β(wsda→dx)   = {beta('wsda', 'dx'):.4f}    ← lateral deflection")
print(f"    β(wsda→dy)   = {beta('wsda', 'dy'):.4f}    ← longitudinal retraction")
print(f"    β(wsda²→w)   = {beta('wsda2', 'w'):.4f}    ← 45° anomaly")
print(f"    β(Aproj→D)   = {beta('Aproj', 'D'):.4f}    ← planarity (+)")
print(f"    β(Asurf→D)   = {beta('Asurf', 'D'):.4f}    ← planarity (−)")
print(f"    β(w→V)       = {beta('w', 'V'):.4f}    ← volume driver")
print(f"    Mediation: Δσh→dz→w = {med1:.1f}% of total Δσh→w effect")
