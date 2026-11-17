"""Unfitted engineering-geology overlap; a standalone supporting figure."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import task_env
task_env.setup()
import dss_common as c
c.setup_style(9)
d=pd.read_csv(c.TAB/'independent_matching_134.csv')
s=json.loads((task_env.ROOT/'evidence/independent_matching.json').read_text('utf-8'))
et,gt=s['E_threshold'],s['G_threshold']
fig,ax=plt.subplots(figsize=(6.3,4.0),layout='constrained')
palette={'双非':'#8a939c','工程甜点':'#d99521','接触地质甜点':'#287a4b','双甜点':'#bd2537'}
for key in palette:
    v=d[d.dss_class==key]
    if len(v):ax.scatter(v.A_p_m2,v.g_c,s=24,c=palette[key],ec='white',lw=.45,label=f'{key}（{len(v)}）',zorder=3)
ax.axvline(et,color='#d99521',ls='--',lw=.9);ax.axhline(gt,color='#287a4b',ls='--',lw=.9)
ax.set(xlim=(285,400),ylim=(.0002,.4),yscale='log',xlabel='有效支撑面积 $A_p$ / m²',ylabel='接触地质供液能力 $\\bar g_c$ / (m³·m$^{-2}$)')
ax.text((285+et)/2,.29,'接触地质甜点',ha='center',color=palette['接触地质甜点'],fontsize=8)
ax.text((400+et)/2,.29,'双甜点（0）',ha='center',color=palette['双甜点'],fontsize=8)
ax.text((285+et)/2,.00027,'双非',ha='center',color=palette['双非'],fontsize=8)
ax.text((400+et)/2,.00027,'工程甜点',ha='center',color=palette['工程甜点'],fontsize=8)
ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1),fontsize=8,frameon=False)
c.savefig(fig,'supplement_independent_matching')
