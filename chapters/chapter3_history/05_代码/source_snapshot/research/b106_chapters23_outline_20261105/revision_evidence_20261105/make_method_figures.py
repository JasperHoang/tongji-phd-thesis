from pathlib import Path
import sys,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[2];BASE=PROJECT/'research/b106_dual_sweetspot_20261104'
sys.path.insert(0,str(BASE));import task_env;task_env.setup()
import dss_common as c
c.setup_style(8);c.FIG=HERE/'figures'
from analyze_radial import analytic

def flow():
 fig,ax=plt.subplots(figsize=(6.3,4.25));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
 def box(x,y,w,h,text,col):
  ax.add_patch(Rectangle((x,y),w,h,fc=col,ec='#536271',lw=.8));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=8,linespacing=1.5)
 def arr(a,b,dashed=False):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=.8,color='#536271',linestyle='--' if dashed else '-'))
 box(.02,.79,.45,.16,'煤系51个注入位置\n合成层状模型 · 分层Carter滤失','#f3eee6')
 box(.53,.79,.45,.16,'B106 134个注入位置\n井震约束剖面 · 零滤失','#eaf1f5')
 box(.16,.55,.68,.15,'固定平面PL3D：统一弹性核 + 冻结应力场\n前缘反演 → 弹性–流动耦合 → 时间步接受/拒绝','#f3f4f5')
 for x in [.25,.75]:arr((x,.79),(x,.70))
 box(.02,.30,.45,.16,'煤系事件与起始状态对应\nH1：层界邻近性；H2：跨层方向','#f3eee6')
 box(.53,.30,.45,.16,'径向M、近K基准\nB106层界采样、几何与压力诊断','#eaf1f5')
 arr((.25,.55),(.25,.46));arr((.75,.55),(.75,.46))
 box(.02,.055,.45,.16,'受控检验：应力差、网格相位与步长\n候选处理的精度、稳健性和开销','#fafafa')
 box(.53,.055,.45,.16,'域外检验与第3章数据传递\n前缘、开度、支撑落层及诊断标记','#fafafa')
 arr((.25,.30),(.25,.215),True);arr((.75,.30),(.75,.215));arr((.47,.135),(.53,.135),True)
 c.savefig(fig,'ch2_route')

def coal():
 root=Path('G:/thesis_code/可压性指数/deliverables/薄煤层工程响应型可压裂性综合交付包_2026-08-14/16_煤层PL3D_150m_3m_180s_20261027')
 d=pd.read_csv(root/'inputs/regional_context_layers_150m.csv')
 fig,axs=plt.subplots(1,4,figsize=(6.3,4.8),sharey=True,layout='constrained',gridspec_kw={'width_ratios':[.6,1.5,1.5,1.5]})
 for r in d.itertuples():
  coal=bool(r.is_target_coal);col='#6c6d70' if coal else '#d6c6aa' if 'sandstone' in r.lithology.lower() else '#e5e2db'
  axs[0].axhspan(r.z_top_m,r.z_bottom_m,color=col,lw=.2,ec='white')
 for ax,key,title,col in zip(axs[1:],['shmin_MPa','E_static_GPa','C_L_m_sqrts'],['(b) 基础闭合应力','(c) 层状弹性属性','(d) Carter系数'],['#3b718d','#2a806c','#b46438']):
  xx=np.repeat(d[key].values,2)*(1e6 if key=='C_L_m_sqrts' else 1);yy=d[['z_top_m','z_bottom_m']].values.ravel();ax.plot(xx,yy,color=col,lw=1);ax.set_title(title)
 axs[0].set(ylim=(2100,1950),xticks=[],ylabel='模型深度 / m',title='(a) 层序')
 axs[1].set_xlabel(r'$\sigma_{h,0}$ / MPa');axs[2].set_xlabel('E / GPa');axs[3].set_xlabel(r'$C_L$ / ($10^{-6}$ m·s$^{-1/2}$)')
 c.savefig(fig,'coal_model')

def sampling():
 fig,axs=plt.subplots(1,2,figsize=(6.3,3.25),layout='constrained')
 for ax in axs:ax.set(xlim=(-.2,4.2),ylim=(4.15,-.4),aspect='equal');ax.axis('off')
 for j,ax in enumerate(axs):
  boundary=1.5 if j==0 else 1.7
  ax.add_patch(Rectangle((0,0),4,boundary,fc='#dce9f0',ec='none'));ax.add_patch(Rectangle((0,boundary),4,4-boundary,fc='#efe2d5',ec='none'))
  for v in range(5):ax.plot([v,v],[0,4],color='#b2b7bc',lw=.6);ax.plot([0,4],[v,v],color='#b2b7bc',lw=.6)
  ax.plot([0,4],[boundary,boundary],color='#9b4b35',lw=1.5)
  yy,xx=np.mgrid[.5:4:1,.5:4:1];ax.scatter(xx,yy,c=np.where(yy>=boundary,'#ac603d','#376c89').ravel(),s=15,zorder=3)
  ax.text(.1,.18,'上层',fontsize=8);ax.text(.1,3.85,'下层',fontsize=8)
  ax.plot([2.1,2.8,3.2],[0,2,4],color='#163b67',lw=1.8)
  ax.add_patch(Polygon([[2,1],[2.45,1],[2.8,2],[2,2]],fc='#ebc28a',alpha=.7))
  ax.annotate('真实前缘',xy=(3.1,3.5),xytext=(.2,3.1),arrowprops={'arrowstyle':'->','lw':.7},fontsize=7)
 axs[0].set_title('(a) 层界通过单元中心');axs[0].annotate('界面中心行取下层',xy=(1.5,1.5),xytext=(.1,-.25),arrowprops={'arrowstyle':'->','lw':.7},fontsize=7)
 axs[1].set_title('(b) 层界与中心行错开');axs[1].annotate('材料按中心采样',xy=(1.5,1.5),xytext=(.1,-.25),arrowprops={'arrowstyle':'->','lw':.7},fontsize=7)
 c.savefig(fig,'layer_sampling')

def failures():
 fig,ax=plt.subplots(figsize=(6.3,4.8));ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
 def box(y,h,t,col='#eef2f6'):
  ax.add_patch(Rectangle((.08,y),.59,h,fc=col,ec='#51657b',lw=.7));ax.text(.375,y+h/2,t,ha='center',va='center',fontsize=8,linespacing=1.4)
 def ar(a,b,color='#51657b'):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','lw':.8,'color':color})
 box(.85,.11,'保存已接受起始状态 $S^n$\n提出试算步长 $\Delta t$')
 box(.66,.12,'带状单元：由开度反演前缘距离\n重构尖端单元及其部分充填体积')
 box(.45,.14,'弹性–流动非线性内迭代\n开度、压力与接触活动集更新')
 box(.25,.13,'更新前缘与速度，检查外迭代收敛\n检查几何一致性、有限值及体积守恒')
 box(.055,.12,'接受状态 $S^{n+1}$\n更新到达时间，进入下一步','#e8f1e9')
 for t,b in [(.85,.78),(.66,.59),(.45,.38),(.25,.175)]:ar((.375,t),(.375,b))
 ax.text(.71,.72,'距离反演或\n前缘重构失败',fontsize=7,va='center',color='#aa493c')
 ax.text(.71,.52,'内迭代不收敛\n或可行性不满足',fontsize=7,va='center',color='#aa493c')
 ax.text(.71,.315,'外迭代超限\n或几何检查失败',fontsize=7,va='center',color='#aa493c')
 for y in [.72,.52,.315]:ar((.67,y),(.7,y),'#aa493c')
 ax.plot([.95,.95],[.32,.9],color='#aa493c',lw=.8);ar((.95,.9),(.67,.9),'#aa493c');ax.text(.965,.59,'拒绝试步，恢复起始状态并缩步重试',rotation=270,ha='left',va='center',fontsize=7,color='#aa493c')
 c.savefig(fig,'ILSA_failures')

def H1():
 d=pd.read_csv(HERE/'data/H1_cases_recomputed.csv');j=json.loads((HERE/'data/coal_audit.json').read_text('utf-8'));r=j['selected_results']
 fig,axs=plt.subplots(1,2,figsize=(6.3,3.0),layout='constrained',gridspec_kw={'width_ratios':[1.7,1]})
 axs[0].axhline(.5,color='#777',ls='--',lw=.8);axs[0].plot(d.case_depth_m,d.mean_percentile,'o-',ms=3,lw=.7,color='#3a7894');axs[0].set(xlabel='注入模型深度 / m',ylabel='异常单元距离百分位均值',ylim=(0,1),title='(a) 36个位置的层界邻近性')
 axs[0].text(.04,.96,'33 / 36 小于0.5',transform=axs[0].transAxes,va='top',fontsize=7)
 labels=['全部状态','首次异常','方向×速度分层'];values=[r[k]['T_obs'] for k in ['dist|any|table|k1','dist|first_any|table|k1','strat|any|orient_vel|k1']]
 axs[1].barh(range(3),values,color=['#3a7894','#62978c','#b08054']);axs[1].axvline(.5,color='#777',ls='--',lw=.8)
 for i,v in enumerate(values):axs[1].text(v+.012,i,f'{v:.3f}',va='center',fontsize=7)
 axs[1].set(yticks=range(3),yticklabels=labels,xlim=(0,.62),xlabel='等权位置均值',title='(b) 统计口径对照');axs[1].invert_yaxis();c.savefig(fig,'H1_evidence')

def radial():
 d=pd.read_csv(HERE/'data/radial_validation.csv');fig,axs=plt.subplots(2,2,figsize=(6.3,4.4),layout='constrained')
 for col,reg in enumerate(['M','K']):
  for n,color in [(41,'#a86d38'),(61,'#2f7893')]:
   p=HERE/f'runs/radial_{reg}_{n}/result';cfg=json.loads((p/'config.json').read_text('utf-8'));z=np.load(p/'state_00030.000s.npz');cc=np.c_[z['x_m'],z['depth_m']-4000];mid=np.abs(cc[:,1])<1e-6;keep=mid&(cc[:,0]>=0)
   axs[0,col].plot(cc[keep,0],z['aperture_m'][keep]*1000,'o-',ms=2.7,lw=.7,color=color,label=f'Δ={float(z["hx_m"]):.1f} m')
  xx=np.linspace(0,9,400);ref=analytic(reg,np.c_[xx,np.zeros_like(xx)],cfg,30);axs[0,col].plot(xx,ref[3]*1000,'k--',lw=.8,label='顶点参考解')
  axs[0,col].set(xlim=(0,8.5 if reg=='M' else 6.2),ylim=(0,None),xlabel='半径 r / m',ylabel='开度 / mm',title=f'({chr(97+col)}) '+('M顶点' if reg=='M' else '近K顶点')+'，30 s');axs[0,col].legend(frameon=False,fontsize=6.5)
  sub=d[(d.regime==reg)&(d.t_s==30)].sort_values('h_m');axs[1,col].plot(sub.h_m,sub.radius_error_pct,'o-',label='等面积半径',color='#2f7893');axs[1,col].plot(sub.h_m,sub.width_L2_error_pct,'s-',label='开度 L₂',color='#a86d38');axs[1,col].set(xticks=[.4,.6],xlabel='网格步长 Δ / m',ylabel='相对误差 / %',title=f'({chr(99+col)}) 末态误差');axs[1,col].legend(frameon=False,fontsize=6.5)
 c.savefig(fig,'radial_validation')

if __name__=='__main__':
 flow();coal();sampling();failures();H1();radial()
