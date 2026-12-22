"""长7段，双甜点四象限图版。三个本地 CSV 即可重建全部图。
Python 3.11, matplotlib 3.10, numpy, pubfig 0.3.0。默认使用微软雅黑，可设 DSS_FONT。
"""
import os, math, json, csv, sys, re, html, base64
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import pubfig

SRC=Path(__file__).resolve().parent
OUT=SRC.parent
TEST='--preview' in sys.argv
WORK=Path(os.environ.get('FIG_PROOF',OUT/'校样'))
if TEST: WORK.mkdir(parents=True, exist_ok=True)
def read(fn):
    with (SRC/fn).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
L=read('layers_95.csv')
M=read('positions_106.csv')
P=read('supported_by_layer.csv')
lk={int(r['K']):r for r in L}
curves=defaultdict(list)
for r in P:
    curves[r['case_id']].append(r)
assert len(L)==95 and len(lk)==95 and len(M)==106 and len(P)==1631
assert set(lk)==set(range(41,136))
assert [r['case_id'] for r in M]==[f'u{k:03d}' for k in range(106)]
def wquant(rows):
    ordered=sorted(rows,key=lambda r:float(r['g_K_m3_m2']))
    w=np.cumsum([float(r['h_MD_m']) for r in ordered])
    k=int(np.searchsorted(w/w[-1],2/3,side='left'))
    return float(ordered[k]['g_K_m3_m2'])
A=float(np.quantile([float(r['A_p_m2']) for r in M],2/3,method='linear'))
G=wquant(L)
assert A==340.5 and abs(G-.1400734005360448)<1e-14
codes={(1,1):'双甜点',(0,1):'接触地质甜点',(0,0):'双非',(1,0):'工程甜点'}
rev={v:k for k,v in codes.items()}
data={}
maxerr=0
for r in M:
    label=r['case_id']
    layers=curves[label]
    a=math.fsum(float(t['A_p_m2']) for t in layers)
    pp=math.fsum(float(t['A_p_m2'])*float(t['g_K']) for t in layers)
    gc=pp/a
    x,y=float(r['A_p_m2']),float(r['g_c'])
    maxerr=max(maxerr,abs(y-gc))
    assert abs(x-a)<1e-7 and abs(gc-y)<1e-11 and abs(pp-float(r['P_A_p']))<1e-9
    assert abs(gc/float(r['g_inj'])-float(r['M']))<1e-6
    # 工程轴取原表整格计数面积，规避分层拆分的浮点尾差。
    q=codes[(x>=A,y>=G)]
    assert q==r['dss_class']
    fav=[t for t in layers if lk.get(int(t['K']),{}).get('static_class') in ['I','II']]
    farea=sum(float(t['A_p_m2']) for t in fav)
    fpot=sum(float(t['A_p_m2'])*float(t['g_K']) for t in fav)
    data[label]=dict(x=x,y=y,cls=r['inj_class'],isfav=r['inj_class'] in ['Ⅰ','Ⅱ'],q=q,pp=pp,af=farea,pf=fpot)
n=Counter(d['q'] for d in data.values())
assert n=={'双甜点':3,'接触地质甜点':7,'双非':63,'工程甜点':33}
assert [k for k,d in data.items() if d['q']=='双甜点']==['u071','u072','u073']
assert all(d['cls']=='Ⅳ' for d in data.values() if d['q']=='双甜点')
assert sum(d['isfav'] for d in data.values())==53
assert all(d['y']<wquant(L[:-3]) for d in data.values())
print('106 samples, %s, max |gc error| = %.3g'%(n,maxerr))
F=os.environ.get('DSS_FONT','Microsoft YaHei')
fm.findfont(fm.FontProperties(family=F),fallback_to_default=False)
mpl.rcParams.update({'font.family':F,'mathtext.fontset':'stixsans','axes.unicode_minus':False,'svg.fonttype':'path',
 'svg.hashsalt':'dss-quad','pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':1.2,'text.usetex':False,
 'savefig.facecolor':'white','figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
spec=pubfig.FigureSpec(name='talk',font_family=F,design_dpi=150)
W=1920; H=1080; S=72/150
ink='#122F45'; textc='#203C50'; muted='#495F70'; thin='#CAD6DD'
geo='#125995'; eng='#9E4C12'; dual='#006D58'; bothlow='#43566A'
fc={'双甜点':dual,'接触地质甜点':geo,'工程甜点':eng,'双非':bothlow}
bg={'双甜点':'#D6F1E8','接触地质甜点':'#E3EFFB','工程甜点':'#FFF0DA','双非':'#EDF1F5'}
sh={'双甜点':'双甜点','接触地质甜点':'仅接触地质甜点','工程甜点':'仅工程甜点','双非':'两项均未达标'}
def setup():
    global fig,ax
    fig=plt.figure(figsize=(12.8,7.2),dpi=150)
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,W),ylim=(H,0))
    ax.set_axis_off()
def tx(x,y,label,size=30,color=ink,b=False,ha='left',rot=0,z=6,**kw):
    return ax.text(x,y,label,fontsize=size*S,fontweight='bold' if b else 'normal',color=color,
                   va='center',ha=ha,rotation=rot,clip_on=False,zorder=z,**kw)
def line(x,y,X,Y,color=thin,w=1.5,ds=None,z=3):
    ln=Line2D([x,X],[y,Y],color=color,lw=w*S,solid_capstyle='butt',zorder=z)
    if ds:ln.set_dashes([r*S for r in ds])
    ax.add_line(ln);return ln
def rect(x,y,w,h,fill,z=1):
    ax.add_patch(Rectangle((x,y),w,h,color=fill,ec='none',zorder=z))
def dot(x,y,col,good,size=17,z=5):
    mk='o' if good else '^'
    ss=size*(1 if good else 1.17)
    return ax.plot([x],[y],ls='',marker=mk,ms=ss*S,markeredgewidth=1.4*S,
                 markerfacecolor=col,markeredgecolor='white',zorder=z,clip_on=False)[0]
def start(title,sub):
    setup()
    tx(68,69,title,53,ink,True)
    tx(1848,73,'长7段单井模拟     90 s 零滤失     106 个注入位置',27,muted,False,'right')
    tx(70,142,sub,30,textc)
def foot(caption='两个阈值只适用于本组模拟，尚需现场资料标定。'):
    line(70,997,1850,997,thin,1.8)
    tx(70,1035,'依据第三章式（3.15）、式（3.25）至（3.26）及表 3.14。',22,muted)
    tx(1850,1035,caption,22,muted,False,'right')
def section(y,label):
    tx(1312,y,label,33,ink,True)
    line(1312,y+35,1850,y+35,thin,1.8)
def compare(y):
    section(y,'相邻注入位置的对比')
    for x,t in [(1312,'位置'),(1490,'注入层'),(1654,r'$A_p$ (m²)'),(1850,r'$g_c$ (m³/m²)')]:
        tx(x,y+70,t,24,muted,False,'left' if x==1312 else 'right')
    line(1312,y+98,1850,y+98,thin,1.4)
    for i,name in enumerate(['u071','u074']):
        v=data[name];c=fc[v['q']];yy=y+130+i*51
        tx(1312,yy,name,29,c,True)
        for xx,t in [(1490,v['cls']+'类'),(1654,f"{v['x']:.1f}"),(1850,f"{v['y']:.4f}")]:
            tx(xx,yy,t,28,c,True,'right')
    line(1312,y+211,1850,y+211,thin,1.4)
    tx(1312,y+252,'u074 的支撑面积多 5.0 m²，',27,textc)
    tx(1312,y+295,'但支撑区平均供液能力低于阈值。',27,textc)
def sidebar_rules():
    section(229,'工程判据')
    tx(1312,319,r'$A_p\ \geq\ 340.5\ \mathrm{m^2}$',44,eng,True)
    tx(1312,384,'将等效支撑宽度不小于 0.15 mm 的',27,textc)
    tx(1312,426,'单元面积相加，按裂缝单面计。',27,textc)
    tx(1312,479,r'阈值取 106 个 $A_p$ 值的 2/3 分位数。',26,muted)
    section(555,'地质判据')
    tx(1312,638,r'$g_c\ \geq\ g_{*},\quad g_{*}\approx 0.1401\ \mathrm{m^3/m^2}$',38,geo,True)
    tx(1312,742,r'$g_c=\dfrac{\sum_K A_{p,K}\,g_K}{A_p}$',37,ink)
    tx(1312,830,r'用各层有效支撑面积 $A_{p,K}$ 对该层的',27,textc)
    tx(1312,872,r'标准缝 30 d 供液能力 $g_K$ 加权平均。',27,textc)
    tx(1312,926,r'取长7段 95 层 $g_K$ 的层厚加权 2/3 分位数',25,muted)
    tx(1312,965,r'作为阈值 $g_{*}$，判定采用未舍入值。',25,muted)
def sidebar_data():
    section(229,'双甜点位置')
    tx(1312,311,'u071、u072、u073',38,dual,True)
    tx(1312,373,'这 3 个位置均在Ⅳ类层注入。',27,textc)
    tx(1312,442,'u071 支撑区中Ⅰ、Ⅱ类层的贡献',27,textc,True)
    v=data['u071']
    for yy,desc,frac in [(505,r'有效支撑面积 $A_p$',v['af']/v['x']),(591,r'支撑接触产能势 $P_p = A_p\,g_c$',v['pf']/v['pp'])]:
        tx(1312,yy,desc,26,textc)
        tx(1850,yy,f'{100*frac:.1f}%',30,dual,True,'right')
        rect(1312,yy+25,538,14,'#E3EBEE')
        rect(1312,yy+25,538*frac,14,dual,2)
    compare(670)
XL,XR,YT,YB=176,1244,211,866
XM=(XL+XR)/2; YM=(YT+YB)/2
def tableau(xm,ym,case=False):
    rect(XL,YT,xm-XL,ym-YT,bg['接触地质甜点'])
    rect(xm,YT,XR-xm,ym-YT,bg['双甜点'])
    rect(XL,ym,xm-XL,YB-ym,bg['双非'])
    rect(xm,ym,XR-xm,YB-ym,bg['工程甜点'])
    line(XL,YB,XR,YB,ink,2.6);line(XL,YT,XL,YB,ink,2.6)
    line(xm,YT,xm,YB,eng,2.8,[11,6]);line(XL,ym,XR,ym,geo,2.8,[11,6])
    tx(46,(YB+YT)/2,r'支撑区平均供液能力  $g_c$  (m³/m²)',30,ink,True,'center',90)
    tx((XL+XR)/2,956,r'有效支撑面积  $A_p$  (m²)',31,ink,True,'center')
def tickx(x,t,em=False):
    line(x,YB,x,YB+9,eng if em else ink,2)
    tx(x,903,t,28 if em else 25,eng if em else textc,em,'center')
def ticky(y,t,em=False):
    line(XL-9,y,XL,y,geo if em else ink,2)
    tx(XL-17,y,t,25 if em else 24,geo if em else textc,em,'right')
def rules():
    start('双甜点四象限评价图版','以注入位置为评价对象。裂缝有效支撑面积和支撑区平均供液能力均达到阈值时，判为双甜点。')
    tableau(XM,YM)
    tickx(XM,'340.5',True);ticky(YM,'0.1401',True)
    for x,s in [(XL+24,'小'),(XR-24,'大')]: tx(x,903,s,25,muted,False,'center')
    for y,s in [(YT+23,'高'),(YB-23,'低')]: tx(XL-27,y,s,25,muted,False,'center')
    for i,j,idx,msg in [(0,0,'u020','供液能力高，支撑面积偏小'),(1,0,'u071','支撑面积大，供液能力高'),(0,1,'u042','支撑面积和供液能力均偏低'),(1,1,'u074','支撑面积大，供液能力偏低')]:
        v=data[idx];q=v['q'];color=fc[q]
        assert rev[q]==(i,1-j)
        xc=(XL+XM)/2+i*(XM-XL);yc=(YM+YT)/2+j*(YM-YT)
        tx(xc,yc-95,sh[q]+'   '+str(n[q])+' 处',38,color,True,'center')
        tx(xc,yc-31,msg,29,textc,False,'center')
        tx(xc,yc+46,f"{idx}    {v['cls']}类层注入",28,color,True,'center')
        tx(xc,yc+100,r"$A_p="+f"{v['x']:.1f}"+r"$ m²       $g_c="+f"{v['y']:.4f}"+r"$ m³/m²",27,ink,False,'center')
    sidebar_rules()
    foot('象限示意图。等于阈值时归入高值侧，分界值尚需现场资料标定。')
    return fig
def posfig(zoom=False):
    if not zoom:
        start('注入位置的双甜点分区','每个点代表一个模拟注入位置。点形区分注入层的静态类别，颜色表示两项指标的判定结果。')
        x1,x2,y1,y2=270,411,0,.218
        xts=[280,300,320,A,360,380,400];yts=[0,.04,.08,.12,G,.16,.20]
    else:
        start('支撑面积更大，为什么只达到工程判据？','放大两条分界线附近的 5 个位置。u071 的面积恰好达到工程阈值，u074 的供液能力略低于地质阈值。')
        x1,x2,y1,y2=334,355,.132,.152
        xts=[335,A,345,350,355];yts=[.132,.136,G,.144,.148,.152]
    X=lambda x:XL+(x-x1)*(XR-XL)/(x2-x1)
    Y=lambda y:YB-(y-y1)*(YB-YT)/(y2-y1)
    tableau(X(A),Y(G))
    for x in xts:tickx(X(x),str(x),x==A)
    for y in yts:ticky(Y(y),f'{G:.4f}' if y==G else (f'{y:.3f}' if zoom else (f'{y:.2f}' if y>0 else '0')),y==G)
    for x0,t,good in [(XL+120,'Ⅰ、Ⅱ类层注入',True),(XL+412,'其他层位注入',False)]:
        dot(x0,184,ink,good,17);tx(x0+20,184,t,22,textc)
    tx(XR,184,'虚线为两项判据的分界线',22,muted,False,'right')
    visible=[]
    for name,v in data.items():
        if x1<=v['x']<=x2 and y1<=v['y']<=y2:
            visible.append(name)
            x,y=X(v['x']),Y(v['y']);c=fc[v['q']]
            big=v['q']=='双甜点'
            mk=dot(x,y,c,v['isfav'],(26 if zoom else (16 if big else (11.7 if v['y']<.003 else 14.5))),6 if big else 5)
            mk.set_gid('pos-'+name)
    if zoom:
        assert visible==['u071','u072','u073','u074','u075'],visible
        for name in visible:
            v=data[name];x,y=X(v['x']),Y(v['y']);color=fc[v['q']]
            offs={'u071':(-30,-18),'u072':(23,-14),'u073':(0,45),'u074':(26,23),'u075':(-24,16)}
            dx,dy=offs[name]
            tx(x+dx,y+dy,name,31,color,True,'left' if dx>0 else ('center' if not dx else 'right'))
        for x0,y0,label,al in [(XL+22,YT+39,'接触地质甜点','left'),(XR-26,YT+39,'双甜点','right'),(XL+22,YB-37,'双非','left'),(XR-26,YB-37,'工程甜点','right')]:
            tx(x0,y0,sh[label],27,fc[label],True,al)
        section(229,'供液能力怎样加权？')
        tx(1312,307,'u071 在Ⅳ类层注入。有效支撑区',27,textc)
        tx(1312,348,'分布在 14 层，按各层支撑面积加权。',27,textc)
        for x,t in [(1312,'层组'),(1610,r'$A_p$ (m²)'),(1849,r'$\sum A_{p,K}\,g_K$ (m³)')]:
            tx(x,417,t,24,muted,False,'left' if x==1312 else 'right')
        line(1312,444,1850,444,thin,1.6)
        v=data['u071']
        for j,(title,a,p) in enumerate([('Ⅰ、Ⅱ类',v['af'],v['pf']),('其余层',v['x']-v['af'],v['pp']-v['pf']),('合计',v['x'],v['pp'])]):
            c=ink if j==2 else textc
            for x,t in [(1312,title),(1610,f'{a:.2f}'),(1849,f'{p:.3f}')]:
                tx(x,478+j*53,t,28,c,j==2,'left' if x==1312 else 'right')
        line(1312,555,1850,555,thin,1.6)
        line(1312,616,1850,616,thin,1.6)
        tx(1312,678,r'$g_c=\dfrac{49.105}{340.50}\approx 0.1442\ \mathrm{m^3/m^2}$',39,dual)
        section(797,'边界判定')
        tx(1312,875,'u074 的支撑面积为 345.5 m²，',27,textc)
        tx(1312,918,'支撑区平均供液能力为 0.1392 m³/m²，',26,textc)
        tx(1312,961,'略低于阈值，仅工程项达标。',27,textc)
        foot('局部放大图。表内按显示精度取舍，判定采用未舍入值。')
    else:
        assert len(visible)==106
        for x0,y0,label,al in [(XL+24,YT+42,'接触地质甜点','left'),(XR-26,YT+42,'双甜点','right')]:
            tx(x0,y0,sh[label]+'   '+str(n[label])+' 处',31,fc[label],True,al)
        for x0,y0,label,al in [(XL+20,YB-117,'双非','left'),(XR-18,YB-117,'工程甜点','right')]:
            tx(x0,y0,'均未达标' if label=='双非' else sh[label],26,fc[label],True,al)
            tx(x0,y0+42,str(n[label])+' 处',28,fc[label],True,al)
        # 在实际坐标外侧标注近邻三点，保留原始横纵坐标。
        for name,x0,y0,al,dx,dy in [('u020',X(286),Y(.177),'left',0,-7),('u042',X(277),Y(.103),'left',-11,0),('u074',X(377),Y(.131),'left',11,0)]:
            v=data[name];col=fc[v['q']];x,y=X(v['x']),Y(v['y'])
            tx(x0,y0,name,25,col,True,al)
            if name=='u020':line(x0+40,y0+17,x-5,y+dy,col,1.6)
            elif name=='u074':
                line(x+dx,y,X(359),y,col,1.8)
                line(X(359),y,x0-10,y0,col,1.8)
            else:line(x0+69,y0,x+dx,y+dy,col,1.6)
        tx(X(356),Y(.167),'u071–u073',27,dual,True)
        line(X(355),Y(.166),X(342.5),Y(.149),dual,1.8)
        sidebar_data()
        foot('按未舍入值判定，等于阈值时归入高值侧。界限尚需现场资料标定。')
    return fig
def export(f,name):
    if TEST:
        f.savefig(WORK/(name+'.png'),dpi=115)
        return
    for ext in ('.png','.svg'):
        pubfig.save_figure(f,OUT/(name+ext),spec=spec,width=325.12,height_mm=182.88,
             trim=False,raster_dpi=300,svg_fonttype='path')
def main():
    pages=[(rules,'双甜点四象限评价图版'),(lambda:posfig(False),'106个注入位置分区'),(lambda:posfig(True),'阈值附近放大图')]
    if TEST:
        for f,nm in pages:
            page=f();export(page,nm);plt.close(page)
    else:
        with PdfPages(OUT/'四象限图版与算例.pdf',metadata={'Title':'双甜点四象限评价图版与注入位置算例','Author':'','Subject':'长7段单井，90 s 零滤失基准组'}) as pdf:
            for f,nm in pages:
                page=f();export(page,nm);pdf.savefig(page);plt.close(page)
if __name__=='__main__':main()
