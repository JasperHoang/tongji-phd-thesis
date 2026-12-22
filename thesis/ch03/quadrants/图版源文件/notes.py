"""Python 3.11，ReportLab。用同目录的讲解稿生成 A4 单页。"""
from pathlib import Path
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas
import re
D=Path(__file__).resolve().parent.parent
for ident,file in (('Y','msyh.ttc'),('B','msyhbd.ttc')):
    pdfmetrics.registerFont(TTFont(ident,'C:/Windows/Fonts/'+file,subfontIndex=0))
fn=D/'双甜点四象限讲解稿.pdf'
c=Canvas(str(fn),pagesize=A4)
c.setTitle('双甜点四象限评价讲解稿');c.setAuthor('')
ww,hh=A4;xl=43;xr=ww-xl
navy='#112F43';ink='#1F394B';muted='#4A6070';teal='#006C58'
def t(x,y,s,size,face='Y',co=ink):
    c.setFillColor(HexColor(co));c.setFont(face,size);c.drawString(x,hh-y,s)
def h(y):
    c.setStrokeColor(HexColor('#BCCFD6'));c.setLineWidth(.75);c.line(xl,hh-y,xr,hh-y)
def wrap(s,size):
    toks=re.findall(r'(?:u\d+|[\d.<>≥%]+(?: (?:m³/m²|mm|m²|m³|mD|d|s))?|2/3|[ⅠⅡⅢⅣ]类|[A-Za-z]+|.)',s)
    ls=[];cur=''
    for a in toks:
        if cur and pdfmetrics.stringWidth(cur+a,'Y',size)>xr-xl-7 and a not in '，。！？“”、）':
            ls.append(cur.rstrip());cur=''
        if not cur and a==' ':continue
        cur+=a
    if cur.strip():ls.append(cur.rstrip())
    return ls
def render(dry,size,lead,gap):
    y=47;count=0
    for line in (D/'双甜点四象限讲解稿.md').read_text('utf-8-sig').splitlines():
        if not line:continue
        if line.startswith('# '):
            if not dry:t(xl,y,line[2:],22,'B',navy)
            y+=22
        elif '基准组' in line:
            if not dry:t(xl,y,line,10.2,'Y',muted);h(y+13)
            y+=20
        elif line.startswith('## '):
            y+=gap+6;count+=1
            if not dry:t(xl,y,line[3:],14.3,'B',teal if count!=4 else navy)
            y+=lead+5
        elif line.startswith('### '):
            if not dry:t(xl,y,line[4:],11.35,'B',navy)
            y+=lead+1
        else:
            for s in wrap(line,size):
                if not dry:t(xl,y,s,size)
                y+=lead
            y+=gap*.59
    return y-lead
for size in [11.2,11,10.8,10.6,10.5,10.3,10.1]:
    lead=size*1.52;gap=8
    if render(True,size,lead,gap)<774:break
while render(True,size,lead+.1,gap)<773:lead+=.1
bottom=render(False,size,lead,gap)
assert bottom<777
h(790);t(xl,809,'依据第三章表 3.1、表 3.14、式（3.15）和式（3.25）至（3.26）。u 编号代表注入位置。',9.2,'Y',muted)
c.showPage();c.save();print('note:',size,lead,bottom)
