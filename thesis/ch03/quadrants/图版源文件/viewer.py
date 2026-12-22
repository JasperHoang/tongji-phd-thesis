"""从导出的图版和已核对的逐位置表组装离线讲解页，不访问网络。"""
import csv, base64, json, html
from pathlib import Path
import xml.etree.ElementTree as et
src=Path(__file__).resolve().parent
out=src.parent
def img(file):
    name=out/(file+'.svg')
    data='data:image/svg+xml;base64,'+base64.b64encode(name.read_bytes()).decode('ascii')
    root=et.parse(name).getroot()
    _,_,w,h=map(float,root.attrib['viewBox'].split())
    pos={}
    for el in root.findall('.//{*}g'):
        ident=el.get('id','')
        if not ident.startswith('pos-'):continue
        tag=el.find('.//{*}use')
        pos[ident[4:]]=[round(100*float(tag.get('x'))/w,6),round(100*float(tag.get('y'))/h,6)]
    return data,pos
pages,points=zip(*(img(name) for name in ['双甜点四象限评价图版','106个注入位置分区','阈值附近放大图']))
assert list(map(len,points))==[0,106,5]
show={'双非':'两项均未达标','双甜点':'双甜点','工程甜点':'仅工程甜点','接触地质甜点':'仅接触地质甜点'}
with (src/'positions_106.csv').open(encoding='utf-8-sig') as f:
    vals={r['case_id']:dict(q=show[r['dss_class']],layer='K'+r['inj_K']+'  '+r['inj_class']+('类' if r['inj_class']!='长6' else ''),a=float(r['A_p_m2']),g=float(r['g_c']))for r in csv.DictReader(f)}
assert set(vals)==set(points[1])
for i,(x1,x2,y1,y2) in enumerate([(270,411,0,.218),(334,355,.132,.152)],1):
    for k,(x,y) in points[i].items():
        xp=(176+1068*(vals[k]['a']-x1)/(x2-x1))/19.2
        yp=(866-655*(vals[k]['g']-y1)/(y2-y1))/10.8
        assert abs(x-xp)<.00001 and abs(y-yp)<.00001,(i,k,x,y,xp,yp)
prose=[]
for line in (out/'双甜点四象限讲解稿.md').read_text('utf-8-sig').splitlines()[1:]:
    if not line:continue
    tag='h4' if line.startswith('### ') else 'h3' if line.startswith('## ') else 'p'
    prose.append('<'+tag+'>'+html.escape(line.lstrip('# '))+'</'+tag+'>')
txt=(src/'viewer.template.html').read_text(encoding='utf-8-sig')
for k,v in [('PAGES',pages),('POS',points),('ROWS',vals)]:
    txt=txt.replace('@@'+k+'@@',json.dumps(v,ensure_ascii=False,separators=(',',':')))
txt=txt.replace('@@PROSE@@','\n'.join(prose))
assert '@@' not in txt
(out/'双甜点四象限_离线讲解.html').write_text(txt,encoding='utf-8')
print('106 overview + 5 zoom positions verified on SVG, local viewer bytes:',len(txt.encode()))
