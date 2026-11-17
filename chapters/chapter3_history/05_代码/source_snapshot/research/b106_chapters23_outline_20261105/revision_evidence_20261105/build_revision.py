"""Build the combined revised thesis chapters from frozen source + audited evidence."""
from pathlib import Path
from copy import deepcopy
from collections import Counter
import ast, hashlib, json, re, sys
from lxml import etree
import pandas as pd
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from docx.table import Table
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_SECTION_START, WD_ORIENT
import chapter2_content as ch2
import chapter3_content as ch3

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'第2章与第3章_现有修订内容拆分稿_20261105.docx'
OUT=HERE/'delivery/第2–3章_煤系证据与双甜点匹配修订稿_20261105.docx'
PREVIEW='--preview' in sys.argv
if PREVIEW:OUT=HERE/'qa/preview.docx'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ed4129fd698144760dbb5b1862e610824478504d85de1602a942bfdf77cefd66'
OUT.parent.mkdir(exist_ok=True)
MATHNS='http://www.w3.org/1998/Math/MathML'
TRANSFORM=etree.XSLT(etree.parse(r'C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL'))
parser_path=HERE.parents[1]/'b106_chapter2_production_figures_20261103/build_docx.py'
tree=ast.parse(parser_path.read_text('utf-8'))
defs=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in {'mm','MathParser','omml'}]
exec(compile(ast.Module(body=defs,type_ignores=[]),str(parser_path),'exec'))
MathParser.chars.update({'lambda':'λ','infty':'∞','epsilon':'ε','approx':'≈','delta':'δ','tau':'τ','prime':'′','varphi':'ϕ','pi':'π'})
MathParser.operators.update({'ln','log','lim'})
_atom=MathParser.atom
def atom(self):
 self.skip()
 if self.text.startswith('\\hat',self.i):
  self.i+=4
  return mm('mover',self.group(),mm('mo','^'),accent='true')
 return _atom(self)
MathParser.atom=atom

doc=Document(SOURCE)
source=[deepcopy(e) for e in doc._element.body]
source_meta=json.loads((HERE/'source_blocks.json').read_text('utf-8'))
oldtext={r['i']:r['text'] for r in source_meta}
body=doc._element.body
for e in list(body):
 if e.tag!=qn('w:sectPr'):body.remove(e)
provenance=[];chapter='2';chapter_title='';current='';section_wide=False
W=14.6606

def text(e):return ''.join(e.xpath('.//w:t/text()|.//m:t/text()'))
def plain(e):return ''.join(e.xpath('.//w:t/text()'))
def span_edits(e,pattern,fn):
 nodes=list(e.iter(qn('w:t')));s=''.join(n.text or '' for n in nodes)
 starts=[];pos=0
 for n in nodes:starts.append(pos);pos+=len(n.text or '')
 for m in reversed(list(re.finditer(pattern,s))):
  repl=fn(m)
  if repl==m.group():continue
  hit=[(k,n) for k,n in enumerate(nodes) if starts[k]<m.end() and starts[k]+len(n.text or '')>m.start()]
  if not hit:continue
  first=hit[0][0]
  for k,n in reversed(hit):
   a=max(0,m.start()-starts[k]);z=min(len(n.text or ''),m.end()-starts[k])
   n.text=(n.text or '')[:a]+(repl if k==first else '')+(n.text or '')[z:]
   n.set(qn('xml:space'),'preserve')

def configure(s,wide=False):
 s.orientation=WD_ORIENT.LANDSCAPE if wide else WD_ORIENT.PORTRAIT
 s.page_width=Cm(29.7 if wide else 21);s.page_height=Cm(21 if wide else 29.7)
 s.top_margin=s.bottom_margin=Cm(1.5 if wide else 2.54)
 s.left_margin=s.right_margin=Cm(1.7 if wide else 3.1697)
 s.header_distance=s.footer_distance=Cm(.8 if wide else 1.2)
 for n in list(s._sectPr.findall(qn('w:pgNumType'))):s._sectPr.remove(n)
 s.header.is_linked_to_previous=False
 z=s.header.paragraphs[0];z.clear();z.alignment=WD_ALIGN_PARAGRAPH.CENTER
 z.paragraph_format.first_line_indent=Pt(0);z.paragraph_format.line_spacing=Pt(12)
 rr=z.add_run(chapter_title);rr.font.name='Times New Roman';rr.font.size=Pt(9)
 rr._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'宋体')

def section(wide=False):
 global section_wide
 s=doc.add_section(WD_SECTION_START.NEW_PAGE);configure(s,wide);section_wide=wide
 return s

def clean_text(t):
 for a,b in [('部分支撑区','部分单层区'),('未充分支撑区','无支撑区'),('双高象限','双甜点象限'),('双高位置','双甜点位置'),('双高点','双甜点位置'),('双高区','双甜点区'),('双高例数','双甜点例数'),('零双高','无双甜点'),('双高数','双甜点数'),('法向应力','闭合应力'),('生产网格面积','生产控制体面积'),('产能网格面积','生产控制体面积'),('下T形','下T型'),('上T形','上T型'),('1855.5','1855.4'),('0.140073','0.1401')]:t=t.replace(a,b)
 return t

def p(t,style='正文1',heading=False):
 if heading:return h(t)
 t=clean_text(t)
 z=doc.add_paragraph(style=style)
 for part in re.split(r'(\$[^$]+\$)',t):
  if part.startswith('$') and part.endswith('$'):z._p.append(omml(part[1:-1]))
  else:z.add_run(part)
 if style=='正文1':
  z.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
  z.paragraph_format.space_before=Pt(0);z.paragraph_format.space_after=Pt(0)
 elif style in ('图例','表例'):z.paragraph_format.keep_with_next=True
 return z

def h(t):
 global chapter,chapter_title,current
 if t.startswith('第') or t.startswith('附录'):
  chapter='3' if t.startswith('第3') else ('A' if t.startswith('附录') else '2')
  chapter_title=t
  if len(body)>1:section()
  else:configure(doc.sections[0])
  if t.startswith('第2'):visible=t.replace('PL3D裂缝模拟与','PL3D裂缝模拟\n与')
  elif t.startswith('第3'):visible=t.replace('的空间匹配','的\n空间匹配')
  else:visible=t
  current=chapter;return p(visible,'标题0')
 current=t.split()[0]
 return p(t,'标题2' if re.match(r'[23A]\.\d+\.\d+',t) else '标题1')

def clone(i,figure=None):
 if i in (165,349):section(True)
 if i in (169,354):section(False)
 e=deepcopy(source[i])
 # Keep Ω for the fracture interior and Γ for its front in both chapters.
 if i in (153,182,191):
  for mt in e.iter(qn('m:t')):
   mt.text=(mt.text or '').replace('∂Γ','Γ') if i==153 else (mt.text or '').replace('Γ','Ω')
 if i in (212,216):
  for sub in list(e.iter(qn('m:sSub'))):
   if ''.join(n.text or '' for n in sub.find(qn('m:e')).iter(qn('m:t')))=='∇' and ''.join(n.text or '' for n in sub.find(qn('m:sub')).iter(qn('m:t')))=='Γ':
    parent=sub.getparent();position=parent.index(sub)
    for part in list(sub.find(qn('m:e'))):parent.insert(position,deepcopy(part));position+=1
    parent.remove(sub)
 for s in list(e.xpath('.//w:sectPr')):s.getparent().remove(s)
 if figure:
  path=HERE/'figures'/f'{figure}.png';assert path.is_file(),path
  # Add a fresh image relation rather than changing a shared source image part.
  rid,image_part=doc.part.get_or_add_image(str(path))
  for blip in e.xpath('.//a:blip'):blip.set(qn('r:embed'),rid)
  if i==171:
   from PIL import Image
   ww,hh=Image.open(path).size
   for ex in e.xpath('.//wp:extent|.//a:xfrm/a:ext'):
    ex.set('cy',str(round(int(ex.get('cx'))*hh/ww)))
 for a,b in [('式（2.6）','式（2.T）'),('3.8.3节','3.8.4节')]:
  span_edits(e,re.escape(a),lambda m,b=b:b)
 # Text substitutions preserve all OMML and run-level formatting.
 for para in ([e] if e.tag==qn('w:p') else list(e.iter(qn('w:p')))):
  s=plain(para)
  for a in ['部分支撑区','未充分支撑区','双高象限','双高位置','双高点','双高区','双高例数','零双高','双高数','法向应力','生产网格面积','产能网格面积','下T形','上T形','1855.5','0.140073']:
   if a in s:span_edits(para,re.escape(a),lambda m:clean_text(m.group()))
 # Figure-note paragraphs in the source already follow their caption.
 if e.tag==qn('w:p'):
  z=Paragraph(e,doc._body)
  if z.style.name=='图注':
   if not plain(e).startswith('注：'):
    r=OxmlElement('w:r');tt=OxmlElement('w:t');tt.text='注：';r.append(tt)
    e.insert(1 if e.find(qn('w:pPr')) is not None else 0,r)
 if i==345:
  span_edits(e,'接触g/',lambda m:'接触平均供液/');
 body.insert(len(body)-1,e);provenance.append({'source_node':i,'section':current,'figure_replaced':figure})
 return e

def fig(name,caption,note=None,width=None):
 path=HERE/'figures'/f'{name}.png';assert path.is_file(),path
 width=width or W
 z=p('','图0');z.paragraph_format.line_spacing_rule=WD_LINE_SPACING.SINGLE;z.paragraph_format.line_spacing=1
 z.paragraph_format.space_before=Pt(3);z.paragraph_format.space_after=Pt(0)
 z.paragraph_format.keep_with_next=True
 z.add_run().add_picture(str(path),width=Cm(width))
 cap=p(caption,'图例');cap.paragraph_format.keep_with_next=bool(note)
 if note:p('注：'+note.removeprefix('注：'),'图注')

def border(cell,edge,val='nil',size='12'):
 pr=cell._tc.get_or_add_tcPr();bs=pr.find(qn('w:tcBorders'))
 if bs is None:bs=OxmlElement('w:tcBorders');pr.append(bs)
 b=OxmlElement('w:'+edge);b.set(qn('w:val'),val);b.set(qn('w:sz'),size);bs.append(b)

def table(caption,headers,rows,widths=None):
 p(caption,'表例');widths=widths or [W/len(headers)]*len(headers)
 t=doc.add_table(rows=1,cols=len(headers));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
 for c,w in zip(t.columns,widths):c.width=Cm(w)
 for c,s in zip(t.rows[0].cells,headers):c.text=str(s)
 for row in rows:
  for c,s in zip(t.add_row().cells,row):c.text=str(s)
 for n,row in enumerate(t.rows):
  for c,w in zip(row.cells,widths):
   c.width=Cm(w);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   for z in c.paragraphs:
    z.style='表格字体';z.alignment=WD_ALIGN_PARAGRAPH.CENTER
    z.paragraph_format.first_line_indent=Pt(0);z.paragraph_format.space_before=Pt(2);z.paragraph_format.space_after=Pt(2)
    if len(t.rows)<=13:z.paragraph_format.keep_with_next=n<len(t.rows)-1
    for r in z.runs:r.bold=n==0
   for edge in ('top','bottom','left','right'):
    on=(n==0 and edge=='top') or (n in (0,len(t.rows)-1) and edge=='bottom')
    border(c,edge,'single' if on else 'nil')
  pr=row._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
  if n==0:pr.append(OxmlElement('w:tblHeader'))
 return t

def eq(tex,number):
 lines=[tex] if isinstance(tex,str) else tex
 t=doc.add_table(rows=1,cols=3);t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
 widths=[1.9,W-3.8,1.9]
 for c,w in zip(t.columns,widths):c.width=Cm(w)
 for c,w in zip(t.rows[0].cells,widths):
  c.width=Cm(w);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
  margins=OxmlElement('w:tcMar')
  for side in ('left','right','top','bottom'):
   edge=OxmlElement('w:'+side);edge.set(qn('w:w'),'0');edge.set(qn('w:type'),'dxa');margins.append(edge)
  c._tc.get_or_add_tcPr().append(margins)
  for edge in ('top','bottom','left','right'):border(c,edge)
  for z in c.paragraphs:z.style='公式'
 middle=t.cell(0,1)
 for j,line in enumerate(lines):
  z=middle.paragraphs[0] if j==0 else middle.add_paragraph(style='公式')
  z._p.append(omml(line))
 for c in t.rows[0].cells:
  for z in c.paragraphs:
   z.paragraph_format.first_line_indent=Pt(0);z.paragraph_format.space_before=Pt(3);z.paragraph_format.space_after=Pt(3)
   z.paragraph_format.left_indent=Pt(0);z.paragraph_format.right_indent=Pt(0)
   z.paragraph_format.line_spacing_rule=WD_LINE_SPACING.SINGLE;z.paragraph_format.line_spacing=1
   z.alignment=WD_ALIGN_PARAGRAPH.CENTER
 z=t.cell(0,2).paragraphs[0];z.alignment=WD_ALIGN_PARAGRAPH.RIGHT;z.add_run(f'（{number}）')
 t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
 return t

data={'radial':pd.read_csv(HERE/'data/radial_validation.csv'),'lambda1':pd.read_csv(HERE/'data/lambda1_baseline_comparison.csv'),'selection':pd.read_csv(HERE/'data/selection_extended.csv'),'preview':PREVIEW}
if (HERE/'data/fixed_closure_document.json').exists():data['fixed']=json.loads((HERE/'data/fixed_closure_document.json').read_text('utf-8'))
ch2.write(h,p,eq,fig,table,clone,oldtext,data)
ch3.write(h,p,eq,fig,table,clone,oldtext,data)

# Sequential numbering; token labels avoid collisions while preserving source cross-references.
maps={'图':{},'表':{},'式':{}};counts=Counter()
for e in body:
 t=text(e)
 for kind in ('图','表'):
  m=re.match(r'^'+kind+r'([23A]\.(?:\d+|[A-Z]+))\s',t)
  if m:
   key=m[1];ch=key.split('.')[0];counts[(kind,ch)]+=1
   assert key not in maps[kind],(kind,key)
   maps[kind][key]=f'{ch}.{counts[(kind,ch)]}'
 if e.tag==qn('w:tbl'):
  m=re.search(r'（([23]\.\w+)）$',t)
  if m and e.xpath('.//m:oMath'):
   key=m[1];ch=key.split('.')[0];counts[('式',ch)]+=1
   assert key not in maps['式'],key
   maps['式'][key]=f'{ch}.{counts[("式",ch)]}'
for e in body:
 for kind in ('图','表'):
  span_edits(e,kind+r'([23A]\.(?:\d+|[A-Z]+))',lambda m,k=kind:k+maps[k].get(m[1],m[1]))
 span_edits(e,r'（([23]\.\w+)）',lambda m:'（'+maps['式'].get(m[1],m[1])+'）')

# Normalize table headers, caption-note adjacency, heading styles and equation table layout.
for t in doc.tables:
 iseq=bool(t._tbl.xpath('.//m:oMath')) and bool(re.search(r'（[23]\.\d+）$',text(t._tbl)))
 following=t._tbl.getnext()
 if not iseq and following is not None and following.tag==qn('w:p') and plain(following).startswith('注：'):
  for cell in t.rows[-1].cells:
   for para in cell.paragraphs:para.paragraph_format.keep_with_next=True
 for n,row in enumerate(t.rows):
  pr=row._tr.get_or_add_trPr()
  if pr.find(qn('w:cantSplit')) is None:pr.append(OxmlElement('w:cantSplit'))
  for c in row.cells:
   for z in c.paragraphs:
    z.style='公式' if iseq else '表格字体'
    if not iseq and n==0:
     for r in z.runs:r.bold=True
  if n==0 and not iseq and pr.find(qn('w:tblHeader')) is None:pr.append(OxmlElement('w:tblHeader'))
for z in doc.paragraphs:
 t=plain(z._p)
 if re.match(r'^[23]\.\d+\.\d+\s',t):z.style='标题2'
 elif re.match(r'^[23A]\.\d+\s',t):z.style='标题1'
 if z._p.xpath('.//w:drawing'):
  z.style='图0';z.paragraph_format.keep_with_next=True;z.paragraph_format.keep_together=True
  z.paragraph_format.line_spacing_rule=WD_LINE_SPACING.SINGLE
 if re.match(r'^图[23A]\.\d+\s',t):
  z.style='图例'
  following=z._p.getnext()
  z.paragraph_format.keep_with_next=bool(following is not None and following.tag==qn('w:p') and plain(following).startswith('注：'))
 if re.match(r'^表[23A]\.\d+\s',t):
  z.style='表例';z.paragraph_format.keep_with_next=True
 if z._p.xpath('./w:pPr/w:sectPr') and not t:
  z.paragraph_format.space_before=Pt(0);z.paragraph_format.space_after=Pt(0);z.paragraph_format.line_spacing=Pt(1)
 if z.style.name in ('标题0','标题1','标题2'):
  for r in z.runs:r.font.color.rgb=RGBColor(0,0,0)

# Citation first-appearance order, including ordinary brackets and source hyperlinks.
refs={int(re.match(r'^\[(\d+)\]',oldtext[i])[1]):re.sub(r'^\[\d+\]\s*','',oldtext[i]) for i in range(470,494)}
refs.update(ch2.NEW_REFS)
order=[]
for e in body:
 for m in re.finditer(r'\[(\d+)\]',plain(e)):
  k=int(m[1]);assert k in refs,k
  if k not in order:order.append(k)
refmap={k:i+1 for i,k in enumerate(order)}
for e in body:
 for n in list(e.xpath('.//w:bookmarkStart|.//w:bookmarkEnd')):n.getparent().remove(n)
 # Rewrite existing citation hyperlinks in place and mark them to avoid double processing.
 for link in e.xpath('.//w:hyperlink'):
  m=re.fullmatch(r'\[(\d+)\]',plain(link))
  if m:
   new=refmap[int(m[1])];ns=list(link.iter(qn('w:t')));ns[0].text=f'[{new}]'
   for n in ns[1:]:n.text=''
   link.set(qn('w:anchor'),f'ThesisRef{new:03d}')
   for rr in link.iter(qn('w:r')):
    pr=rr.find(qn('w:rPr'))
    if pr is None:pr=OxmlElement('w:rPr');rr.insert(0,pr)
    va=OxmlElement('w:vertAlign');va.set(qn('w:val'),'superscript');pr.append(va)
 # All new prose citations lie within a text run (inline math splits only at $...$).
 for rr in list(e.iter(qn('w:r'))):
  if rr.getparent().tag==qn('w:hyperlink'):continue
  if not rr.xpath('./w:t'):continue
  s=''.join(rr.xpath('./w:t/text()'));matches=list(re.finditer(r'\[(\d+)\]',s))
  if not matches:continue
  par=rr.getparent();pos=par.index(rr);cursor=0
  for m in matches:
   if m.start()>cursor:
    r=deepcopy(rr)
    for n in list(r):
     if n.tag!=qn('w:rPr'):r.remove(n)
    tt=OxmlElement('w:t');tt.text=s[cursor:m.start()];tt.set(qn('xml:space'),'preserve');r.append(tt);par.insert(pos,r);pos+=1
   new=refmap[int(m[1])];link=OxmlElement('w:hyperlink');link.set(qn('w:anchor'),f'ThesisRef{new:03d}')
   r=OxmlElement('w:r');pr=OxmlElement('w:rPr');va=OxmlElement('w:vertAlign');va.set(qn('w:val'),'superscript');pr.append(va);r.append(pr)
   tt=OxmlElement('w:t');tt.text=f'[{new}]';r.append(tt);link.append(r);par.insert(pos,link);pos+=1;cursor=m.end()
  if cursor<len(s):
   r=deepcopy(rr)
   for n in list(r):
    if n.tag!=qn('w:rPr'):r.remove(n)
   tt=OxmlElement('w:t');tt.text=s[cursor:];tt.set(qn('xml:space'),'preserve');r.append(tt);par.insert(pos,r)
  par.remove(rr)
# Display adjacent citation links in numeric order; retain their bookmark targets.
for para in body.iter(qn('w:p')):
 cluster=[]
 for child in list(para)+[None]:
  if child is not None and child.tag==qn('w:hyperlink') and re.fullmatch(r'\[\d+\]',plain(child)):
   cluster.append(child);continue
  if len(cluster)>1:
   start=para.index(cluster[0])
   for link in cluster:para.remove(link)
   for offset,link in enumerate(sorted(cluster,key=lambda x:int(plain(x)[1:-1]))):para.insert(start+offset,link)
  cluster=[]
chapter_title='参考文献';section();p('参考文献','参考文献标题')
for old in order:
 n=refmap[old];z=p(f'[{n}] {refs[old]}','参考文献')
 a=OxmlElement('w:bookmarkStart');a.set(qn('w:id'),str(1000+n));a.set(qn('w:name'),f'ThesisRef{n:03d}')
 b=OxmlElement('w:bookmarkEnd');b.set(qn('w:id'),str(1000+n));z._p.insert(1,a);z._p.append(b)

for s in doc.sections:
 s.footer.is_linked_to_previous=False
 z=s.footer.paragraphs[0];z.clear();z.alignment=WD_ALIGN_PARAGRAPH.CENTER
 z.paragraph_format.first_line_indent=Pt(0);z.paragraph_format.line_spacing=Pt(12)
 z.paragraph_format.space_before=z.paragraph_format.space_after=Pt(0)
 f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');rr=OxmlElement('w:r');tt=OxmlElement('w:t');tt.text='1';rr.append(tt);f.append(rr);z._p.append(f)
doc.core_properties.title='第2章 PL3D求解稳健性研究；第3章 工程与地质甜点空间匹配评价'
doc.core_properties.subject='煤系事件证据、径向基准及B106支撑接触与生产对照'
doc.core_properties.comments=''
doc.save(OUT)
audit={'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'output':str(OUT),'output_sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),'number_maps':maps,'references':refmap,'reference_first_appearance':order,'source_nodes':provenance,'native_math_count':len(body.xpath('.//m:oMath')),'figures':len(body.xpath('.//w:drawing')),'sections':len(doc.sections)}
(HERE/'build_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:audit[k] for k in ('output','native_math_count','figures','sections')},ensure_ascii=False))
