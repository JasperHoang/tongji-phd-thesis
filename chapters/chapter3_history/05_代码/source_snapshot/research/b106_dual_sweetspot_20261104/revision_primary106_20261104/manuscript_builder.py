"""Reorganize the latest uploaded chapter, preserving original figures and OMML.

Final authoring is gated by an evidence report. No synthetic placeholder results.
Source body indices refer to evidence/latest_chapter.json (archived SHA verified).
"""
from pathlib import Path
from copy import deepcopy
from datetime import datetime, timezone
import ast,json,re,sys,hashlib
from lxml import etree
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import chapter_additions as prose
from editorial_content import SOURCE_REVISIONS,revise_prose
revise_prose(prose)

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SOURCE=ROOT/'archive/第2章_修改稿_20261103 (1).docx'
FIG=HERE/'figures'
OUT=HERE/'delivery';OUT.mkdir(exist_ok=True)
TRANSFORM=etree.XSLT(etree.parse(r'C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL'))
MATHNS='http://www.w3.org/1998/Math/MathML'
# Reuse only the audited parser definitions; do not execute the old document builder.
old=ROOT/'archive/reproducibility/source/research/b106_chapter2_production_figures_20261103/build_docx.py'
assert hashlib.sha256(old.read_bytes()).hexdigest()=='fd5d68636f997d64a1fb9ca0d0b7ff340babad472494a3887ecdadf94b8cf83f'
tree=ast.parse(old.read_text('utf-8'))
defs=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in {'mm','MathParser','omml'}]
exec(compile(ast.Module(body=defs,type_ignores=[]),str(old),'exec'))
MathParser.chars.update({'lambda':'λ','infty':'∞','epsilon':'ε','approx':'≈'})
MathParser.operators.update({'ln','log'})
_native_atom=MathParser.atom
def accented_atom(self):
    self.skip()
    if self.text.startswith('\\hat',self.i):
        self.i+=4
        return mm('mover',self.group(),mm('mo','^'),accent='true')
    return _native_atom(self)
MathParser.atom=accented_atom

doc=Document(SOURCE)
nodes=[deepcopy(e) for e in doc._element.body]
evidence=json.loads((ROOT/'evidence/latest_chapter.json').read_text('utf-8'))
source_text={e['index']:e['text'] for e in evidence}
source_text.update(SOURCE_REVISIONS)
for e in list(doc._element.body):
    if e.tag!=qn('w:sectPr'):doc._element.body.remove(e)
textwidth=14.66

def scientific_text(text):
    superscript=str.maketrans('-0123456789','⁻⁰¹²³⁴⁵⁶⁷⁸⁹')
    return re.sub(r'(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?)[eE]([+-]?\d+)',
                  lambda m:m[1]+'×10'+str(int(m[2])).translate(superscript),str(text))


def addtext(text,style='正文1'):
    text=scientific_text(text)
    p=doc.add_paragraph(style=style)
    parts=re.split(r'(\$[^$]+\$)',text)
    for part in parts:
        if part.startswith('$') and part.endswith('$'):p._p.append(omml(part[1:-1]))
        else:p.add_run(part)
    if style=='正文1':
        p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before=Pt(0);p.paragraph_format.space_after=Pt(0)
    return p

def paragraphs(texts):
    for t in texts:addtext(t)

def heading(t):return addtext(t,'标题2' if re.match(r'2\.\d+\.\d+',t) else '标题1')

def clone(index,replace=None):
    if replace is not None:return addtext(replace)
    if index in SOURCE_REVISIONS:return addtext(SOURCE_REVISIONS[index])
    e=deepcopy(nodes[index]);doc._element.body.insert(-1,e);return e

def sequence(lo,hi,skip=()):
    for i in range(lo,hi+1):
        if i not in skip:clone(i)

def fig(name,caption,width=textwidth):
    path=FIG/f'{name}.png'
    if not path.is_file():path=ROOT/'outputs/main/figs'/f'{name}.png'
    if not path.is_file():raise FileNotFoundError(path)
    p=doc.add_paragraph(style='图0');p.paragraph_format.keep_with_next=True
    p.paragraph_format.line_spacing_rule=WD_LINE_SPACING.SINGLE
    p.paragraph_format.line_spacing=1.0
    p.paragraph_format.space_before=Pt(3);p.paragraph_format.space_after=Pt(0)
    p.add_run().add_picture(str(path),width=Cm(width))
    addtext(caption,'图例')

def wide_fig(name,caption):
    clone(99)
    fig(name,caption,width=23.3)
    clone(102)

def eq(tex,number):
    p=doc.add_paragraph(style='公式')
    p.paragraph_format.first_line_indent=Pt(0)
    # Use a native equation with tab-aligned number in the source template style.
    p.add_run('\t');p._p.append(omml(tex));p.add_run(f'\t（2.{number}）')
    from docx.enum.text import WD_TAB_ALIGNMENT
    p.paragraph_format.tab_stops.clear_all()
    p.paragraph_format.tab_stops.add_tab_stop(Cm(textwidth/2),WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(textwidth),WD_TAB_ALIGNMENT.RIGHT)

def multiline_eq(lines,number):
    t=doc.add_table(rows=1,cols=2);t.style='论文公式表'
    t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
    widths=[textwidth-1.6,1.6]
    for col,w in zip(t.columns,widths):col.width=Cm(w)
    for cell,w in zip(t.rows[0].cells,widths):
        cell.width=Cm(w);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
        borders=OxmlElement('w:tcBorders')
        for edge in ['top','left','bottom','right']:
            e=OxmlElement('w:'+edge);e.set(qn('w:val'),'nil');borders.append(e)
        cell._tc.get_or_add_tcPr().append(borders)
    left,right=t.rows[0].cells
    for i,tex in enumerate(lines):
        p=left.paragraphs[0] if i==0 else left.add_paragraph()
        p.style='公式';p.paragraph_format.first_line_indent=Pt(0)
        p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next=i<len(lines)-1
        p.paragraph_format.line_spacing_rule=WD_LINE_SPACING.SINGLE
        p.paragraph_format.space_before=Pt(3);p.paragraph_format.space_after=Pt(3)
        p._p.append(omml(tex))
    p=right.paragraphs[0];p.style='公式';p.paragraph_format.first_line_indent=Pt(0)
    p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.RIGHT;p.add_run(f'（2.{number}）')
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))

def table(caption,headers,rows,widths=None,keep_together=False):
    p=addtext(caption,'表例');p.paragraph_format.keep_with_next=True
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER
    t.autofit=False
    if widths is None:widths=[textwidth/len(headers)]*len(headers)
    for c,w in zip(t.columns,widths):c.width=Cm(w)
    for c,s in zip(t.rows[0].cells,headers):c.text=scientific_text(s)
    for row in rows:
        for c,s in zip(t.add_row().cells,row):c.text=scientific_text(s)
    for i,row in enumerate(t.rows):
        for c,w in zip(row.cells,widths):
            c.width=Cm(w);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in c.paragraphs:
                p.style='表格字体';p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before=Pt(2);p.paragraph_format.space_after=Pt(2)
                if keep_together:p.paragraph_format.keep_with_next=i<len(t.rows)-1
            borders=OxmlElement('w:tcBorders')
            for edge in ['top','left','bottom','right']:
                b=OxmlElement('w:'+edge);b.set(qn('w:val'),'single' if (edge=='top' and i==0) or (edge=='bottom' and i in [0,len(t.rows)-1]) else 'nil');b.set(qn('w:sz'),'8');borders.append(b)
            c._tc.get_or_add_tcPr().append(borders)
        pr=row._tr.get_or_add_trPr()
        if i==0:pr.append(OxmlElement('w:tblHeader'))
        pr.append(OxmlElement('w:cantSplit'))
    return t

def change_text(e,old,new):
    for t in e.iter(qn('w:t')):
        if t.text and old in t.text:t.text=t.text.replace(old,new)

def build_common():
    addtext(prose.TITLE,'标题0');heading('2.1 引言');paragraphs(prose.INTRO)
    sequence(7,14)
    addtext(re.sub(r'【待补：.*?】','',source_text[15]).replace('正式稿宜用原始LAS解释曲线逐层核对。','其逐层精度仍需原始LAS解释曲线核对。'))
    sequence(16,27)
    heading('2.3 双甜点评价方法');paragraphs(prose.WORKFLOW)
    fig('F0_dual_workflow','图2.3 工程甜点与地质供液的分别刻画及匹配验证')
    sequence(33,40)
    addtext(re.sub(r'【待补：.*?】','研究区尚未提供可直接核对的地震或波阻抗剖面，本文不将合成扰动表述为地震条件反演结果。',source_text[41]))
    sequence(42,57)
    addtext('渗透率按层表的mD单位解释，C73底部零孔隙度按缺测处理并赋为2%。主方案G1采用各层测井含油饱和度修正油相有效渗透率，层间饱和度不同、生产期间保持各层取值不变；未作流度修正的参照记为G0，具体关系见2.7.2节。')
    sequence(59,62)
    addtext('主支撑剂方案覆盖134个位置；另完成0.15 mm、设计浓度0.03和0.30 mm、设计浓度0.03两套全批次对照，共新增268组运移计算。方案对照用于检查铺置对粒径及浓度的响应，产能主批次仍采用0.15 mm、浓度0.06方案。')
    clone(65)
    heading('2.4.5 结果完整性与质量标记')
    addtext('计算质量按终时、守恒、离散域一致性和压力状态检查。逐例核对裂缝与支撑剂场的网格、活动域及开度，分层支撑面积与生产模型交换面采用同一统计口径。')
    clone(68)
    addtext('前缘越过长7顶界的20例可接入上覆层表；27例越过底界，涉及端层参数延拓。本文保留层表外面积、入流和储量亏空的独立标记，并在匹配求和中计入对应的延拓区，避免把缺少原生层号误作没有流动贡献。')
    sequence(70,92)
    addtext('图2.7以u020的真实前缘示意完整缝长、缝高和相对注入点的上下扩展高度。右侧为按尖端充填比例得到的局部横向覆盖长度，上、中、下三个窗口预先固定为K41～K51、K52～K62和K63～K73；绿色层带表示静态Ⅰ、Ⅱ类层。图中长度按真实坐标等比例显示，开度为整格平均值。')
    fig('F2_geometric_metrics','图2.7 真实前缘下的几何尺度与局部横向长度')
    sequence(96,106)
    heading('2.5.4 整体形态与层间颈缩');sequence(109,113)
    sequence(115,122)
    heading('2.5.5 分层接触与主体位置');sequence(124,125)
    paragraphs(prose.AREA_CONVENTION)
    addtext('静态Ⅰ、Ⅱ类层的几何接触率保留式（2.13）的前缘口径。用于工程—地质匹配时，分别以生产域总面积和有效支撑面积为分母，统计$R_{GS,prod}$和$R_{GS,p}$，并在对应结果中标明口径。')
    clone(130)
    paragraphs(prose.EXACT_BODY)
    stats=json.loads((ROOT/'evidence/exact_mismatch.json').read_text('utf-8'))
    addtext(f"按这一统一定义，53个注入点位于静态Ⅰ、Ⅱ类层的算例中，开度积分主体均在这些层之外；主体所在层的基础应力平均比注入层低{abs(stats['mean_body_minus_inj_stress_MPa']):.2f} MPa。这53例的有效支撑区中，Ⅰ、Ⅱ类面积份额中位数仅为{100*stats['median_support_GS_fraction_given_inj_GS']:.2f}%。结果体现了当前应力输入下的层位错配，但不表示裂缝未接触优质层，也不直接等同于这些位置没有生产价值。")
    fig('F1_exact_mismatch','图2.11 基于原始数组的裂缝主体、支撑位置与静态地质甜点接触')
    addtext('u020的生产控制体面积为1612.0 m²，有效支撑面积为307.5 m²；Ⅰ、Ⅱ类层合计在总接触面积和有效支撑面积中分别占34.58%和20.37%。其开度积分主体位于约MD 1850.52 m，有效支撑形心偏移另按全部支撑单元统计。几何到达、有效支撑及主要供液层因而需要分别记录。')
    paragraphs(prose.STRESS_INTERPRETATION)
    # New table retains the supplied stress-window calculations, with exact bodies.
    import pandas as pd
    units=pd.read_csv(ROOT/'working_scripts/b106_ch2_tools/figures/data/sand_units_stress_contrast.csv')
    e=pd.read_csv(ROOT/'outputs/main/tables/eng_134.csv');rows=[]
    for r in units.itertuples():
        s=e[e.inj_MD_m.between(r.top_MD_m,r.bot_MD_m)]
        body=f'{s.body_MD_m.min():.1f}～{s.body_MD_m.max():.1f}（{len(s)}）' if len(s) else '—'
        rows.append([f'K{r.K_top}～K{r.K_bot}',f'{r.top_MD_m:.1f}～{r.bot_MD_m:.1f}',f'{r.dsig_up:.2f}',f'{r.dsig_dn:.2f}',body])
    table('表2.5 固定砂体窗口的应力差与开度积分主体', ['层段','砂体测深/m','上邻层差/MPa','下邻层差/MPa','主体测深/m（例数）'],rows,[2.1,3.3,2.1,2.1,5.06])
    addtext('上、下邻层差均为砂体顶、底外3 m窗口的平均基础应力减去砂体平均应力；主体测深由横向开度积分最大行确定。')
    heading('2.6 支撑后裂缝形态的工程甜点刻画')
    heading('2.6.1 冻结几何内的颗粒运移');sequence(149,158)
    heading('2.6.2 铺置范围与导流分区');sequence(160,161)
    addtext('图2.12、图2.13及后续应力差形态对照统一采用0～0.75 mm支撑宽度色标。六个原始形态代表例中的最大值为0.727 mm，统一范围覆盖全部所展示数值，以免色标饱和掩盖局部堆积差异。前缘内的局部留白对应未进入生产控制体的单元；填色与阈值边界均保留网格尺度，不作图像平滑。')
    fig('E0_representative_support','图2.12 代表算例的等效支撑宽度与有效支撑边界')
    sequence(164,167)
    paragraphs(prose.POST_SUPPORT)
    addtext('主方案有效支撑面积为293.0～387.0 m²，中位数337.75 m²；面积比中位数为22.07%。按预设展示规则，下偏50例、上偏18例、近井对称27例、水平长条34例、上下分离5例。上、下偏共68例，其支撑形心偏移绝对值平均为6.33 m；该量级远大于细颗粒在90 s内约0.061 m的自由沉降尺度，主要需要从冻结开度和局部输送条件解释。')
    addtext('在相同液量和砂量下，有效支撑面积的最大最小比仅为1.32，面积指标的分辨范围较窄；相同砂量并不严格固定支撑面积，开度、颗粒滞留、桥堵和分区阈值仍影响其数值。本批次更突出的差别是支撑区的垂向位置和逐层分配。因此工程侧同时保留各层的有效支撑面积、形心偏移及连接分布，随后与地质供液剖面逐层对应，不能只按总面积判断砂是否铺置在有利层位。')
    addtext('图2.13给出各支撑分布类别的代表例，图2.14将134例的面积、上下份额和支撑层位对应到同一注入深度轴。')
    fig('E1_propped_gallery','图2.13 支撑后分布的代表算例')
    fig('E2_engineering_profile','图2.14 134个位置的支撑面积、上下分配与层位范围')
    addtext('图2.15比较支撑形心偏移与有效支撑面积比$f_p$：上、下偏算例主要在位置上分离，各类别的面积比仍有较多重叠。')
    fig('E3_morphology_transition','图2.15 支撑形心偏移与有效支撑面积比的分化')
    heading('2.6.3 支撑宽度与应力敏感导流');sequence(170,174)
    heading('2.6.4 粒径与注砂浓度敏感性')
    addtext('两套新增运移对照均覆盖134个位置。0.15 mm、浓度0.03时，有效支撑面积中位数为111.25 m²；0.30 mm、浓度0.03时仅为1.75 m²，主方案则为337.75 m²。降低浓度减少颗粒供给；增大粒径同时改变桥堵尺度和有效支撑的粒径阈值，因此这组面积差不能全部解释为颗粒质量差。两套对照共出现2例源区饱和停砂，结果表保留算例标记。')
    addtext('图2.16显示，改变粒径或浓度后，各深度的支撑面积响应并不按主方案简单同比缩放。主方案工程甜点属于给定颗粒与注入制度下的相对评价，不能仅凭原始缝形将相同工程等级移用于其他支撑剂方案。新增268组的颗粒质量守恒相对误差最大为1.21×10⁻¹³。')
    fig('E4_proppant_sensitivity','图2.16 粒径及浓度对134个位置有效支撑范围的影响')
    heading('2.7 标准缝条件下的地质供液刻画')
    heading('2.7.1 三维分层渗流模型')
    addtext(source_text[177].replace('储层参数按层段赋值，裂缝形态及支撑分布来自前两阶段。','储层参数按层段赋值。地质供液扫描采用统一标准缝；后续匹配验证采用前两阶段得到的实际裂缝与支撑分布。两类计算共用下述渗流方程，几何及导流输入分别设定。'))
    sequence(178,189)
    heading('2.7.2 含油性的单相流度近似');paragraphs(prose.OIL_MOBILITY)
    multiline_eq([r'S_e=\min(1,\max(0,\frac{S_o-S_{or}}{1-S_{wc}-S_{or}}))',r'k_{ro}=\max(k_{ro,min},S_e^{n_o}),\quad k_{o,0}=k_0 k_{ro}'],32)
    heading('2.7.3 标准缝扫描与分层供液指标');paragraphs(prose.STANDARD_GEO)
    eq(r'g(MD)=\frac{N_G(MD,30\,\mathrm{d})}{A_{ref}},\quad g_K=\frac{1}{h_K}\int_{MD_{K,t}}^{MD_{K,b}}g(MD)\,dMD',33)
    heading('2.7.4 参照条件与数值核查')
    addtext(source_text[191].replace('每个注入位置设置有限导流与近似无限导流一对算例。','在后续实际缝形匹配验证中，每个注入位置设置有限导流与近似无限导流一对算例。这一配对用于检验真实工程配置，不参与标准缝地质指标的定义。'))
    sequence(192,196)
    addtext(source_text[198].replace('表2.7归纳已有校验及本批次守恒检查。','这些解析基准沿用原G0模型的验证记录。'))
    addtext(source_text[202].replace('网格及步长敏感性已在u052的7 d算例中开展。','原G0模型的网格及步长敏感性已在u052的7 d算例中开展。'))
    addtext('生产求解同时检查质量守恒、基质—裂缝交换一致性及线性残差；全批次的检查结果与产量统计在2.8.4节报告。')

def finish_numbering():
    # Renumber displayed equations in reading order; update body references consistently.
    equation_map={};number=0;equation_nodes=set()
    for node in doc._element.body:
        is_eq=bool(node.xpath('./w:tblPr/w:tblStyle[@w:val="论文公式表"]') or node.xpath('./w:pPr/w:pStyle[@w:val="公式"]'))
        if not is_eq or not node.xpath('.//m:oMath'):continue
        txt=''.join(node.xpath('.//w:t/text()'));match=re.search(r'（2\.(\d+)）\s*$',txt)
        if match:
            number+=1;equation_map[match.group(1)]=str(number);equation_nodes.add(node)
            for t in node.iter(qn('w:t')):
                if t.text:t.text=re.sub(r'（2\.\d+）\s*$',f'（2.{number}）',t.text)
    for node in doc._element.body:
        if node in equation_nodes:continue
        for t in node.iter(qn('w:t')):
            if t.text:t.text=re.sub(r'（2\.(\d+)）',lambda m:'（2.'+equation_map.get(m.group(1),m.group(1))+'）',t.text)
    # Correct section pointers after the source sections were reorganized.
    replacements={'法向应力':'闭合应力','2.8.2节':'2.6.2节','2.10.3节':'2.10节','2.9.4节':'2.8.4节',
                  '2.7节将用134组裂缝扩展结果':'2.5节将用134组裂缝扩展结果',
                  '并结合同一研究中含油饱和度与试油产量的对应关系设置含油饱和度界限':'含油饱和度采用本研究设定的操作性界限',
                  '含油饱和度界限据同一文献中含油饱和度与试油产量的统计关系设定':'含油饱和度界限为本研究的操作性设定'}
    for p in doc.paragraphs:
        for old,new in replacements.items():change_text(p._p,old,new)
    # Use the user's supplied replacement exactly; no generative image edits.
    from docx.text.paragraph import Paragraph
    for p in doc.paragraphs:
        if p.text.startswith('图2.6 '):
            prev=p._p.getprevious();assert prev.xpath('.//w:drawing')
            image_p=Paragraph(prev,doc._body)
            for child in list(prev):
                if child.tag!=qn('w:pPr'):prev.remove(child)
            image_p.add_run().add_picture(str(HERE/'archive/图2.6_用户提供_闭合应力扰动背景.png'),width=Cm(textwidth))
        elif p.text.startswith('图2.10 '):
            prev=p._p.getprevious();assert prev.xpath('.//w:drawing')
            image_p=Paragraph(prev,doc._body)
            for child in list(prev):
                if child.tag!=qn('w:pPr'):prev.remove(child)
            image_p.add_run().add_picture(str(FIG/'F3_original_geometry.png'),width=Cm(textwidth))
    # Compact the two dense parameter tables without reducing their type size.
    from docx.table import Table
    for p in doc.paragraphs:
        if p.text.startswith(('表2.6 ','表2.7 ')):
            node=p._p.getnext()
            assert node.tag==qn('w:tbl')
            for row in Table(node,doc._body).rows:
                for cell in row.cells:
                    for cp in cell.paragraphs:
                        cp.paragraph_format.space_before=Pt(0)
                        cp.paragraph_format.space_after=Pt(0)
                        cp.paragraph_format.line_spacing_rule=WD_LINE_SPACING.SINGLE
                        cp.paragraph_format.line_spacing=1.0
    # Update heading styles after all moves.
    for p in doc.paragraphs:
        if re.match(r'^2\.\d+\.\d+\s',p.text):p.style='标题2'
        elif re.match(r'^2\.\d+\s',p.text):p.style='标题1'
    for section in doc.sections:
        for header in [section.header,section.first_page_header,section.even_page_header]:
            for p in header.paragraphs:
                if '第2章' in p.text.replace(' ',''):
                    for run in p.runs:run.text=''
                    p.add_run(prose.TITLE)
    return equation_map

def references():
    sequence(277,299)
    addtext('[23] BROOKS R H, COREY A T. Hydraulic properties of porous media[R]. Fort Collins: Colorado State University, Hydrology Paper 3, 1964.','参考文献')
    addtext('[24] DETOURNAY E, PEIRCE A. On the moving boundary conditions for a hydraulic fracture[J]. International Journal of Engineering Science, 2014, 84: 147–155. DOI:10.1016/j.ijengsci.2014.06.010.','参考文献')

def main():
    if '--methods-preview' in sys.argv:
        build_common();references();eqmap=finish_numbering()
        dest=ROOT/'outputs/qa/methods_preview.docx';dest.parent.mkdir(parents=True,exist_ok=True)
        doc.save(dest)
        print(json.dumps({'internal_methods_preview':str(dest),'equations':eqmap,'shapes':len(doc.inline_shapes)},ensure_ascii=False))
        return
    jobs=json.loads((ROOT/'job_manifest.json').read_text('utf-8'))
    missing=[j['id'] for j in jobs if not (ROOT/'outputs/jobs'/j['id']/'row.json').exists()]
    if missing:raise RuntimeError(f'{len(missing)} numerical jobs incomplete; final chapter not saved')
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!='a9f20fad238c0074a6e6fe2fb72d246372aa943a46a94a9a0d53f1136a58c7a1':
        raise RuntimeError('Source Word changed from archived upload')
    import chapter_results
    build_common();chapter_results.render(sys.modules[__name__]);references()
    import editorial_finish
    editorial_finish.before_numbering(sys.modules[__name__])
    equation_map=finish_numbering()
    editorial_finish.after_numbering(sys.modules[__name__])
    # Captions stay with their figures; body paragraphs use the retained thesis style.
    alltext='\n'.join(p.text for p in doc.paragraphs)
    if '【待' in alltext or '示例数据' in alltext:raise RuntimeError('Unresolved placeholder/demo text')
    path=OUT/'第2章_双甜点匹配_106例主样本与直接入流修订_20261104.docx'
    doc.core_properties.title=prose.TITLE
    doc.core_properties.subject='B106长7工程支撑分布、标准缝地质供液及双甜点空间匹配'
    doc.core_properties.keywords='B106; 长7; 双甜点; 支撑形态; 地质供液; 分块验证'
    doc.core_properties.modified=datetime.now(timezone.utc)
    doc.core_properties.revision=(doc.core_properties.revision or 0)+1
    doc.save(path)
    audit={'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
           'output':str(path),'output_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
           'equation_map':equation_map,'paragraphs':len(doc.paragraphs),'tables':len(doc.tables),
           'inline_shapes':len(doc.inline_shapes),'native_equations':len(doc._element.xpath('.//m:oMath')),
           'completed_numerical_jobs':len(jobs),'all_required_jobs_complete':True}
    (HERE/'evidence/document_build.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    (HERE/'evidence/revised_chapter_text.txt').write_text(alltext,encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
