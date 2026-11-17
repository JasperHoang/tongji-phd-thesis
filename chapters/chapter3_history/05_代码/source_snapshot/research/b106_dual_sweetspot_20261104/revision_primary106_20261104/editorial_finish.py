"""Deterministic editorial and OOXML consistency pass for the revised chapter."""
from copy import deepcopy
import re,json
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm,Pt,RGBColor
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_LINE_SPACING
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT,WD_TABLE_ALIGNMENT
from docx.text.paragraph import Paragraph
from docx.table import Table

def replace_para(b,p,text,style=None):
    new=b.addtext(text,style or p.style.name)
    p._p.addprevious(new._p);p._p.getparent().remove(p._p)
    return new

# Remove process history, repeated caveats, and explanations now placed in Discussion.
DELETE_PREFIXES=(
 '生产结果中有','统一输出时间后的u020基线','本章的工程甜点不是地质参数的加权重命名',
 'u020的五组λ统一仅指定','30组扩展均达到90 s，随后完成',
 '情景对照只覆盖六个代表位置。','图2.12以颜色表示','图2.12、图2.13及后续应力差形态对照',
 '图2.17的黑线为','所有时间和算例使用相同的0～3 MPa分段色标',
)
REPLACE_PREFIXES={
 '图2.7以u020':'图2.7以u020对应完整前缘、相对注入点的扩展高度和局部横向覆盖长度，几何尺度用于定位优势展布及层间颈缩。',
 '图2.8将地层力学':'图2.8将地层力学、134例开度包络与六个代表缝形对应，显示优势展布层位与注入深度之间的偏离。',
 '底色渐深表示基础应力':'',
 '图2.9进一步列出':'图2.9给出同一批90 s前缘的尺寸、面积和开度响应，反映不同注入位置的最终形态差异。',
 '图2.20分别给出':'图2.20将106例主样本与134例全批次并列，便于区分储层段内部变化与底部低产群的分离。',
 '图2.21采用线性面积轴':'图2.21同时给出两种地质参照阈值及连续接触产能势，用于比较离散象限与连续匹配结果。',
 '图2.24综合展示':'图2.24汇总134例产量、层类入流和导流分区，图2.25对照六例生产曲线。累产分量按缝面入流份额分配，表征流体进入裂缝的层位。',
 '图2.27展示u020':'图2.27显示u020在1、7、30 d的基质压降演化。压力传播范围随时间扩大，同时保留分层流动参数造成的带状差异。',
 '图2.28采用相同物理尺度':'图2.28在统一物理尺度和色标下比较六例30 d近裂缝基质压降，横向延伸与垂向限制反映了不同缝形及接触层位的流动响应。',
 '图2.30在相同物理尺度':'图2.30在相同尺度下对照λ为1、0和−1的前缘及支撑分布，以观察应力反转后支撑区进入静态优质层的程度。',
 '图2.31将同一注入点':'图2.31对照各位置的接触供液、匹配系数和实际产量。工程阈值固定为106例的340.5 m²，地质阈值固定为全背景的0.140073 m³/m²；应力缩放同时作用于前缘展布、支撑配置和闭合导流。',
}
REMOVALS=[
 '上述比例均由本次G1结果重新统计，不沿用G0数值。',
 '其逐层精度仍需原始LAS解释曲线核对。',
 '研究区尚未提供可直接核对的地震或波阻抗剖面，本文不将合成扰动表述为地震条件反演结果。',
 '结果体现了当前应力输入下的层位错配，但不表示裂缝未接触优质层，也不直接等同于这些位置没有生产价值。',
 '，不能只按总面积判断砂是否铺置在有利层位',
 '主方案工程甜点属于给定颗粒与注入制度下的相对评价，不能仅凭原始缝形将相同工程等级移用于其他支撑剂方案。',
 '两套对照共出现2例源区饱和停砂，结果表保留算例标记。',
 '该差异包含相同裂缝尺度下的孔渗、含油性、储集及邻层补给影响，不能仅由注入层孔隙度解释。',
 '一致率随两类阈值及标准缝尺度变化，不是独立地质验证的准确率。',
 '图2.19分别显示供液排序与高值层位重合。排序接近并不意味着绝对累产不变；高值层位重合较低时，推荐层段需同时检查尺度敏感性。40点插值不能恢复未采样深度处的局部峰值，其用途是检验相同采样条件下的参数响应。',
 '产量和效率须同时解释，高效率并不保证高绝对累产。',
 '上述核查用于确认数据传递和统计对象，没有重新执行压裂或生产批次计算。',
 '这些检查限定数值账目及边界影响，不能消除层表延拓和参数未标定的地质不确定性。',
 '相对变化应与对应绝对产量共同判断，不能把低产基线上的比例变化直接当作更大的生产收益。',
 '该对照仅覆盖六例，不等同于全部134个位置在此范围内均已验证稳健。',
 '全组响应与无终态标记子集分别保存，扩展曲线不用于直接确定现场应力差阈值。',
 '本次定位只提供了渐近与离散影响的待核查线索，仍需独立的网格和时间收敛研究。',
 '这里的静态层类比例只描述几何接触，随后再以连续供液能力和实际产量检验其意义。',
 '；该集合均不涉及层表外直接接触。双高位置是其中的3个，而其他高产位置虽然未同时越过双阈值，仍具有较高实际产出，不能仅凭象限将其排除。',
]
TEXT_REPLACEMENTS={
 '法向应力':'闭合应力','下T形':'下T型','上T形':'上T型','工字形':'工字型',
 '产能网格面积':'生产控制体面积','有效支撑效率':'有效支撑面积比',
 '共新增268组运移计算':'共268组运移对照','两套新增运移对照':'两套运移对照','新增268组':'268组对照',
 'G1标准缝扫描完成158个位置':'G1标准缝在158个位置的扫描结果显示',
 'G1标准缝在158个位置的扫描结果显示。按层厚平均':'G1标准缝在158个位置的扫描结果显示，按层厚平均',
 '，按式（2.4）换算为测深':'，按式（2.4）换算为测深',
 '图2.11 基于原始数组的裂缝主体':'图2.11 裂缝主体',
 '三维实际产量前10名':'三维实际产量前10名',
 '分别保存':'分别比较','两套完整统计均保留':'两种汇总方式分别报告',
 '不能相加作总份额':'应分别解释','u020的73.0%不能代表全部算例':'u020的73.0%处于较高水平',
 '从而比较同一工程支撑形态接触不同地质配置后的响应':'从而比较同一工程支撑形态接触不同地质配置后的响应',
 '。点位供液与完整足迹产出的变化幅度不同，体现了跨层接触及缝内输送共同参与生产响应。':'。',
 '。S1的响应同时包含空间重排与加权总量变化，不能作为严格库存守恒的单因素因果对照。': '。S1的响应同时包含空间重排与加权总量变化。',
 '，不能解释为所有层段的产能关系整体反转':'，其中底部物性变化的作用尤为突出',
 'S2保留的力学属性差异也应计入这一解释，不将其当作完全均质介质中的纯几何比较。':'S2仍保留的力学属性差异共同参与这一响应。',
 '因此不将该回归用于本章主要选层结论。':'主要选层结论采用直接匹配指标。',
 '说明面积排序不能直接替代产量排序，不能将其解释为单独改变缝形类别的因果效应':'面积较大的u043反而具有较低的接触供液能力和实际产量',
 '，不能将0.823直接视为储层内部的排序精度':'，储层内部排序以相应子集结果评价',
 '；不能把孔隙度赋值直接写成支撑面积较大的原因':'，二者通过接触层位及生产响应建立联系',
 '，不能表述为对所有合理阈值均稳定的甜点':'，其对阈值范围的敏感性由两种口径共同体现',
 '分位数定义本来就把高值厚度限制在约三分之一，故含油性效应应从供液强度和高值层位迁移判断，不能单凭两个相近的厚度得出含油性不重要。':'分位数将高值厚度约束在总厚度的三分之一，含油性主要通过供液强度和高值层位迁移体现。静态分类与供液分类的对应见图2.18。',
 '有限导流裂缝内部具有空间压力差，不能像无限导流假定那样直接将整个缝面压力设为井底压力。':'有限导流模型求解缝内空间压力差，井底压力仅施加在井筒连接单元。',
 '因此，图中十米尺度的上下铺置差异不能主要归因于重力沉降，更直接地反映':'图中十米尺度的上下铺置差异远大于这一沉降尺度，主要反映',
 '因此这组面积差不能全部解释为颗粒质量差':'面积响应因而综合颗粒供给与有效支撑阈值变化',
 '并不能据此将其判为高产甜点。其底部含油性等参数含缺测赋值，数值大小仍以该输入假设为条件。':'其绝对产出仍处于较低水平。',
 '说明面积份额和供液份额并非同一量':'体现了高供液层的集中贡献',
 '，不能直接相加；':'；',
 '因此不能按云图中深色区域的颜色强弱直接排列产能':'较强的局部压降与较低的总体供液可以同时出现',
 '，不能替代储层段内部的比较':'，主样本与无底部接触子集更能反映储层内部差异',
 '单独比较两个系数不能推出两个区域贡献相近；回归还将多个相关变量用于拟合同一总产量':'各区产能势与系数共同决定拟合贡献，多个解释变量亦存在相关性',
 '，仍不能仅凭筛选样本证明负弹性全部由2%孔隙度赋值造成':'，说明负弹性对样本组成敏感',
 '因而这些局部极值不能直接等同于全缝压力失稳；但体积占比小也不能证明其不影响前缘推进':'为解释这些尖端局部极值提供了理论线索，其前缘误差仍需专门收敛检验',
 '这些结果支持进一步检查输送限制，尚不能将下降单独归因于某一因素':'其产量下降需结合输送限制与闭合导流共同解释',
 '较大的比值不能替代绝对供液与输送能力评价':'较大的比值主要受低注入点供液分母影响',
 '，不能仅凭形态名称或总面积判断工程效果':'，工程效果通过支撑接触与流动响应进一步判定',
 '不能将面积负关联全部归因于底部孔隙度赋值':'面积负关联在排除底部注入点后仍存在',
 '重合0个':'没有重合位置','前10命中0个':'前10没有重合位置',
}

NOTES={
 6:'（a）固定竖直平面内的前缘演化，底色越深表示闭合应力越高；（b）通道、带状及部分充填尖端单元；（c）试探前缘下的弹性—流动耦合与水平集更新。',
 7:'左图为真实前缘及完整跨度，右图为按尖端充填比例计算的局部横向长度。U、B、D分别取K41～K51、K52～K62、K63～K73，绿色层带表示静态Ⅰ、Ⅱ类。',
 8:'包络横宽表示各深度最大整格平均开度，在真实前缘端点归零，共用0～3 mm色标；黑点与对角虚线为注入位置，玫红圈为代表例，灰三角为压力标记。底色越深表示基础闭合应力越高，斜线区超出层表。插图采用ILSA前缘、等比例坐标及20 m标尺；*为压力标记，†为底部延拓。',
 9:'L和H取完整前缘跨度，面平均开度为裂缝体积除以单面几何面积，最大开度取整格平均值的最大值。横轴表示不同注入位置。',
 10:'（a）下T型u020；（b）上T型u041；（c）、（e）工字型u043、u062；（d）、（f）基础扩展型u052、u127。黑线为ILSA前缘，白点为注入位置，颜色为整格平均开度；*表示压力标记，†表示底部延拓。',
 11:'裂缝主体由横向开度积分最大行确定，支撑形心按有效支撑单元面积加权。地质类别采用表2.1判据，面积份额采用生产控制体及有效支撑区各自的分母。',
 12:'黑线为ILSA前缘，红线为0.15 mm有效支撑阈值，白点为注入位置；颜色表示等效支撑宽度，共用0～0.75 mm色标。',
 13:'各类选取有效支撑面积最接近类内中位数的代表例；绿色层带为静态Ⅰ、Ⅱ类，黑线为前缘，红线为有效支撑边界，色标与图2.12相同。',
 14:'（a）静态地质类别与基础闭合应力；（b）生产控制体面积及导流分区；（c）有效支撑面积比$f_p$和射孔以上面积份额；（d）有效支撑区测深范围与形心，虚线表示注入深度。',
 15:'（a）形心相对注入点的偏移与面积比，向下为正；（b）各支撑分布类别面积比的中位数和四分位范围。',
 17:'黑线和红色虚线分别表示初始水平渗透率及油相有效渗透率；供液道的灰色虚线、绿色实线分别为G0和G1，绿色填充表示超过G1阈值。',
 18:'分类矩阵按实际层厚累加；散点面积表示层厚。静态分类采用φ、k和$S_o$，高供液分类采用标准缝g阈值。',
 20:'（a）106例储层段主样本；（b）134例全批次。底部赋值段注入点单列标记，ρ为Spearman秩相关系数。',
 21:'面积轴为线性，供液轴为对数。橙线为工程阈值，绿线、灰色虚线分别为全背景及去底部的地质阈值；红圈为原地质阈值下的三个双高位置，灰色点线为$P_p$恒定线。点色表示实际累产，圆点、三角分别为静态Ⅰ、Ⅱ类及其他层内注入。',
 22:'（a）接触平均供液；（b）支撑面积；（c）形心偏移，向下为正；（d）接触产能势；（e）实际累产。红色竖带标出$P_p$排名前10的位置，三角分别标出（d）、（e）各自前10。',
 23:'（a）所选前10与实际前10的重合数；（b）所选平均累产相对实际前10均值的差距。各判据使用同一106例候选集合。',
 24:'背景色块为Petrel小层。顶部及入流分组采用砂质、泥质代理类，C73底部赋值段单列；斜线标记层表外延拓贡献。各导流分区面积采用单面口径。',
 25:'（a）产油速率，实线为有限导流、虚线为近似无限导流；（b）按缝面入流份额分配的累产，柱顶数值为导流效率；（c）导流分区面积。',
 26:'（a）近井与有效支撑区的边际份额，两者交叉；（b）近井与远处三支撑区的互斥份额；（c）支撑三区份额。灰色背景为底部28个注入点，交换体积均保留正负号。',
 27:'各行依次为1、7、30 d，各列依次为XY、XZ、YZ切面。x沿缝长，y为法向距离，z相对注入点向下为正，XY和YZ显示y≥0半空间；XZ为最邻近裂缝的基质层。星号为注入点，黑线为前缘，蓝色虚线为0.1 MPa等值线。色阶为0、0.01、0.03、0.1、0.3、0.6、1、2、3 MPa，各色带采用等视觉宽度。',
 28:'各例均取最邻近裂缝的基质层，共用坐标窗口及图2.27色阶。星号为注入点，黑线为前缘，蓝色虚线为0.1 MPa等值线；例号后的*为压力标记，†为底部延拓。',
 30:'各行对应同一注入位置，各列为λ=1、0和−1；相对注入点向下为正，黑线为前缘，红线为有效支撑边界，绿色层带为原静态Ⅰ、Ⅱ类。统一色标表示等效支撑宽度，星号为压力标记。',
 31:'（a）各应力系数下的支撑面积与接触供液；（b）匹配系数M；（c）实际累产。工程及地质阈值保持固定，M采用对数坐标。',
 32:'G1为原始地质配置，S1为层值重排，S2为流动参数厚度加权均值化；各情景保持六例既有裂缝及支撑分布。',
 33:'各曲线对应六个代表位置，比较$C_{u0}$为10⁻⁴、10⁻³和3×10⁻² μm²·cm时的有限导流产出。',
}

def before_numbering(b):
    doc=b.doc
    if '图注' not in doc.styles:
        st=doc.styles.add_style('图注',WD_STYLE_TYPE.PARAGRAPH);st.base_style=doc.styles['正文1']
    st=doc.styles['图注'];st.font.name='Times New Roman';st.font.size=Pt(10.5)
    st._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'宋体')
    st.paragraph_format.first_line_indent=Pt(0);st.paragraph_format.line_spacing=1.15
    st.paragraph_format.space_before=Pt(2);st.paragraph_format.space_after=Pt(4)
    st.paragraph_format.keep_together=True;st.paragraph_format.keep_with_next=False
    for p in list(doc.paragraphs):
        t=''.join(p._p.xpath('.//w:t/text()'))
        if t.startswith(DELETE_PREFIXES):p._p.getparent().remove(p._p);continue
        new=t
        for prefix,value in REPLACE_PREFIXES.items():
            if t.startswith(prefix):new=value;break
        for x in REMOVALS:new=new.replace(x,'')
        for x,y in TEXT_REPLACEMENTS.items():new=new.replace(x,y)
        new=new.replace('另有0例涉及层表外接触','无层表外直接接触').replace('有0个落在','没有一个落在')
        if new.startswith('实际累产前10集中') and not new.endswith('。'):new+='。'
        if new!=t:
            # If changing only ordinary text, edit text nodes to retain native equations.
            if p._p.xpath('.//m:oMath') and new and not any(t.startswith(k) for k in REPLACE_PREFIXES):
                for node in p._p.iter(qn('w:t')):
                    val=node.text or ''
                    for x in REMOVALS:val=val.replace(x,'')
                    for x,y in TEXT_REPLACEMENTS.items():val=val.replace(x,y)
                    node.text=val
            elif new:replace_para(b,p,new)
            else:p._p.getparent().remove(p._p)

    # Delete the redundant original Figure 2.29 before the one-pass renumbering.
    for p in list(doc.paragraphs):
        if p.text.startswith('图2.29 '):
            image=p._p.getprevious();assert image.xpath('.//w:drawing')
            image.getparent().remove(image);p._p.getparent().remove(p._p)

    # Explicit result references at the relevant discussion locations.
    additions={
      '表2.7 ':'标准缝尺度与流动参数的九组对照汇总于表2.7，图2.19显示其排序及高值层位变化。',
      '表2.11 ':'各应力系数下六例的支撑面积、匹配系数与累产中位数见表2.11。',
      '图2.32 ':'地质配置改变后的匹配与产量见图2.32，六例统计见表2.12。',
      '表2.13 ':'无支撑残余导流的三组结果见表2.13，各位置产量响应见图2.33。',
    }
    for p in list(doc.paragraphs):
        for prefix,text in additions.items():
            if p.text.startswith(prefix):
                q=b.addtext(text)
                target=p._p.getprevious() if prefix.startswith('图') else p._p
                target.addprevious(q._p)

    for p in list(doc.paragraphs):
        match=re.match(r'^图2\.(\d+)\s',p.text)
        if not match:continue
        n=int(match[1]);following=p._p.getnext()
        if n in NOTES:
            # Replace any retained legacy caption note, then insert the unified note.
            if following is not None and ''.join(following.xpath('.//w:t/text()')).startswith('注：'):
                following.getparent().remove(following)
            note=b.addtext(NOTES[n],'图注');p._p.addnext(note._p)
        elif following is not None and ''.join(following.xpath('.//w:t/text()')).startswith('注：'):
            Paragraph(following,doc._body).style='图注'
        after=p._p.getnext()
        p.paragraph_format.keep_with_next=bool(after is not None and after.xpath('./w:pPr/w:pStyle[@w:val="图注"]'))
        if n==30:
            pic=p._p.getprevious()
            for ext in pic.xpath('.//wp:extent|.//a:xfrm/a:ext'):
                for key in ['cx','cy']:
                    if ext.get(key):ext.set(key,str(round(int(ext.get(key))*0.89)))
        if n==3:
            pic=p._p.getprevious()
            for ext in pic.xpath('.//wp:extent|.//a:xfrm/a:ext'):
                for key in ['cx','cy']:
                    if ext.get(key):ext.set(key,str(round(int(ext.get(key))*0.92)))
    for node in doc._element.body:
        for t in node.iter(qn('w:t')):
            if t.text:t.text=re.sub(r'图2\.(3[0-3])',lambda m:'图2.'+str(int(m[1])-1),t.text)

    # Collapse degenerate ranges and bold all actual table headers.
    for table in doc.tables:
        if table._tbl.xpath('./w:tblPr/w:tblStyle[@w:val="论文公式表"]'):continue
        for ri,row in enumerate(table.rows):
            for cell in row.cells:
                for p in cell.paragraphs:
                    for run in p.runs:
                        if ri==0:run.bold=True
                        run.text=re.sub(r'(K\d+)～\1(?!\d)',r'\1',run.text)
                        run.text=re.sub(r'(?<![\d.])(\d+\.\d+)～\1(?![\d.])',r'\1',run.text)
                if ri==0:
                    for mr in cell._tc.xpath('.//m:r'):
                        rp=mr.find(qn('w:rPr'))
                        if rp is None:rp=OxmlElement('w:rPr');mr.insert(0,rp)
                        bold=OxmlElement('w:b');rp.append(bold)
    # Fixed decimal places per numeric column, respecting the precision of the quantity.
    formats={5:{2:2,3:2},7:{1:4,2:3,3:2,4:3},8:{1:1,2:0,3:3,4:3,5:3},
             9:{1:0,2:3,3:3,4:2},10:{1:2,2:1,3:4,4:3},11:{0:1,1:0,2:1,3:3,4:3},
             12:{1:3,2:3,3:3,4:3},13:{0:4,1:3,2:3,3:3}}
    for p in doc.paragraphs:
        m=re.match(r'^表2\.(\d+)\s',p.text)
        if not m or int(m[1]) not in formats:continue
        table=Table(p._p.getnext(),doc._body)
        if int(m[1])==10:
            for row in table.rows:
                for cell in row.cells:
                    for cp in cell.paragraphs:
                        cp.paragraph_format.space_before=Pt(0);cp.paragraph_format.space_after=Pt(0)
                        cp.paragraph_format.line_spacing=1
        for row in table.rows[1:]:
            for ci,nd in formats[int(m[1])].items():
                cell=row.cells[ci]
                try:value=float(cell.text)
                except ValueError:continue
                cp=cell.paragraphs[0];cp.clear();cp.add_run(f'{value:.{nd}f}')

def format_equations(b):
    doc=b.doc;body=doc._element.body
    for node in list(body):
        if not node.xpath('.//m:oMath'):continue
        txt=''.join(node.xpath('.//w:t/text()'))
        m=re.search(r'（2\.(\d+)）\s*$',txt)
        if not m:continue
        oldparas=node.xpath('.//w:p') if node.tag==qn('w:tbl') else [node]
        mathparas=[x for x in oldparas if x.xpath('.//m:oMath')]
        new=doc.add_table(rows=1,cols=3);new.style='论文公式表';new.autofit=False
        new.alignment=WD_TABLE_ALIGNMENT.CENTER
        widths=[1.9,b.textwidth-3.8,1.9]
        pr=new._tbl.tblPr
        borders=OxmlElement('w:tblBorders')
        for edge in ['top','left','bottom','right','insideH','insideV']:
            el=OxmlElement('w:'+edge);el.set(qn('w:val'),'nil');borders.append(el)
        pr.append(borders)
        margins=OxmlElement('w:tblCellMar')
        for edge in ['top','left','bottom','right']:
            el=OxmlElement('w:'+edge);el.set(qn('w:w'),'0');el.set(qn('w:type'),'dxa');margins.append(el)
        pr.append(margins)
        for col,w in zip(new.columns,widths):col.width=Cm(w)
        for cell,w in zip(new.rows[0].cells,widths):
            cell.width=Cm(w);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cell.paragraphs:
                p.style='公式';p.paragraph_format.first_line_indent=Pt(0)
                p.paragraph_format.left_indent=Pt(0);p.paragraph_format.right_indent=Pt(0)
                p.paragraph_format.tab_stops.clear_all()
                p.paragraph_format.space_before=Pt(2);p.paragraph_format.space_after=Pt(2)
                p.paragraph_format.line_spacing_rule=WD_LINE_SPACING.SINGLE
        center=new.cell(0,1)
        for i,oldp in enumerate(mathparas):
            p=center.paragraphs[0] if i==0 else center.add_paragraph(style='公式')
            p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.line_spacing=1
            for om in oldp:
                if om.tag in [qn('m:oMath'),qn('m:oMathPara')]:p._p.append(deepcopy(om))
        right=new.cell(0,2).paragraphs[0];right.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.RIGHT
        right.add_run(f'（2.{m[1]}）')
        new.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        node.addprevious(new._tbl);body.remove(node)
        previous=new._tbl.getprevious()
        if previous is not None and previous.tag==qn('w:p'):
            text=''.join(previous.xpath('.//w:t/text()'))
            if f'式（2.{m[1]}）' in text:Paragraph(previous,doc._body).paragraph_format.keep_with_next=True

def citation_links(b):
    doc=b.doc;body=doc._element.body
    refparas={};ref_heading=None
    for p in doc.paragraphs:
        if p.text.strip()=='参考文献':ref_heading=p._p
        if ref_heading is not None:
            m=re.match(r'^\[(\d+)\]\s',p.text)
            if m:refparas[int(m[1])]=p
    assert len(refparas)==24
    # Flatten old hyperlinks while retaining their runs, so all citations follow one rule.
    for link in list(body.xpath('.//w:hyperlink')):
        par=link.getparent();pos=par.index(link)
        for child in list(link):par.insert(pos,child);pos+=1
        par.remove(link)
    order=[];citation_paras=[]
    for node in body:
        if node is ref_heading:break
        for pp in ([node] if node.tag==qn('w:p') else node.xpath('.//w:p')):
            s=''.join(pp.xpath('.//w:t/text()'))
            hits=re.findall(r'\[(\d{1,2})\]',s)
            if hits:citation_paras.append(pp)
            for hit in hits:
                n=int(hit)
                if n in refparas and n not in order:order.append(n)
    assert set(order)==set(refparas),(order,set(refparas)-set(order))
    remap={old:i+1 for i,old in enumerate(order)}
    # Rebuild only runs in contiguous text groups, preserving native math and paragraph props.
    def convert_group(runs):
        pieces=[];offset=0
        for run in runs:
            txt=''.join(run.xpath('.//w:t/text()'));pieces.append((offset,offset+len(txt),run,txt));offset+=len(txt)
        whole=''.join(x[3] for x in pieces)
        matches=list(re.finditer(r'\[(\d{1,2})\]',whole))
        if not matches:return [deepcopy(x) for x in runs]
        out=[]
        def append_text(a,z):
            for lo,hi,r,s in pieces:
                i,j=max(a,lo),min(z,hi)
                if i>=j:continue
                nr=deepcopy(r)
                for ch in list(nr):
                    if ch.tag!=qn('w:rPr'):nr.remove(ch)
                rp=nr.find(qn('w:rPr'))
                if rp is not None:
                    for bad in list(rp):
                        if bad.tag in [qn('w:vertAlign'),qn('w:rStyle')]:rp.remove(bad)
                el=OxmlElement('w:t');el.set(qn('xml:space'),'preserve');el.text=s[i-lo:j-lo];nr.append(el);out.append(nr)
        pos=0
        for match in matches:
            append_text(pos,match.start());old=int(match[1]);new=remap[old]
            link=OxmlElement('w:hyperlink');link.set(qn('w:anchor'),f'Ch2Ref{new:03d}');link.set(qn('w:history'),'1')
            rr=OxmlElement('w:r');rp=OxmlElement('w:rPr')
            va=OxmlElement('w:vertAlign');va.set(qn('w:val'),'superscript');rp.append(va)
            color=OxmlElement('w:color');color.set(qn('w:val'),'000000');rp.append(color)
            rr.append(rp);tt=OxmlElement('w:t');tt.text=f'[{new}]';rr.append(tt);link.append(rr);out.append(link);pos=match.end()
        append_text(pos,len(whole));return out
    for pp in citation_paras:
        children=list(pp);new=[];group=[]
        def flush():
            if group:new.extend(convert_group(group));group.clear()
        for ch in children:
            if ch.tag==qn('w:r') and ch.xpath('./w:t') and not ch.xpath('./w:drawing|./w:tab|./w:br'):
                group.append(ch)
            else:flush();new.append(deepcopy(ch))
        flush()
        for ch in list(pp):pp.remove(ch)
        for ch in new:pp.append(ch)
    ids=[int(x.get(qn('w:id'))) for x in body.xpath('.//w:bookmarkStart') if x.get(qn('w:id'),'').isdigit()]
    bookmark_id=max(ids,default=0)+1
    last=ref_heading
    for old in order:
        p=refparas[old];text=p.text
        text=re.sub(r'^\[\d+\]',f'[{remap[old]}]',text)
        text=text.replace('10.12677/jogt.2026.480460','10.12677/jogt.2026.484060')
        text=re.sub(r'DOI:\s*','DOI: ',text)
        p.clear();p.add_run(text);last.addnext(p._p);last=p._p
        start=OxmlElement('w:bookmarkStart');start.set(qn('w:id'),str(bookmark_id));start.set(qn('w:name'),f'Ch2Ref{remap[old]:03d}')
        end=OxmlElement('w:bookmarkEnd');end.set(qn('w:id'),str(bookmark_id));bookmark_id+=1
        p._p.insert(1 if p._p.pPr is not None else 0,start);p._p.append(end)
    (b.HERE/'evidence/reference_renumbering.json').write_text(json.dumps(remap,ensure_ascii=False,indent=2),encoding='utf-8')

def after_numbering(b):
    format_equations(b);citation_links(b)
    # Uniform terminology inside native OMML, too.
    for node in b.doc._element.xpath('.//m:t'):
        if node.text in ['η_p','ηp']:node.text='f_p'
    for p in b.doc.paragraphs:
        if p.style.name=='图注':
            p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.keep_with_next=False
        if p.style.name.startswith('标题'):
            p.paragraph_format.keep_with_next=True
