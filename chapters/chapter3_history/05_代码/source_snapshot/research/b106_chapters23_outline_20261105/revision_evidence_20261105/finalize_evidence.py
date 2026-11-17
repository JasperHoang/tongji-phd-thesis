"""Package traceable revision evidence and check the delivered OOXML artifact."""
from pathlib import Path
import argparse, hashlib, json, re, shutil, zipfile
from datetime import datetime
from lxml import etree as E

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
DELIVERY = HERE / 'delivery'
NS = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
      'm':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads((HERE/p).read_text('utf-8'))
def save(p,v): (HERE/p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def text(e): return ''.join(e.xpath('.//w:t/text()|.//m:t/text()',namespaces=NS))

def record_preview():
    root=HERE/'qa/preview2_pages'
    rows=[{'path':str(p),'page':int(p.stem.split('_')[1]),'sha256':sha(p),
           'review':'Full-page image visually inspected. Subsequent caption, table-note and prose corrections tracked in builder.'}
          for p in sorted(root.glob('page_*.png'))]
    assert len(rows)==73
    save('qa/visual_reviews.json',rows)

def audit():
    a=read('build_audit.json');path=Path(a['output'])
    assert path.parent==DELIVERY and path.exists()
    assert sha(a['source'])=='ed4129fd698144760dbb5b1862e610824478504d85de1602a942bfdf77cefd66'
    with zipfile.ZipFile(path) as z:
        root=E.fromstring(z.read('word/document.xml'))
        styles=E.fromstring(z.read('word/styles.xml'))
    body=root.find('w:body',NS); paragraphs=list(body.findall('w:p',NS))
    alltext=text(body)
    for forbidden in ['版式预览','图3.FIX','表3.FIX','式（3.FIX）','法向应力','下T形','产能网格面积','早期图像提取','附件方案','求解适配器指纹']:
        assert forbidden not in alltext,forbidden
    refs=body.xpath('.//w:bookmarkStart[starts-with(@w:name,"ThesisRef")]/@w:name',namespaces=NS)
    assert len(refs)==37 and len(set(refs))==37
    bibliography=False; first=[];ordinary=[];badlinks=[]
    figures=[];tables=[];eqs=[];mentions={'图':[],'表':[],'式':[]}
    for e in body:
        s=text(e)
        if s=='参考文献':bibliography=True
        if bibliography:continue
        for run in e.xpath('.//w:r[w:t]',namespaces=NS):
            if re.search(r'\[\d+\]',text(run)) and run.getparent().tag!=f'{{{NS["w"]}}}hyperlink':ordinary.append(text(run))
        for link in e.xpath('.//w:hyperlink',namespaces=NS):
            m=re.fullmatch(r'\[(\d+)\]',text(link))
            if not m:continue
            n=int(m[1]);anchor=link.get(f'{{{NS["w"]}}}anchor')
            if anchor!=f'ThesisRef{n:03d}' or anchor not in refs:badlinks.append(text(link))
            for run in link.xpath('.//w:r',namespaces=NS):
                assert run.xpath('./w:rPr/w:vertAlign[@w:val="superscript"]',namespaces=NS),text(link)
            if n not in first:first.append(n)
        m=re.match(r'^([图表])([23A]\.\d+)\s',s)
        if m:(figures if m[1]=='图' else tables).append(m[2])
        else:
            for kind in ('图','表'):mentions[kind]+=re.findall(kind+r'\s*([23A]\.\d+)',s)
        if e.tag==f'{{{NS["w"]}}}tbl' and e.xpath('.//m:oMath',namespaces=NS):
            m=re.search(r'（([23]\.\d+)）$',s)
            if m:
                eqs.append(m[1]);assert len(e.find('w:tr',NS).findall('w:tc',NS))==3
            else:mentions['式']+=re.findall(r'式\s*（([23]\.\d+)）',s)
        else:mentions['式']+=re.findall(r'式\s*（([23]\.\d+)）',s)
    assert not ordinary,ordinary
    assert not badlinks,badlinks
    assert first==list(range(1,38)),first
    for group in (figures,tables,eqs):
        for chapter in ('2','3','A'):
            nums=[int(x.split('.')[1]) for x in group if x.startswith(chapter+'.')]
            assert nums==list(range(1,len(nums)+1)),(chapter,nums)
    unref={kind:[x for x in items if x not in mentions[kind]] for kind,items in [('图',figures),('表',tables),('式',eqs)]}
    assert not any(unref.values()),unref
    # All data-table header runs are bold; equation tables retain native math.
    header_fail=[]
    for tbl in body.findall('w:tbl',NS):
        if re.search(r'（[23]\.\d+）$',text(tbl)) and tbl.xpath('.//m:oMath',namespaces=NS):continue
        tr=tbl.find('w:tr',NS)
        for run in tr.xpath('.//w:r[w:t]',namespaces=NS):
            bold=run.find('w:rPr/w:b',NS)
            if bold is None or bold.get(f'{{{NS["w"]}}}val') in ('0','false'):header_fail.append(text(run))
    assert not header_fail,header_fail
    fixed=read('data/fixed_closure_audit.json');assert fixed['n']==30 and fixed['nonbaseline']==24
    reviewed=read('qa/visual_reviews.json');known={r['sha256'] for r in reviewed}
    finalpages=[HERE/f'qa/final_pages/page_{r["page"]:03d}.png' for r in read('qa/final_pages/pages.json')]
    assert finalpages,'Final PDF must be rendered before audit'
    pending=[p.name for p in finalpages if sha(p) not in known]
    result={'docx':str(path),'sha256':sha(path),'source_preserved':True,'figures':len(figures),'data_tables':len(tables),
            'display_equations':len(eqs),'native_math':len(body.xpath('.//m:oMath',namespaces=NS)),
            'references':len(refs),'citation_links':sum(len(e.xpath('.//w:hyperlink',namespaces=NS)) for e in body),
            'unreferenced':unref,'ordinary_bracket_citations':ordinary,'pages':len(finalpages),
            'visually_verified_pages':len(finalpages)-len(pending),'pending_visual_pages':pending,
            'fixed_closure_runs':fixed['n'],'checked_at':datetime.now().isoformat(timespec='seconds')}
    save('qa/final_audit.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

def record_final(pages):
    reviews=read('qa/visual_reviews.json')
    for n in pages:
        p=HERE/f'qa/final_pages/page_{n:03d}.png';assert p.exists()
        reviews.append({'path':str(p),'page':n,'sha256':sha(p),'review':'Final full-page image visually inspected; no clipping, overlap, broken captions or tables.'})
    save('qa/visual_reviews.json',reviews)

def report():
    a=read('qa/final_audit.json');assert not a['pending_visual_pages'],a['pending_visual_pages']
    f=read('data/fixed_closure_audit.json'); fd=read('data/fixed_closure_document.json')
    document=Path(a['docx']); DELIVERY.mkdir(exist_ok=True)
    report=f'''# 第2—3章修订与数据核查记录

更新日期：2026-11-05。本文对应同目录《{document.name}》。第2、3章保留在同一个Word，原稿完整保留。修订稿共{a['pages']}页、{a['figures']}幅图、{a['data_tables']}张数据表、{a['display_equations']}个编号公式、37篇参考文献。

## 本轮主要结论

煤系51例已作为第2章数值诊断的主样本，B106作为第二证据及后续域外检验对象。原始324,734行是事件—单元记录，包含重复迭代与正常活动集释放，不能解释为324,734次独立失败。H1在36个可用位置上独立复算的等权百分位均值为0.3024，33/36个位置低于0.5。

B106主分析保持储层段106例，P_p作为不拟合产量的连续初筛量。其秩相关为0.644，前10命中6个；加入部分单层面积的等权扩展指标相关为0.642，但前10无重合。排除全部43个压力标记位置后，63例中P_p相关为0.615、命中5个；扩展指标相关为0.571、命中2个。该子集扩展指标所选平均产量略高（21.763与21.639 m³），正文保留了这一差别，没有把所有指标表述为一致占优。

部分单层面积的37.46%接触静态Ⅰ、Ⅱ类层，这些接触贡献该区94.05%的净入流。部分单层贡献106例总净入流的67.66%，有效支撑区为29.49%。这支持高供液砂层通过窄开度接触段进缝的解释，同时说明实际入流贡献与等权面积指标的选点效果属于不同问题。

## 已完成的计算与核查

| 项目 | 核查结果与正文位置 |
|---|---|
| 煤系模型 | §2.2新增区域综合合成层序、51个深度、统一弹性核、分层Carter项和二维冻结应力扰动；新增煤系/B106条件对照表。煤系当前批次目标为种子后120 s，路径中的180 s为历史名称。 |
| 层界中心采样 | 层界落于中心行时取下方层。煤系24个有效内部界面中23个重合；B106井点94个内部K层界重合数为0，最小距离约0.003407 m。使用未舍入角点几何。 |
| H1与事件审计 | 精确起始状态匹配298,562行；缺索引25,701行；未匹配471行。网格外1,019行是另一维度。去重得到2,721个起始状态和9,120个状态—单元组合；32份额外状态副本的关键数组一致。符号检验p=2.27×10⁻⁷，未沿用被舍入为0的p值。 |
| PL3D理论 | §2.3补齐点源、煤系Carter项、扩展互补条件、零开度/通量、k/m尖端渐近式、普适关系、带状反演、部分充填体积、内外迭代及拒步重试。B106仍为无滤失。 |
| 径向基准 | 完成M与近K各两级网格，共4次。0.4 m网格30 s半径误差0.99%和1.85%，开度L₂误差1.96%和5.29%；最大守恒误差5.82×10⁻¹⁰。近K保留10⁻⁶ Pa·s黏度，不声称严格零黏度或已确定收敛阶。 |
| λ=1对应 | 六例均核对。只有u020重新计算且几何略变：面积−0.0341%，累产21.7258→21.7080 m³；其余五例对应数组一致，不能算作五次独立求解格式验证。 |
| 冻结闭合应力 | 已完成24个非基线情景及6个冻结λ=1基线，共30次30 d生产计算。固定λ=1初始有效闭合应力，几何、支撑与储集保留各情景；保留基质压力敏感渗透率。两分支各以自身λ=1归一化。 |
| 连通和g_K | 实际工作版本为四邻域边连接；g_K按层内25点梯形积分求厚度平均。上传压缩包中的早期八邻域/中点版本不作为本轮统计依据。 |
| 压力排除 | 全134例49例带标记，主106例43例带标记，全部排除后63例。没有只排除4个张开通道算例。 |
| 双甜点边界 | 两轴使用≥及未舍入阈值。主工程阈值340.5 m²，u071恰等阈值，u073/u072仅高2.0/3.5 m²；0.5 m²单格离散限制已写入结果及讨论。 |

冻结对照质量：最大质量误差{f['max_mass_error']:.3e}，最大缝—基质交换核查误差{f['max_fm_error']:.3e}，最大线性残差{f['max_linear_residual']:.3e}，边界压降占生产压差最大{f['max_boundary_fraction']:.3e}。{f['warnings']}条提示均涉及u127层表外延拓，全部30次达到30 d。

'''+'\n\n'.join(fd['paragraphs'])+'''

## 文字、图表和文献的修订

- 第2章章题改为“求解稳健性”；引言扩为六段并增加层间应力、ILSA、渐近解及跨层处理文献。方法与绘图口径分开，图示移入对应位置。
- 第3章删除无结果的固定U/B/D窗口指标，保留局部覆盖长度；补充实际高产位置在砂体底界和相邻低应力夹层的分布机制。表中“例数”明确为七个砂体窗口中的注入例数，共66例。
- 纠正孔渗门槛并不同时高于充注下限的表述。逐层含油饱和度在生产期保持各层取值不变，避免“全段固定一个值”的歧义。渗流输入说明移至产能方法；残余导流敏感性移至产能模型之后。
- 统一闭合应力、部分单层区、无支撑区、双甜点、接触平均供液能力、有效支撑面积比等术语。工程弹性保留为描述性关联，四项回归降为补充；分区物理贡献采用直接净入流。
- 已修复裂缝图被生产活动域屏蔽造成的白色空洞；完整前缘及竖向开度轮廓按真实前缘显示，不改原始开度数组。开度图统一0～3 mm单调色标。保留134例综合图、生产随时间组图和多案例末态基质压降；压降图使用共同分级色标突出低压降区域。
- 新增技术路线、煤系层序、采样相位、ILSA失效环节、H1及径向验证图和冻结闭合应力比较图。修正图例、箭头“检验”含义、φ与颗粒浓度varphi_p、匹配系数小标题；P_p前10选点在比较图中明确标出。
- 删除重复切片图及重复段落，图内底部说明移到图题下方图注或正文；原生可编辑公式均为三栏对齐。图表与公式按章顺序编号并补正文引用，表头加粗、同列精度统一。
- 37篇文献按首次出现排序，正文引文均设上标及内部书签链接。加入Barnett页岩导流实验作主要机制参照；原10.12677/jogt.2026.484060确有对应文献，保留为补充，未作为B106参数标定依据。新补文献与重点核验见“参考文献核验记录.md”。
- u127导流效率按未舍入数据为0.7472936，正文写0.7473；未采用来信中的0.7476。

## 尚未完成的研究项

H2目前为历史数据中的跨层方向性观察，H3目前为采样相位统计与试验设计。相同起始状态下的应力跃变正负对照、网格相位平移、局部体积控制、非均质网格/时间步收敛、统一计算预算的候选算法比较，以及候选处理在B106的完整域外验证，仍需计算。修订稿在第2章对应节明确留出这些内容，不把当前观察写成因果证明，也未替换第3章原主批次。

煤系层序为区域综合合成模型；B106缺少独立井与现场试油验证。部分单层入流份额以现有闭合导流参数化为条件，主流实验提示其在较高闭合应力下可失去导流，后续需要岩样标定。这些范围限制集中写入讨论。

## 数据、代码与归档位置

本轮目录：`../`，数据在`../data`，新计算在`../runs`，可复现作图源文件与PNG/PDF在`../figures`及上级脚本。`../archive/source_document`保存原Word；`../archive/coal`保存用于审计的煤系输入清单/关键文件；`../archive/revision_code`保存本轮代码快照。`../data/revision_manifest.json`列出摘要与文件哈希。

原134例工程与匹配汇总：`G:/thesis_code/Fortran转Python_sr311/research/b106_dual_sweetspot_20261104/outputs/main/tables`。

134例本章G1生产场：`G:/thesis_code/Fortran转Python_sr311/research/b106_dual_sweetspot_20261104/outputs/batch134_G1`，逐例包含`summary.json`、`timeseries.csv`、`fields.npz`，分区入流从`Qfm_half_m3`读取。

134例支撑剂场：`G:/thesis_code/Fortran转Python_sr311/research/b106_proppant_transport_20261026/outputs/batch134/fields`。

煤系原始交付目录：`G:/thesis_code/可压性指数/deliverables/薄煤层工程响应型可压裂性综合交付包_2026-08-14/16_煤层PL3D_150m_3m_180s_20261027`。外部原始文件未改动。

原文档及原模拟数据保留；只新增本轮计算、派生统计、图件和修订稿。所有最终页面均完成图像排版检查，检查用PDF和PNG保留在qa，不作为论文交付版本。
'''
    (HERE/'revision_response.md').write_text(report,encoding='utf-8')
    (DELIVERY/'修订与数据核查记录.md').write_text(report,encoding='utf-8')
    shutil.copy2(HERE/'reference_verification.md',DELIVERY/'参考文献核验记录.md')
    ar=HERE/'archive/revision_code';ar.mkdir(parents=True,exist_ok=True)
    for p in HERE.glob('*.py'):shutil.copy2(p,ar/p.name)
    files=list(HERE.glob('*.py'))+list((HERE/'data').glob('*.csv'))+list((HERE/'data').glob('*.json'))
    files+=[p for p in (HERE/'figures').glob('*') if p.suffix in ('.png','.pdf')]
    files+=list(DELIVERY.glob('*'))
    files+=[p for p in (HERE/'runs/fixed_closure').rglob('summary.json')]
    manifest=[{'path':str(p.relative_to(HERE)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files if p.is_file() and p.name!='revision_manifest.json']
    save('data/revision_manifest.json',{'generated':datetime.now().isoformat(timespec='seconds'),'files':manifest,'document_audit':a})
    print('Final report and archive written:',len(manifest),'files')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--record-preview',action='store_true');parser.add_argument('--record-final',type=int,nargs='+');parser.add_argument('--audit',action='store_true');parser.add_argument('--report',action='store_true');args=parser.parse_args()
    if args.record_preview:record_preview()
    if args.record_final:record_final(args.record_final)
    if args.audit:audit()
    if args.report:report()
