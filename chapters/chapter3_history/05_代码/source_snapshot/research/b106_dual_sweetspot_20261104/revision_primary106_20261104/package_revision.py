"""Package the audited revision and chapter outline; never execute simulators."""
from pathlib import Path
from datetime import datetime, timezone
import csv, hashlib, json, zipfile
from docx import Document
import pypdfium2 as pdfium

R=Path(__file__).resolve().parent
B=R.parent
RESEARCH=B.parent
O=RESEARCH/'b106_chapters23_outline_20261105'
D=R/'delivery'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

word=D/'第2章_双甜点匹配_106例主样本与直接入流修订_20261104.docx'
audit=json.loads((R/'evidence/document_audit.json').read_text('utf-8'))
assert audit['sha256']==sha(word)
assert audit['figures']==list(range(1,33))
assert audit['tables']==list(range(1,14))
assert len(audit['equations'])==34 and all(e['columns']==3 for e in audit['equations'])
for key in ['figures_missing_body_reference','tables_missing_body_reference',
            'equations_missing_explicit_reference','plain_citations','broken_links','not_superscript']:
    assert not audit[key], (key,audit[key])
assert not any(audit['unbold_table_headers'])
assert audit['first_citation_sequence']==list(range(1,25))
assert audit['exact_user_figure_2_6']
pdf=R/'qa/chapter2.pdf'
with pdfium.PdfDocument(pdf) as docpdf:
    assert len(docpdf)==58
pagefiles=[R/'qa/final_pages'/f'page_{i:03d}.png' for i in range(1,59)]
assert all(p.is_file() for p in pagefiles)
dump(R/'evidence/final_visual_review.json',{
    'date_utc':datetime.now(timezone.utc).isoformat(),
    'docx_sha256':sha(word),'pdf_sha256':sha(pdf),'page_count':58,
    'manual_visual_review':'All 58 full-page PNGs were individually displayed and reviewed in the active session.',
    'checks':['Formula numbers including closing parentheses remain on one line',
              'Figure 2.6 is the exact user-supplied image',
              'Figure 2.29 and its note remain on the same page',
              'Table 2.10 contains all ten rows on page 38',
              'Pp workflow, Pp top-ten bands, direct-inflow plot and pressure panels are current',
              'No observed clipped text, overlapping equations or detached figure notes'],
    'layout_notes':'Intentional whitespace precedes some whole-page figures and landscape sections; references start on a new page.',
    'pages':[{'page':i,'file':str(p.relative_to(R)),'sha256':sha(p)} for i,p in enumerate(pagefiles,1)]
})

original=Path('C:/Users/CJHoang/Downloads/博士论文第2–3章撰写大纲方案_v2.md')
archived=O/'archive/博士论文第2–3章撰写大纲方案_v2_原件.md'
assert sha(original)==sha(archived)
for name,headings in [('第2章_正文写作骨架.md',range(1,10)),('第3章_正文写作骨架.md',range(1,11))]:
    text=(O/name).read_text('utf-8')
    chapter=2 if name.startswith('第2') else 3
    for n in headings:assert f'## {chapter}.{n} ' in text
dump(O/'来源与交付记录.json',{
    'date':'2026-11-05','source_path':str(original),'source_sha256':sha(original),
    'archive_sha256':sha(archived),'revised_content_word':str(word),'word_sha256':sha(word),
    'scope':'Framework, migration index and writing process only; incomplete method results remain pending; no new simulations.',
    'files':[{'name':p.name,'sha256':sha(p)} for p in sorted(O.glob('*.md'))]
})

# Extract every final embedded figure verbatim and find matching plotted sources.
sources={}
for folder in [B/'outputs/main/figs',R/'figures',R/'archive']:
    for p in folder.glob('*.png'):
        if 'preview' not in p.name:sources[sha(p)]=p
with (B/'delivery/图件索引.csv').open(encoding='utf-8-sig',newline='') as f:
    old_by_sha={r['image_sha256']:r['source_file'] for r in csv.DictReader(f)}
images=D/'论文图件'
images.mkdir(exist_ok=True)
doc=Document(word)
rows=[]
import re
for p in doc.paragraphs:
    m=re.match(r'^图2\.(\d+)\s',p.text)
    if not m:continue
    n=p._p.getprevious()
    for _ in range(8):
        rids=n.xpath('.//a:blip/@r:embed')
        if rids:break
        n=n.getprevious()
        assert n is not None
    assert len(rids)==1
    part=doc.part.related_parts[rids[0]]
    blob=part.blob
    digest=hashlib.sha256(blob).hexdigest()
    target=images/f'图2.{int(m[1]):02d}.png'
    target.write_bytes(blob)
    source=sources.get(digest)
    origin=str(source) if source else old_by_sha.get(digest,f'{word}#{part.partname}')
    rows.append({'number':int(m[1]),'caption':p.text,'export_file':str(target.relative_to(D)),
                 'source':origin,'sha256':digest,'bytes':len(blob)})
assert [r['number'] for r in rows]==list(range(1,33))
with (D/'图件索引_修订32图.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

entries={}
def include(path):
    path=Path(path)
    if path.is_file():entries[path.relative_to(RESEARCH).as_posix()]=path
def tree(folder):
    for p in folder.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and 'preview' not in p.name:
            include(p)
for p in R.iterdir():
    if p.suffix in {'.py','.md'}:include(p)
for folder in [R/'figures',R/'tables',R/'evidence',O]:tree(folder)
for p in D.rglob('*'):
    if p.is_file() and p.suffix in {'.docx','.md','.csv','.png'}:include(p)
for p in [R/'archive/图2.6_用户提供_闭合应力扰动背景.png',
          B/'task_env.py',B/'analyze_extensions.py',B/'make_production_figures.py',
          B/'extra_engineering_figures.py',B/'make_extension_figures.py',
          B/'关键参考资料与使用边界.md',B/'export_word_pdf.ps1',B/'render_pdf_qa.py']:
    include(p)
tree(B/'working_scripts')
tree(B/'outputs/main/tables')
for name in ['final_calculation_audit.json','main134_pressure_locations.csv',
             'main134_pressure_locations.json','historical_front_variants.json',
             'contrast_stress_scaling_audit.json','contrast_baseline_input_equivalence.json',
             'acceleration_scope.md','acceleration_equivalence.json','shifted_equivalence.json',
             'geo_shift_decision.json','latest_chapter.json']:
    include(B/'evidence'/name)
# Preserve the used vector sources when they are available; all raster figures are above.
for row in rows:
    p=sources.get(row['sha256'])
    if p:
        for suffix in ['.pdf','.svg']:
            include(p.with_suffix(suffix))

manifest=D/'增量包文件清单.json'
dump(manifest,{'scope':'Revision plus outlines; original numerical arrays remain in the unchanged full archive.',
               'file_count_before_manifest':len(entries),
               'files':[{'path':name,'bytes':p.stat().st_size,'sha256':sha(p)} for name,p in sorted(entries.items())]})
include(manifest)
zip_path=D/'B106_第二章修订与两章写作框架_20261105_增量包.zip'
with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for name,p in sorted(entries.items()):z.write(p,name)
with zipfile.ZipFile(zip_path) as z:
    assert len(z.namelist())==len(entries)
    assert z.testzip() is None
    assert len(z.namelist())==len(set(z.namelist()))
    unsafe=[n for n in z.namelist() if n.startswith('/') or '..' in Path(n).parts]
    assert not unsafe
result={'path':str(zip_path),'bytes':zip_path.stat().st_size,'entries':len(entries),
        'sha256':sha(zip_path),'crc_pass':True,'docx_sha256':sha(word),'pages':58,
        'figures':32,'tables':13,'equations':34,'source_outline_archive_identical':True}
dump(D/'增量包校验.json',result)
print(json.dumps(result,ensure_ascii=False,indent=2))
