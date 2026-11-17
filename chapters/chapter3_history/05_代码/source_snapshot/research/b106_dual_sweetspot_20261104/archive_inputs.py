from pathlib import Path
import shutil, hashlib, zipfile, json
from lxml import etree

ROOT = Path(__file__).resolve().parent
SRC = Path('C:/Users/CJHoang/Downloads')
names = ['第2章_修改稿_20261103 (1).docx', 'dss_scripts.zip',
         '第2章_双甜点重构方案与模拟作图计划.md', 'b106_ch2_tools (1).zip',
         'B106第二章：代码系统审核与后续建议.docx']
archive = ROOT / 'archive'
archive.mkdir(exist_ok=True)
(ROOT / 'evidence').mkdir(exist_ok=True)
(ROOT / 'outputs').mkdir(exist_ok=True)
manifest = []
ns = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
      'm':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
for name in names:
    src, dst = SRC/name, archive/name
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    if dst.exists():
        assert hashlib.sha256(dst.read_bytes()).hexdigest() == sha
    else:
        shutil.copy2(src, dst)
    manifest.append({'source': str(src), 'archive': str(dst), 'bytes': dst.stat().st_size, 'sha256':sha})
    if src.suffix == '.zip':
        target = (archive / 'extracted' / src.stem).resolve()
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src) as z:
            for member in z.infolist():
                output = (target/member.filename).resolve()
                if not output.is_relative_to(target):
                    raise ValueError('Unsafe ZIP member: ' + member.filename)
            z.extractall(target)
        work = ROOT / 'working_scripts' / ('dss_scripts' if name == 'dss_scripts.zip' else 'b106_ch2_tools')
        original = target / work.name
        if not work.exists():
            shutil.copytree(original, work)
    elif src.suffix == '.docx':
        with zipfile.ZipFile(src) as z:
            xml = etree.fromstring(z.read('word/document.xml'))
            rows=[]
            for i, el in enumerate(xml.find('w:body', ns)):
                text = ''.join(el.xpath('.//w:t/text() | .//m:t/text()', namespaces=ns))
                rows.append({'index':i, 'kind':etree.QName(el).localname,'text':text,
                             'drawings':len(el.findall('.//w:drawing', ns)),
                             'equations':len(el.findall('.//m:oMath', ns))})
            stem = 'latest_chapter' if name.startswith('第2章_修改') else 'advisory_audit'
            (ROOT/'evidence'/f'{stem}.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
            (ROOT/'evidence'/f'{stem}.txt').write_text('\n'.join(f"[{r['index']:03d}] {r['text']}" for r in rows), encoding='utf-8')
(archive/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(manifest, ensure_ascii=False, indent=2))
