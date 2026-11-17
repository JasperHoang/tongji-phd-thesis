"""Package the finished chapter, figures, source tables and reproducibility archive."""
from pathlib import Path
import json,hashlib,zipfile,datetime
ROOT=Path(__file__).resolve().parent;DEL=ROOT/'delivery'

def sha256_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    audit=json.loads((ROOT/'evidence/final_calculation_audit.json').read_text('utf-8'))
    build=json.loads((ROOT/'evidence/document_build.json').read_text('utf-8'))
    qa=json.loads((ROOT/'evidence/final_visual_review.json').read_text('utf-8'))
    assert audit['all_complete'] and build['all_required_jobs_complete'] and qa['all_pages_reviewed']
    doc=Path(build['output']);pdf=doc.with_suffix('.pdf')
    assert doc.is_file() and pdf.is_file()
    assert sha256_file(doc)==build['output_sha256']
    assert qa['docx_sha256']==build['output_sha256'], 'Visual review must match the delivered Word version'
    assert qa['pdf_sha256']==sha256_file(pdf), 'Visual review must match the delivered PDF version'
    from write_delivery_note import main as write_delivery_note
    write_delivery_note()
    include=[]
    for top in ['archive','working_scripts','outputs','evidence']:
        for p in (ROOT/top).rglob('*'):
            if not p.is_file() or '__pycache__' in p.parts:continue
            rel=p.relative_to(ROOT)
            if p.suffix in {'.pyc','.nbi','.nbc','.tmp'} or 'qa' in rel.parts:continue
            include.append(p)
    include += [p for p in ROOT.iterdir() if p.is_file() and p.suffix in {'.py','.ps1','.json','.md'}]
    include += [doc,pdf,DEL/'图件索引.csv']
    include=sorted(set(include))
    records=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,
              'sha256':sha256_file(p)} for p in include]
    manifest=DEL/'成果包文件校验.json'
    manifest.write_text(json.dumps({'created':datetime.datetime.now().isoformat(timespec='seconds'),
                         'files':records,'file_count':len(records),'bytes':sum(r['bytes'] for r in records),
                         'scope':'Original inputs and attempts are preserved; formal completed results are identified in navigation and audits.'},ensure_ascii=False,indent=2),encoding='utf-8')
    dest=DEL/'B106_第二章_双甜点完整成果_20261104.zip'
    if dest.exists():raise FileExistsError('A finished delivery archive already exists; retain it before rebuilding.')
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
        for p in [*include,manifest]:z.write(p,Path('B106_第二章_双甜点成果')/p.relative_to(ROOT))
    with zipfile.ZipFile(dest) as z:
        bad=z.testzip()
        if bad:raise ValueError('Archive CRC failed: '+bad)
        assert len(z.infolist())==len(include)+1
    result={'archive':str(dest),'bytes':dest.stat().st_size,'sha256':sha256_file(dest),
            'files':len(include)+1,'crc_check':'passed'}
    (DEL/'压缩包校验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
