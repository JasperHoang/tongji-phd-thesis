"""Verify this public package; no remote calls and no simulation runs."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,re,sys,zipfile
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote,urlsplit
import markdown

ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def public_files():
    return sorted(f for f in ROOT.rglob('*') if f.is_file() and not any(s in {'.git','.mplconfig','__pycache__','recomputed'} for s in f.relative_to(ROOT).parts))

class Links(HTMLParser):
    def __init__(self):super().__init__();self.values=[]
    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        self.values.extend(d[k] for k in ['href','src'] if k in d)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seal',action='store_true');args=ap.parse_args()
    report=ROOT/'verification/report.json';report.parent.mkdir(exist_ok=True)
    if args.seal and not report.exists():report.write_text('{}',encoding='utf-8')
    sources=json.loads((ROOT/'provenance/copied_sources.json').read_text('utf-8'))
    changed=[];gz_count=0
    for i,r in enumerate(sources):
        p=ROOT/r['path']
        if not p.is_file() or digest(p)!=r['archive_sha256']:changed.append(r['path'])
        if r['transform']=='gzip lossless':
            h=hashlib.sha256()
            with gzip.open(p,'rb') as z:
                for b in iter(lambda:z.read(2**20),b''):h.update(b)
            assert h.hexdigest()==r['source_sha256'],p
            gz_count+=1
        if i and i%4000==0:print('Source records checked',i,flush=True)
    assert not changed,changed[:20]
    files=public_files();max_file=max(f.stat().st_size for f in files)
    assert max_file<100*2**20
    patterns=[re.compile(x) for x in [r'gh[pousr]_[A-Za-z0-9]{30,}',r'github_pat_[A-Za-z0-9_]{40,}',r'sk-(?:proj-)?[A-Za-z0-9_-]{32,}',r'AKIA[0-9A-Z]{16}',r'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----']]
    sensitive=[];scanned=0
    for f in files:
        texts=[]
        if f.name.lower() in {'.env','hosts.yml','id_rsa','id_ed25519','credentials'}:sensitive.append(f.relative_to(ROOT).as_posix())
        if f.suffix.lower() in {'.py','.json','.jsonl','.yaml','.yml','.md','.html','.csv','.txt','.log','.ps1','.js'}:
            texts=[f.read_text('utf-8-sig',errors='replace')]
        elif f.suffix.lower()=='.docx':
            with zipfile.ZipFile(f) as z:texts=[z.read(n).decode('utf-8',errors='replace') for n in z.namelist() if n.endswith('.xml')]
        if texts:
            scanned+=1
            if any(p.search(t) for p in patterns for t in texts):sensitive.append(f.relative_to(ROOT).as_posix())
    assert not sensitive,{'potential_credential_files':sensitive}
    docs=[ROOT/'README.md',ROOT/'RIGHTS_AND_SOURCES.md',*sorted((ROOT/'docs').glob('*.md')),*sorted((ROOT/'atlas').glob('*.md')),
          *ROOT.glob('*.html'),*sorted((ROOT/'docs').glob('*.html')),*sorted((ROOT/'atlas').glob('*.html')),
          *sorted((ROOT/'chapters/chapter2_evidence').glob('*.md')),ROOT/'chapters/chapter3_history/README_从这里开始.md']
    missing=[];count=0
    for f in docs:
        content=f.read_text('utf-8-sig')
        if f.suffix=='.md':content=markdown.markdown(content,extensions=['tables','fenced_code'])
        parser=Links();parser.feed(content)
        for link in parser.values:
            u=urlsplit(link)
            if u.path and not u.scheme and not u.netloc:
                target=(f.parent/unquote(u.path)).resolve();count+=1
                if not target.exists() or not target.is_relative_to(ROOT):missing.append([str(f.relative_to(ROOT)),link])
    assert not missing,missing[:30]
    cases=json.loads((ROOT/'atlas/tables/case_data.json').read_text('utf-8'))
    embedded=json.loads((ROOT/'atlas/atlas_data.js').read_text('utf-8').removeprefix('window.ATLAS = ').strip().removesuffix(';').replace('<\\/','</'))
    assert len(cases)==len({c['case_id'] for c in cases})==134 and cases==embedded
    images=0
    for c in cases:
        assert c['time_s']==120 and c['rate_m3_s']==.025
        for group in c['images'].values():
            for link in group.values():
                q=(ROOT/'atlas'/link).resolve();assert q.is_relative_to(ROOT) and q.is_file();images+=1
        for key in ['hydraulic_acceptance_path','hydraulic_directory','transport_directory','production_directory']:
            q=(ROOT/'atlas'/c[key]).resolve();assert q.is_relative_to(ROOT) and q.exists()
    pred=json.loads((ROOT/'verification/published_analysis.json').read_text('utf-8'))
    assert pred['passed'] and pred['cases']==134 and pred['production_summaries_cross_checked']==268
    with (ROOT/'atlas/tables/262个水力运行分支.csv').open(encoding='utf-8-sig',newline='') as f:assert len(list(csv.DictReader(f)))==262
    manifest=ROOT/'provenance/files_sha256.json'
    if manifest.exists() and not args.seal:
        for r in json.loads(manifest.read_text('utf-8'))['files']:assert digest(ROOT/r['path'])==r['sha256'],r['path']
    result={'passed':True,'snapshot_date':'2026-11-18','copied_source_records':len(sources),'lossless_gzip_logs_verified':gz_count,
            'public_files_before_seal':len(files),'maximum_file_bytes':max_file,'navigation_documents_checked':len(docs),
            'navigation_local_links_checked':count,'case_image_paths_checked':images,'cases':134,'production_summaries_checked':268,
            'text_and_docx_files_scanned_for_credentials':scanned,'credential_pattern_findings':0,
            'browser_interaction_tested':False,'scope':'Public package identity, saved scientific fields, relative links, and credential-pattern scan; not new convergence or field validation'}
    output=report if args.seal else ROOT/'verification/recomputed/bundle_checks.json';output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.seal:
        allfiles=[f for f in public_files() if f!=manifest]
        manifest.write_text(json.dumps({'scope':'Published snapshot excluding this manifest, Git internals, and user recomputations','files':[{'path':f.relative_to(ROOT).as_posix(),'bytes':f.stat().st_size,'sha256':digest(f)} for f in allfiles]},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
