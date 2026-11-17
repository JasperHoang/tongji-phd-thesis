"""Build and render only after all numerical stages complete; never auto-claim visual QA."""
from pathlib import Path
import sys,json,time,subprocess,os,psutil,datetime
ROOT=Path(__file__).resolve().parent
BUNDLED=Path('C:/Users/CJHoang/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe')
STATE=ROOT/'outputs/postprocess';DEST=ROOT/'delivery/第2章_工程甜点与地质甜点匹配_完整计算修订稿_20261104.docx'

def main():
    for p in psutil.process_iter(['pid','name','cmdline']):
        if p.pid!=os.getpid() and 'python' in (p.info['name'] or '').lower() and any(Path(v).name==Path(__file__).name for v in p.info['cmdline'] or []):
            raise RuntimeError('Finalizer already running')
    if (STATE/'finalize.json').exists():raise RuntimeError('Final artifacts already built; review rather than overwrite')
    while True:
        p=STATE/'status.json'
        if p.exists() and json.loads(p.read_text('utf-8')).get('final_document_may_be_built'):break
        time.sleep(30)
    commands=[
        [sys.executable,'-X','utf8',str(ROOT/'audit_complete_results.py')],
        [str(BUNDLED),'-X','utf8',str(ROOT/'manuscript_builder.py')],
        [str(BUNDLED),'-X','utf8',str(ROOT/'audit_document.py')],
        ['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'export_word_pdf.ps1'),
         '-InputDocx',str(DEST),'-OutputPdf',str(DEST.with_suffix('.pdf'))],
        [str(BUNDLED),'-X','utf8',str(ROOT/'render_pdf_qa.py'),str(DEST.with_suffix('.pdf')),'--out',str(ROOT/'outputs/qa/final_pages')]
    ]
    with (STATE/'finalize.log').open('w',encoding='utf-8') as log:
        for cmd in commands:
            result=subprocess.run(cmd,cwd=ROOT.parents[1],stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                failure={'command':cmd,'returncode':result.returncode}
                (STATE/'finalize.failure.json').write_text(json.dumps(failure,ensure_ascii=False,indent=2),encoding='utf-8')
                raise RuntimeError(failure)
    status={'created':datetime.datetime.now().isoformat(),'docx':str(DEST),'pdf':str(DEST.with_suffix('.pdf')),
            'rendered_for_review':True,'visual_review_complete':False,'packaged':False}
    (STATE/'finalize.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(status,ensure_ascii=False))
if __name__=='__main__':main()
