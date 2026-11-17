"""Render the public research guide; equations remain available in GitHub Markdown/PDF."""
from pathlib import Path
import html,markdown,re,os
ROOT=Path(__file__).resolve().parents[1]
def main():
    sources=[ROOT/'README.md',ROOT/'RIGHTS_AND_SOURCES.md',*sorted((ROOT/'docs').glob('*.md'))]
    for src in sources:
        dest=ROOT/'index.html' if src.name=='README.md' else src.with_suffix('.html')
        body=markdown.markdown(src.read_text('utf-8'),extensions=['tables','fenced_code','toc'])
        prefix='../' if src.parent.name=='docs' else ''
        for path in sources:
            relative=os.path.relpath(path,src.parent).replace('\\','/')
            target=ROOT/'index.html' if path.name=='README.md' else path.with_suffix('.html')
            body=body.replace('href="'+relative+'"','href="'+os.path.relpath(target,src.parent).replace('\\','/')+'"')
        nav=f'<nav><a href="{prefix}index.html">资料包导航</a><a href="{prefix}atlas/index.html">134位置图鉴</a><a href="https://github.com/JasperHoang/b106-ch2-ch3-research">GitHub仓库</a></nav>'
        dest.write_text('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(src.stem)+'</title><link rel="stylesheet" href="'+prefix+'atlas/atlas.css"></head><body>'+nav+'<article class="doc">'+body+'</article></body></html>',encoding='utf-8')
    print('Research guide HTML pages generated.')
if __name__=='__main__':main()
