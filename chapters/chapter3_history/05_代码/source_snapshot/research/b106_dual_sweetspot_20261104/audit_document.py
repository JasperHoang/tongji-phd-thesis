"""Check caption numbering, references and editable math in the final Word."""
from pathlib import Path
import json,re,zipfile,hashlib,csv
from lxml import etree
ROOT=Path(__file__).resolve().parent
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'm':'http://schemas.openxmlformats.org/officeDocument/2006/math',
    'a':'http://schemas.openxmlformats.org/drawingml/2006/main',
    'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}

def main():
    build=json.loads((ROOT/'evidence/document_build.json').read_text('utf-8'));path=Path(build['output'])
    source_images={}
    for image_path in sorted((ROOT/'outputs/main/figs').glob('*.png')):
        source_images[hashlib.sha256(image_path.read_bytes()).hexdigest()]=str(image_path.relative_to(ROOT))
    source_doc=Path(build['source'])
    with zipfile.ZipFile(source_doc) as source_zip:
        for name in source_zip.namelist():
            if name.startswith('word/media/'):
                digest=hashlib.sha256(source_zip.read(name)).hexdigest()
                source_images.setdefault(digest,str(source_doc.relative_to(ROOT))+'#'+name)
    with zipfile.ZipFile(path) as z:
        root=etree.fromstring(z.read('word/document.xml'))
        rels=etree.fromstring(z.read('word/_rels/document.xml.rels'))
        target={r.get('Id'):r.get('Target') for r in rels}
        body=root.find('w:body',NS);texts=[''.join(n.xpath('.//w:t/text()',namespaces=NS)) for n in body]
        figures=[];tables=[];equations=[]
        for i,(node,text) in enumerate(zip(body,texts)):
            if node.tag.endswith('}p'):
                m=re.match(r'^图\s*2[.．](\d+)\s+',text)
                if m:
                    prior=body[i-1] if i else None
                    imageids=prior.xpath('.//a:blip/@r:embed',namespaces=NS) if prior is not None else []
                    assert imageids,('Caption without immediately preceding image',text)
                    digests=[hashlib.sha256(z.read('word/'+target[k])).hexdigest() for k in imageids]
                    assert all(v in source_images for v in digests),('Untraced figure source',text)
                    figures.append({'number':int(m[1]),'caption':text,'docx_media':';'.join(target[k] for k in imageids),
                                    'source_file':';'.join(source_images[v] for v in digests),
                                    'image_sha256':';'.join(digests)})
                m=re.match(r'^表\s*2[.．](\d+)\s+',text)
                if m:tables.append(int(m[1]))
            style=node.xpath('./w:pPr/w:pStyle/@w:val|./w:tblPr/w:tblStyle/@w:val',namespaces=NS)
            if any(v in ['公式','论文公式表'] for v in style):
                m=re.search(r'（2\.(\d+)）\s*$',text)
                if m:equations.append(int(m[1]))
        figure_numbers=[v['number'] for v in figures]
        assert figure_numbers==list(range(1,34)),figure_numbers
        assert tables==list(range(1,14)),tables
        assert equations==list(range(1,len(equations)+1)),equations
        plain='\n'.join(texts)
        for kind,valid in [('图',figure_numbers),('表',tables)]:
            mentions={int(x) for x in re.findall(kind+r'\s*2[.．](\d+)',plain)}
            assert mentions<=set(valid),(kind,mentions-set(valid))
        assert not re.search(r'【待|示例数据|TODO',plain)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==build['output_sha256']
    with (ROOT/'delivery/图件索引.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['number','caption','docx_media','source_file','image_sha256']);writer.writeheader();writer.writerows(figures)
    audit={'passed':True,'docx_sha256':build['output_sha256'],'figures':len(figures),'numbered_tables':len(tables),
           'display_equations':len(equations),'native_math_nodes':len(root.xpath('.//m:oMath',namespaces=NS)),
           'scope':'Structural checks only; visual page review is separate.'}
    (ROOT/'evidence/document_structure_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False))
if __name__=='__main__':main()
