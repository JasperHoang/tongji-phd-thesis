from pathlib import Path
import json,re,hashlib
from docx import Document
from docx.oxml.ns import qn
from lxml import etree
R=Path(__file__).resolve().parent
p=next((R/'delivery').glob('*.docx'));d=Document(p);body=d._element.body
def txt(n):return ''.join(n.xpath('.//w:t/text()|.//m:t/text()'))
nodes=list(body);texts=[txt(n) for n in nodes];alltext='\n'.join(texts)
(R/'evidence/full_text_with_math.txt').write_text(alltext,encoding='utf-8')
captions={'fig':[],'table':[]};mentions={'fig':set(),'table':set()};eqs=[];eqrefs=set();plaincites=[]
headbold=[];notes=[];refs=False;citation_sequence=[]
for n,t in zip(nodes,texts):
    if t=='参考文献':refs=True
    if refs:continue
    style=n.xpath('./w:pPr/w:pStyle/@w:val')
    for kind,label in [('fig','图'),('table','表')]:
        match=re.match(r'^'+label+r'2\.(\d+)\s',t)
        if match:
            captions[kind].append(int(match[1]))
            if kind=='fig':
                nxt=n.getnext();notes.append({'figure':int(match[1]),'following_style':nxt.xpath('./w:pPr/w:pStyle/@w:val'),'note':txt(nxt)})
        elif style not in [['图注'],['图例'],['表例']]:
            mentions[kind].update(int(x) for x in re.findall(label+r'2\.(\d+)',t))
    if n.tag==qn('w:tbl') and n.xpath('./w:tblPr/w:tblStyle[@w:val="论文公式表"]'):
        m=re.search(r'（2\.(\d+)）$',t);assert m
        eqs.append({'n':int(m[1]),'columns':len(n.xpath('./w:tr[1]/w:tc')),'math_count':len(n.xpath('.//m:oMath'))})
    else:eqrefs.update(int(x) for x in re.findall(r'式（2\.(\d+)）',t))
    for pp in ([n] if n.tag==qn('w:p') else n.xpath('.//w:p')):
        # Strip all citation hyperlinks and check for any remaining plain citations.
        cp=etree.fromstring(etree.tostring(pp))
        for a in cp.xpath('.//w:hyperlink',namespaces=cp.nsmap):a.getparent().remove(a)
        s=''.join(cp.xpath('.//w:t/text()',namespaces=cp.nsmap))
        if re.search(r'\[\d+\]',s):plaincites.append(s)
        for h in pp.xpath('.//w:hyperlink'):
            num=re.search(r'\[(\d+)\]',txt(h))
            if num and int(num[1]) not in citation_sequence:citation_sequence.append(int(num[1]))
for tab in d.tables:
    if tab._tbl.xpath('./w:tblPr/w:tblStyle[@w:val="论文公式表"]'):continue
    unbold=[r.text for c in tab.rows[0].cells for p in c.paragraphs for r in p.runs if r.text.strip() and r.bold is not True]
    headbold.append(unbold)
links=body.xpath('.//w:hyperlink[starts-with(@w:anchor,"Ch2Ref")]');bookmarks=body.xpath('.//w:bookmarkStart[starts-with(@w:name,"Ch2Ref")]')
linked=set(x.get(qn('w:anchor')) for x in links);bookmarked=set(x.get(qn('w:name')) for x in bookmarks)
badlinks=[txt(x) for x in links if not x.xpath('.//w:vertAlign[@w:val="superscript"]')]
img6=None
for p0 in d.paragraphs:
    if p0.text.startswith('图2.6 '):
        rid=p0._p.getprevious().xpath('.//a:blip/@r:embed')[0]
        img6=hashlib.sha256(d.part.related_parts[rid].blob).hexdigest()
before=Document(R/'archive/修订前_60页版本.docx');oldtext=''.join(txt(n) for n in before._element.body)
summary={
 'figures':captions['fig'],'tables':captions['table'],'inline_shapes':len(d.inline_shapes),
 'figures_missing_body_reference':sorted(set(captions['fig'])-mentions['fig']),
 'tables_missing_body_reference':sorted(set(captions['table'])-mentions['table']),
 'equations':eqs,'equations_missing_explicit_reference':sorted(set(x['n'] for x in eqs)-eqrefs),
 'plain_citations':plaincites,'first_citation_sequence':citation_sequence,
 'citation_hyperlinks':len(links),'reference_bookmarks':len(bookmarks),'broken_links':sorted(linked-bookmarked),'not_superscript':badlinks,
 'unbold_table_headers':headbold,'figure_notes':notes,
 'exact_user_figure_2_6':img6==hashlib.sha256((R/'archive/图2.6_用户提供_闭合应力扰动背景.png').read_bytes()).hexdigest(),
 'negative_phrase_counts':{term:{'before':oldtext.count(term),'after':alltext.count(term)} for term in ['不能','并非','不代表','不等于','不将','不把']},
 'process_terms':{term:alltext.count(term) for term in ['早期图像','附件方案','指纹','复用证明','归档','显式距离修正分支','本次修订']},
 'terminology_errors':{term:alltext.count(term) for term in ['法向应力','产能网格面积','下T形','上T形','固定含油饱和度','ηp','N̂']},
 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()
}
(R/'evidence/document_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k not in ['figure_notes','equations','unbold_table_headers']},ensure_ascii=False,indent=2))
