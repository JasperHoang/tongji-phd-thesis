from pathlib import Path
import argparse,json
import pypdfium2 as pdfium
from PIL import Image,ImageOps,ImageDraw
ap=argparse.ArgumentParser();ap.add_argument('pdf',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
a.out.mkdir(parents=True,exist_ok=True);doc=pdfium.PdfDocument(str(a.pdf));rows=[];thumbs=[]
for i,page in enumerate(doc):
    pix=page.render(scale=1.5);p=a.out/f'page_{i+1:03d}.png';pix.to_pil().save(p)
    im=Image.open(p).convert('RGB');im.thumbnail((590,830))
    canvas=Image.new('RGB',(610,870),'#ddd');canvas.paste(im,((610-im.width)//2,25));ImageDraw.Draw(canvas).text((10,850),f'Page {i+1}',fill='black');thumbs.append(canvas)
    width,height=page.get_size()
    rows.append({'page':i+1,'width':width,'height':height,'text':page.get_textpage().get_text_range()})
for start in range(0,len(thumbs),6):
    sheet=Image.new('RGB',(1830,1740),'#ddd')
    for offset,im in enumerate(thumbs[start:start+6]):sheet.paste(im,((offset%3)*610,(offset//3)*870))
    sheet.save(a.out/f'contact_{start+1:03d}_{min(start+6,len(thumbs)):03d}.jpg',quality=90)
(a.out/'pages.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'pages':len(doc),'contact_sheets':(len(doc)+5)//6,'out':str(a.out)},ensure_ascii=False))
