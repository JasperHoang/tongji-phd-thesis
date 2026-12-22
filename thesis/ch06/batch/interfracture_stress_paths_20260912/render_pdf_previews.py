"""Render the delivered vector PDF itself for final visual inspection."""
from pathlib import Path
import json
import pypdfium2 as pdfium
from pypdf import PdfReader

R = Path(__file__).resolve().parent
source = R / 'interfracture_stress_figures.pdf'
out = R / 'pdf_previews'
out.mkdir(exist_ok=True)
reader = PdfReader(source)
assert len(reader.pages) == 12
doc = pdfium.PdfDocument(source)
pages = []
for i in range(len(doc)):
    page = doc[i]
    bitmap = page.render(scale=1.45)
    path = out / f'page_{i+1:02d}.png'
    bitmap.to_pil().save(path)
    text = reader.pages[i].extract_text()
    assert len(text) > 150
    fonts = reader.pages[i]['/Resources']['/Font'].get_object()
    pages.append(dict(page=i+1,path=str(path),text_characters=len(text),font_count=len(fonts)))
    bitmap.close(); page.close()
doc.close()
(R/'pdf_verification.json').write_text(json.dumps(dict(page_count=12,pages=pages,rendered_all_pages=True),indent=2),encoding='utf-8')
print(json.dumps({'pages':12, 'preview_directory':str(out)}))
