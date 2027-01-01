"""Refresh the cited Better BibLaTeX records from local Zotero. No library writes."""
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIB = ROOT / 'bib' / 'references.bib'
KEYS = ROOT / 'bib' / 'zotero-keys.json'
LOCAL = 'http://127.0.0.1:23119/better-bibtex/json-rpc'

def request(method, params):
    body = json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params}).encode()
    query = urllib.request.Request(LOCAL, data=body, headers={'Content-Type': 'application/json'})
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with direct.open(query, timeout=90) as resp:
        result = json.load(resp)
    if 'error' in result:
        raise ValueError(result['error'])
    return result['result']

def render(raw, order):
    # Better BibLaTeX emits each field beginning with two spaces on a new line.
    blocks = {}
    for item in re.split(r'(?m)(?=^@)', raw.strip()):
        header = re.match(r'@(\w+)\{([^,\n]+),', item)
        if not header:
            if item.strip():
                raise ValueError('Unrecognized Better BibLaTeX header')
            continue
        key = header.group(2)
        if key in blocks: raise ValueError('Duplicate citation key '+key)
        fields = {m[1]:m[2].strip().rstrip(',') for m in re.finditer(r'(?ms)^  ([a-zA-Z][\w-]*) = (.*?)(?=^  [a-zA-Z][\w-]* = |^\}\s*$)',item)}
        if not fields.get('title') or not fields.get('author'):
            raise ValueError('Missing title or author: '+key)
        for f in ['abstract','file','annotation','keywords','note','shorttitle','shortjournal','issn','ids','eprint','eprintclass','eprinttype']:
            fields.pop(f,None)
        # Peer-reviewed entries with a DOI do not need mirror or database URLs.
        if fields.get('doi') and header.group(1)!='online':
            fields.pop('url',None)
            fields.pop('urldate',None)
        if fields.get('langid')=='chinese' or re.search('[一-鿿]',fields['title']):
            fields['langid']='{chinese}'
        else:
            fields.setdefault('langid','{english}')
        lines=[header[0]]+['  '+name+' = '+val+',' for name,val in fields.items()]+['}']
        blocks[key]='\n'.join(lines).replace('‐','-').replace('₃',r'\textsubscript{3}').replace('₁',r'\textsubscript{1}')
    if set(blocks)!=set(order) or len(set(order))!=len(order):
        raise ValueError('Export does not match citation keys. The current bibliography was not changed.')
    result='% Generated from local Zotero using Better BibLaTeX. Run tools/refresh_zotero.py to refresh.\n\n'+'\n\n'.join(blocks[k] for k in order)+'\n'
    if re.search(r'(?im)^\s*(file|annotation|abstract|keywords)\s*=|[A-Za-z]:[\\/]+Users[\\/]',result):
        raise ValueError('Local paths or non-publication fields detected')
    return result

def refresh():
    mapping = json.loads(KEYS.read_text(encoding='utf-8'))
    live=request('item.citationkey',[list(mapping)])
    changed=[k for k in mapping if live.get(k)!=mapping[k]]
    if changed:
        raise ValueError('Missing or renamed Zotero keys. Check bib/zotero-keys.json first: '+', '.join(changed))
    order=list(mapping.values())
    for path in sorted((ROOT/'chapters').rglob('*.tex')):
        for group in re.findall(r'\\(?:cite|parencite|textcite|supercite|autocite)(?:\[[^]]*\]){0,2}\{([^}]+)\}',path.read_text(encoding='utf-8')):
            for key in group.split(','):
                key=key.strip()
                if key and key not in order:order.append(key)
    data = render(request('item.export',[order,'Better BibLaTeX',1]),order)
    if not BIB.exists() or BIB.read_text(encoding='utf-8')!=data:
        temp=BIB.with_suffix('.bib.tmp')
        temp.write_text(data, encoding='utf-8',newline='\n')
        temp.replace(BIB)
    print('Verified %d Better BibLaTeX entries.'%len(order))

if __name__=='__main__':
    refresh()
