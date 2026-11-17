"""Record primary literature and verify its thesis collection in local Zotero."""
from pathlib import Path
import argparse, json, urllib.request, urllib.parse, uuid
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
TITLE = 'The arrest and recession dynamics of a deflating radial hydraulic fracture in a permeable elastic medium'
DOI = '10.1016/j.jmps.2022.104926'
COLLECTION = 'JKS3ZT5K'

def req(path, data=None):
    body = None if data is None else json.dumps(data).encode('utf-8')
    r = urllib.request.Request('http://127.0.0.1:23119' + path, data=body,
        headers={'Zotero-Allowed-Request':'true', 'Content-Type':'application/json'})
    with urllib.request.urlopen(r, timeout=30) as response:
        raw = response.read()
        return json.loads(raw) if raw else {}

def search(query):
    return req('/api/users/0/items?' + urllib.parse.urlencode({'q':query,'format':'json','limit':100}))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--save-new-ref',action='store_true'); args=ap.parse_args()
    collection=req('/api/users/0/collections/'+COLLECTION)
    assert collection['data']['name']=='博士文献'
    selected=req('/connector/getSelectedCollection',{})
    hits={i['key']:i for q in (DOI,TITLE) for i in search(q)}
    exact=[i for i in hits.values() if i['data'].get('DOI','').lower()==DOI.lower() or i['data'].get('title','').lower()==TITLE.lower()]
    previous=req('/api/users/0/items/ZZXANL8Z')
    assert COLLECTION in previous['data'].get('collections',[])
    targets=[t for t in selected['targets'] if t['name']=='博士文献' and t.get('level')==1]
    result={'checked_local':datetime.now().astimezone().isoformat(),'collection':collection,
            'selected_target':{k:v for k,v in selected.items() if k not in ('targets','tags')},
            'matching_targets':targets,'existing_matches':exact,'moving_boundary_reference':previous,
            'new_item_created':False,'reading_scope':{
                DOI:'Author PDF abstract, introduction, model assumptions and global balance equation (10), pages 1–4; post-shut-in setting, not direct evidence for B106 during injection.',
                '10.1016/j.ijengsci.2014.06.010':'Author institution abstract and bibliographic metadata; no claim of full-text reading.'}}
    receipt=ROOT/'运行记录/排量与闭合文献_Zotero回读.json'
    receipt.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.save_new_ref and not exact:
        assert selected['libraryID']==1 and selected['editable'] and len(targets)==1
        session='b106-flow-'+str(uuid.uuid4())
        item={'id':DOI,'itemType':'journalArticle','title':TITLE,
              'creators':[{'firstName':'Anthony','lastName':'Peirce','creatorType':'author'}],
              'publicationTitle':'Journal of the Mechanics and Physics of Solids','volume':'166',
              'pages':'104926','date':'2022','DOI':DOI,'url':'https://doi.org/'+DOI,
              'tags':[{'tag':'B106 分层滤失与闭合判断'}],'attachments':[]}
        result['save_session']=session
        receipt.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        result['save_response']=req('/connector/saveItems',{'sessionID':session,'uri':'https://doi.org/'+DOI,'items':[item]})
        result['new_item_created']=True
        receipt.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        result['collection_update']=req('/connector/updateSession',{'sessionID':session,'target':targets[0]['id']})
        exact=[i for i in search(TITLE) if i['data'].get('DOI','').lower()==DOI.lower()]
        result['final_items']=exact
    result['collection_verified']=len(exact)==1 and COLLECTION in exact[0]['data'].get('collections',[])
    receipt.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'existing_count':len(exact),'created':result['new_item_created'],
       'collection_verified':result['collection_verified'],'keys':[i['key'] for i in exact],
       'selected':result['selected_target'],'targets':targets},ensure_ascii=False))
    if args.save_new_ref: assert result['collection_verified']

if __name__=='__main__': main()
