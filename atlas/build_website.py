"""Build an offline thesis atlas. Embedded data; no server or network needed."""
from __future__ import annotations
import html
import json
import os
from pathlib import Path
from urllib.parse import quote
import markdown

ROOT = Path(__file__).resolve().parent

STYLE = '''
:root{--ink:#19323a;--muted:#56696e;--line:#d6dfda;--paper:#f4f5ef;--accent:#24796d;--blue:#235789}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.7 "Microsoft YaHei",sans-serif}
a{color:var(--blue);text-underline-offset:3px}a:hover{color:var(--accent)}header{background:#183b40;color:#fff;padding:48px max(5vw,20px) 35px}
header .eyebrow{font-size:13px;letter-spacing:.18em;color:#b8d8cb}h1{font-size:clamp(25px,4vw,43px);font-weight:650;line-height:1.3;margin:12px 0}header p{color:#d8e4df;max-width:1000px;margin-bottom:0}
nav{position:sticky;top:0;z-index:10;background:#fffef7f5;border-bottom:1px solid var(--line);padding:12px 5vw;display:flex;flex-wrap:wrap;gap:12px 26px;backdrop-filter:blur(8px)}nav a{text-decoration:none;font-weight:600}
main{max-width:1500px;margin:auto;padding:28px max(3vw,18px) 70px}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:6px 0 26px}.metric{padding:18px 20px;border-left:3px solid var(--accent);background:white}.metric strong{display:block;font-size:30px;line-height:1.4}.metric small{color:var(--muted)}
h2{font-size:25px;margin:42px 0 12px;scroll-margin-top:90px}h3{font-size:19px;margin:12px 0}p{margin:10px 0}.note{background:#fff7df;border-left:4px solid #b0873c;padding:13px 18px;margin:18px 0}.intro{max-width:1050px;color:var(--muted)}.figure-grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}.figure-card{padding:18px;background:white;border:1px solid var(--line);border-radius:5px}.figure-card.wide{grid-column:1/-1}.figure-card img{width:100%;height:auto;display:block;background:white}.figure-card p{font-size:13px;color:var(--muted)}.downloads{display:flex;gap:16px;flex-wrap:wrap;font-size:13px}.id-label{font:12px/1.3 Consolas,monospace;color:var(--accent)}
.controlbar{display:flex;gap:14px;flex-wrap:wrap;align-items:end;background:#e8eee9;padding:18px}.controlbar label{display:flex;flex-direction:column;gap:4px;font-size:13px}.controlbar select,.controlbar input,button{font:inherit;border:1px solid #a9bbb3;border-radius:3px;background:white;color:var(--ink);padding:8px 11px}.controlbar input{width:160px}button{cursor:pointer}button:hover{background:#e2eee6}.quick{display:flex;gap:7px;flex-wrap:wrap;margin:14px 0}.quick button{font:13px Consolas,monospace;padding:6px 11px}.case-panel{margin-top:15px;background:white;border:1px solid var(--line);padding:22px}.case-head{display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap}.case-head h3{font-size:27px;margin:0}.badge{display:inline-block;background:#e2eee6;padding:2px 9px;margin:3px 5px 3px 0;font-size:12px;border-radius:3px}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:18px 0}.stat{border-bottom:1px solid var(--line);padding:8px}.stat strong{font-size:21px;display:block}.stat small{color:var(--muted)}.case-figure{border-top:1px solid var(--line);margin:22px 0 8px;padding-top:16px}.case-figure img{max-width:100%;display:block;margin:auto}.warnings{font-size:13px;background:#faf7ee;padding:13px 18px}.warnings ul{padding-left:21px}details{margin:15px 0}summary{cursor:pointer;font-weight:600}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}th,td{border:1px solid var(--line);padding:9px 11px;text-align:left;vertical-align:top}th{background:#e8eee9}.scroll-table{overflow:auto}.doc{max-width:1120px;background:#fff;padding:30px 40px;margin:28px auto}.doc img{width:100%;height:auto}.doc pre{white-space:pre-wrap;background:#f3f5ef;padding:16px;overflow-wrap:anywhere;font:14px/1.8 Consolas,"Microsoft YaHei",monospace}.doc h1{font-size:30px}.doc h2{border-bottom:1px solid var(--line);padding-bottom:8px}.doc a{overflow-wrap:anywhere}.doc blockquote{border-left:3px solid var(--accent);padding-left:18px}footer{color:var(--muted);border-top:1px solid var(--line);margin-top:40px;padding-top:20px;font-size:13px}.empty{padding:30px;color:var(--muted)}
@media(max-width:850px){.figure-grid{grid-template-columns:1fr}.metrics,.stats{grid-template-columns:repeat(2,1fr)}.doc{padding:20px 15px;margin:15px}nav{position:static}.case-panel{padding:14px}.figure-card{padding:10px}}
@media print{nav,.controlbar,.quick,button{display:none}body{background:white}header{background:white;color:#19323a;padding:10px}header p{color:#56696e}.doc{margin:0;padding:0}.figure-card{break-inside:avoid}main{padding:0}}
'''

SCRIPT = '''
"use strict";
const atlas=window.ATLAS;
const byId=new Map(atlas.map(c=>[c.case_id,c]));
const get=id=>document.getElementById(id);
const fmt=(x,n=3)=>x===null||x===undefined?'未记录':Number(x).toFixed(n);
function el(tag,text,cls){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e;}
function anchor(label,path){const e=el('a',label);e.href=path;return e;}
function matches(c){const q=get('search').value.trim().toLowerCase(),f=get('filter').value;
 return (!q||c.case_id.includes(q)||String(c.u_m)===q)&&
 (f==='all'||(f==='main'&&c.u_m<=105)||(f==='bottom'&&c.u_m>=106)||
 (f==='boundary'&&c.boundary_limited)||(f==='rearranged'&&c.rearrangement_events>0)||
 (f==='warnings'&&(c.warnings_actual.length+c.warnings_reference.length>0)));}
function showCase(id){
 const c=byId.get(id);if(!c)return;
 get('case').value=id;location.hash='case='+id;
 const pane=get('detail');pane.replaceChildren();
 const head=el('div',undefined,'case-head');head.append(el('h3',`${id} · u=${c.u_m.toFixed(0)} m`));head.append(el('span',`近似MD ${fmt(c.MD_m,2)} m · ${c.cohort}`));pane.append(head);
 const badges=el('div');[c.method_label,c.boundary_limited?'含计算域边界暂缓':'',c.rearrangement_events>0?'含颗粒保守重排':''].filter(Boolean).forEach(s=>badges.append(el('span',s,'badge')));pane.append(badges);
 const stats=el('div',undefined,'stats');
 [['滤失量 / m³',fmt(c.leakoff_m3)],['液体效率 / %',fmt(c.fluid_efficiency*100,2)],['前缘面积 / m²',fmt(c.area_front_m2,1)],['有效支撑面积 / m²',fmt(c.area_support_m2,1)],['事前 P_C / m³',fmt(c.PC_m3)],['实际30 d累产 / m³',fmt(c.Np30_m3)],['高导流参照累产 / m³',fmt(c.Np30_reference_m3)],['累产比 η_C',fmt(c.etaC)]].forEach(([label,value])=>{const s=el('div',undefined,'stat');s.append(el('small',label),el('strong',value));stats.append(s);});pane.append(stats);
 pane.append(el('p',`接受暂停记录 ${fmt(c.pause_s,3)} s；分母 ${fmt(c.pause_denominator_s,3)} s（${c.pause_denominator_label}）。该比例不能直接解释为完整120 s的暂停比例。`,'intro'));
 const stages=[['hydraulic','120 s水力前缘与开度'],['initial','支撑剂运移、支撑厚度与初始导流'],['production','30 d实际导流与高导流参照']];
 for(const [key,title] of stages){const section=el('section',undefined,'case-figure');section.append(el('h3',title));const image=el('img');image.src=c.images[key].png;image.alt=`${id} ${title}`;image.loading='lazy';section.append(image);const links=el('div',undefined,'downloads');for(const ext of ['png','pdf','svg'])links.append(anchor(ext.toUpperCase(),c.images[key][ext]));section.append(links);pane.append(section);}
 const warnings=el('div',undefined,'warnings');warnings.append(el('strong','原产能警告（逐条保留）'));const ul=el('ul');
 for(const [label,items] of [['实际导流',c.warnings_actual],['高导流参照',c.warnings_reference]]){if(!items.length)ul.append(el('li',label+'：原警告列表为空'));else for(const item of items)ul.append(el('li',label+'：'+item));}warnings.append(ul,el('p','原“层表外产量份额”提示对应基质储集亏空份额，不等于井口累计产量的直接来源比例。'));pane.append(warnings);
 const sources=el('details');sources.append(el('summary','原始结果与历史方案'));const links=el('div',undefined,'downloads');links.append(anchor('水力验收',c.hydraulic_acceptance_path),anchor('水力结果',c.hydraulic_directory),anchor('运移结果',c.transport_directory),anchor('实际产能结果',c.production_directory),anchor('历史90 s裂缝图',c.old90.figure));sources.append(links,el('p','历史为0.020 m³/s、90 s零滤失；新方案为0.025 m³/s、120 s分层滤失。排量、时长、数值处理同时不同，不能将差值全部归因于滤失。'));pane.append(sources);
}
function update(){const prior=get('case').value;let rows=atlas.filter(matches);const order=get('sort').value;rows.sort(order==='id'?(a,b)=>a.u_m-b.u_m:(a,b)=>b[order]-a[order]||a.u_m-b.u_m);const select=get('case');select.replaceChildren();for(const c of rows){const o=el('option',`${c.case_id} · Np30 ${fmt(c.Np30_m3,2)} m³`);o.value=c.case_id;select.append(o);}get('count').textContent=`当前筛选 ${rows.length} / 134 个位置`;if(rows.length)showCase(rows.some(c=>c.case_id===prior)?prior:rows[0].case_id);else get('detail').replaceChildren(el('p','没有匹配的位置。','empty'));}
for(const id of ['filter','sort'])get(id).addEventListener('change',update);get('search').addEventListener('input',update);get('case').addEventListener('change',()=>showCase(get('case').value));
for(const b of document.querySelectorAll('[data-case]'))b.addEventListener('click',()=>{get('filter').value='all';get('search').value='';update();showCase(b.dataset.case);get('cases').scrollIntoView({behavior:'smooth'});});
const initial=decodeURIComponent(location.hash.slice(1)).replace(/^case=/,'');update();showCase(byId.has(initial)?initial:'u020');
'''


def href(path: str) -> str:
    return quote(os.path.relpath(Path(path),ROOT).replace('\\','/'),safe='/._-')


def page(title: str, body: str, doc: bool=False) -> str:
    return f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><link rel="stylesheet" href="atlas.css"></head><body>{body}</body></html>'''


def main() -> None:
    (ROOT/'atlas.css').write_text(STYLE,encoding='utf-8')
    (ROOT/'atlas.js').write_text(SCRIPT,encoding='utf-8')
    cases=json.loads((ROOT/'tables/case_data.json').read_text('utf-8'))
    (ROOT/'atlas_data.js').write_text('window.ATLAS = '+json.dumps(cases,ensure_ascii=False,allow_nan=False).replace('</','<\\/')+';\n',encoding='utf-8')
    nav='<nav><a href="index.html">研究图鉴</a><a href="第二章.html">第二章补充正文</a><a href="第三章.html">第三章更新正文</a><a href="方案落实.html">方案落实清单</a><a href="../README.md">交付说明</a></nav>'
    for src,dest in [('第二章_稳定求解补充稿.md','第二章.html'),('第三章_分层滤失更新稿与图注.md','第三章.html'),('修改方案落实清单.md','方案落实.html')]:
        body=markdown.markdown((ROOT/src).read_text('utf-8'),extensions=['tables','fenced_code','toc'])
        (ROOT/dest).write_text(page(src[:-3],nav+'<article class="doc">'+body+'</article>'),encoding='utf-8')
    inventory=json.loads((ROOT/'figure_inventory.json').read_text('utf-8'))
    cards=[]
    for figure in inventory:
        links=''.join(f'<a href="{quote(figure["files"][ext],safe="/._-")}">{ext.upper()}</a>' for ext in ['png','pdf','svg'])
        cards.append(f'<article class="figure-card wide"><div class="id-label">{html.escape(figure["id"])}</div><h3>{html.escape(figure["title"])}</h3><img loading="lazy" src="{quote(figure["files"]["png"],safe="/._-")}" alt="{html.escape(figure["title"])}"><p>{html.escape(figure["caption"]).replace(chr(10),"<br>")}</p><div class="downloads">{links}</div></article>')
    buttons=''.join(f'<button type="button" data-case="{cid}">{cid}</button>' for cid in ['u020','u041','u043','u052','u062','u127','u072','u042','u094','u100'])
    table_links=''.join(f'<li><a href="{quote(str(p.relative_to(ROOT)).replace(chr(92),"/"),safe="/._-")}">{html.escape(p.name)}</a></li>' for p in sorted((ROOT/'tables').glob('*.csv')))
    body=f'''<header><div class="eyebrow">博士论文 · 第二、三章修订模块 · 2026.11.18</div><h1>B106 分层滤失研究图鉴</h1><p>从数值问题记录到支撑落层、导流折减与产能检验。以真实120 s水力轨迹和生产前冻结的指标为来源，保留恢复近似与旧新方案的条件差异。</p></header>
{nav}<main><div class="metrics"><div class="metric"><strong>134</strong><small>水力、运移及成对产能位置</small></div><div class="metric"><strong>120 s</strong><small>统一目标时刻 · 0.025 m³/s</small></div><div class="metric"><strong>9 幅</strong><small>新汇总图 · PNG / PDF / SVG</small></div><div class="metric"><strong>30 d</strong><small>实际导流与高导流数值参照</small></div></div>
<p class="intro">阅读顺序：先看<a href="第二章.html">稳定求解补充</a>中的问题、处理与使用条件，再查看第三章图版及逐位置结果。原修改方案已逐项对照，历史P_C计算已实际复现；新批次保留其前瞻检验中不如历史结果的部分。</p>
<div class="note"><strong>本批次的关键结果：</strong>106例主样本中，P_C与30 d累产的秩相关为0.858，但前10命中仅2个。132例水力结果使用了数值恢复，全部到达120 s与守恒合格不能替代跨层网格收敛检验。</div>
<p><a href="#figures">汇总图版</a> · <a href="#cases">134个位置详情</a> · <a href="#tables">数据与来源</a></p>
<h2 id="figures">研究汇总图版</h2><div class="figure-grid">{''.join(cards)}</div>
<h2 id="cases">134个位置详情</h2><p class="intro">三个图组沿用已核验的原生水力前缘、支撑剂与初始导流、成对产能图。水力边界按真实前缘与部分充填显示；未为外观改变求解几何。</p>
<div class="controlbar"><label>样本范围<select id="filter"><option value="all">全部134例</option><option value="main">储层段106例</option><option value="bottom">底部赋值段28例</option><option value="boundary">3例含域边界暂缓</option><option value="rearranged">62例颗粒重排</option><option value="warnings">保留产能警告的位置</option></select></label>
<label>排序<select id="sort"><option value="id">位置顺序</option><option value="Np30_m3">实际累产降序</option><option value="PC_m3">事前P_C降序</option><option value="leakoff_m3">滤失量降序</option></select></label>
<label>查找位置<input id="search" placeholder="例如 u072" type="search"></label><label>选择位置<select id="case"></select></label><span id="count" aria-live="polite"></span></div>
<div class="quick">{buttons}</div><div id="detail" class="case-panel" aria-live="polite"></div>
<h2 id="tables">数据、写作与来源</h2><ul>{table_links}</ul><p><a href="../provenance/copied_sources.json">本轮来源路径及SHA256</a> · <a href="../verification/report.json">数据一致性检查</a> · <a href="../verification/report.json">交付核查</a> · <a href="../provenance/copied_sources.json">原始附件归档</a> · <a href="../docs/02_prediction_workflow.md">历史复算记录</a> · <a href="../data/historical_pc/pc_index_134.csv">历史P_C实际复算</a> · <a href="../data/historical_pc/pc_index_scenarios.csv">历史情景复算</a></p>
<p>参数按分层估算、模型假设和计算输出分别标识。原方案中的网格加密、无扰动及新增滤失敏感性尚未由本轮补足，详见<a href="方案落实.html">落实清单</a>。</p>
<footer>公开研究资料包；全部图件使用仓库内相对链接。新汇总图可独立下载。图件与静态链接核查范围见交付说明；网页不连接远程服务，也不自动启动计算。</footer></main><script src="atlas_data.js"></script><script src="atlas.js"></script>'''
    (ROOT/'index.html').write_text(page('B106 分层滤失研究图鉴',body),encoding='utf-8')
    print('Offline atlas and 3 reading pages generated; 134 cases embedded.')


if __name__=='__main__':
    main()
