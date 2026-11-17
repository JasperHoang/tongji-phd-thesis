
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
