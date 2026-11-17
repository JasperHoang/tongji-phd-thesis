"""Build a portable, file://-compatible gallery from actual B106 campaign outputs."""
from __future__ import annotations

import csv
from datetime import datetime
from html import escape
from html.parser import HTMLParser
import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.parse import unquote, urlsplit
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "delivery/120s_图件汇总"
REFERENCE = Path(r"G:\thesis_code\Fortran转Python_sr311\research\b106_integrated_report_20261010\delivery\Chang7_B106_124_Rainbow_Integrated_20261010")
SOURCES: dict[str, str] = {}


def read_json(path: Path, default=None):
    if not path.exists():
        return {} if default is None else default
    raw = path.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode("utf-8-sig"))


def history(path: Path) -> list[dict]:
    if not path.exists():
        return []
    raw = path.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(raw).hexdigest()
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    return [r for r in rows if all(v is not None and v != "" for v in r.values())]


def copy_asset(path: Path, target: Path) -> str | None:
    if not path.is_file():
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    SOURCES[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if SOURCES[str(path)] != hashlib.sha256(target.read_bytes()).hexdigest():
        raise ValueError(f"Asset copy changed: {path}")
    return target.relative_to(OUT).as_posix()


def render_notes(text: str) -> str:
    """Render the small local source note without allowing source HTML/scripts."""
    def inline(value: str) -> str:
        pieces = []
        offset = 0
        for match in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)", value):
            pieces.append(escape(value[offset:match.start()]))
            label, target = match.groups()
            parsed = urlsplit(target)
            if parsed.scheme in ("https", "http"):
                href = target
            elif not parsed.scheme and not target.startswith(("/", "\\")) and ".." not in Path(target).parts:
                href = "data/" + target
            else:
                pieces.append(escape(match.group(0))); offset = match.end(); continue
            pieces.append('<a href="' + escape(href, quote=True) + '">' + escape(label) + '</a>')
            offset = match.end()
        pieces.append(escape(value[offset:]))
        return "".join(pieces)

    lines = text.splitlines()
    rendered = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("# "):
            i += 1
            continue
        if line.startswith("## "):
            rendered.append("<h2>" + escape(line[3:]) + "</h2>")
        elif line.startswith("|"):
            table = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = lines[i].strip().strip("|").split("|")
                if not all(re.fullmatch(r"\s*:?-+:?\s*", c) for c in cells):
                    tag = "th" if not table else "td"
                    table.append("<tr>" + "".join(f"<{tag}>" + escape(c) + f"</{tag}>" for c in cells) + "</tr>")
                i += 1
            rendered.append('<div class="table-wrap"><table>' + "".join(table) + "</table></div>")
            continue
        elif re.match(r"^\d+\. ", line):
            items = []
            while i < len(lines) and re.match(r"^\d+\. ", lines[i].strip()):
                items.append("<li>" + inline(re.sub(r"^\d+\. ", "", lines[i].strip())) + "</li>")
                i += 1
            rendered.append("<ol>" + "".join(items) + "</ol>")
            continue
        else:
            rendered.append("<p>" + inline(line) + "</p>")
        i += 1
    return "\n".join(rendered)


def hydraulic_record(case: str, folder: Path) -> dict:
    rows = history(folder / "history.csv")
    summary = read_json(folder / "summary.json")
    check = read_json(folder / "hydraulic_acceptance.json")
    failure = read_json(folder / "failure.json")
    interruption = read_json(folder / "interruption.json")
    final = rows[-1] if rows else summary.get("final", {})
    time_s = float(final["time_s"]) if final else None
    complete = bool(summary.get("reached_final_time")) and time_s is not None and abs(time_s - 120) < 1e-7
    passed = complete and bool(check.get("passed"))
    status = ("interrupted" if interruption else "failed" if failure else "complete" if passed
              else "unchecked" if complete else "stopped" if summary else "running" if rows else "pending")
    labels = {"complete": "120秒完成并通过检查", "failed": "提前失败", "interrupted": "人工停止·未完成",
              "unchecked": "达到120秒·待检查", "stopped": "未达目标", "running": "诊断计算中", "pending": "待计算"}
    seed_time = float(rows[0]["time_s"]) if rows else summary.get("seed_time_s")
    seed_volume = float(rows[0]["volume_m3"]) if rows else summary.get("seed_volume_m3")
    result = {"case_id": case, "position_id": case[:4], "scenario": "layered" if "layered" in case else "zero",
              "status": status, "status_label": labels[status], "passed": passed, "time_s": time_s,
              "accepted_steps": max(0, len(rows) - 1), "source": str(folder), "image": None, "pdf": None, "svg": None}
    for key in ("length_m", "height_m", "volume_m3", "leakoff_m3", "pumped_since_seed_m3", "mass_relative_error", "max_aperture_mm"):
        result[key] = float(final[key]) if key in final else None
    result["injection_duration_s"] = time_s - seed_time if time_s is not None and seed_time is not None else None
    pumped = result["pumped_since_seed_m3"]
    result["total_input_m3"] = seed_volume + pumped if seed_volume is not None and pumped is not None else None
    return result


FIGURES = [
    ("u052_zero_pi_120s_裂缝支撑导流", "u052：裂缝、支撑与导流", "fracture", "120秒无滤失对照；实际接受历史驱动支撑剂运移。"),
    ("u072_zero_pi_120s_裂缝支撑导流", "u072：裂缝、支撑与导流", "fracture", "120秒无滤失对照；与u052使用相同注入时长。"),
    ("产能曲线_30d_已完成先导", "30天产能曲线", "production", "两例已完成无滤失对照的实际导流与无限导流计算。"),
    ("压力场_30d_已完成先导", "30天压力场", "production", "裂缝压力和近缝基质压力；局部显示窗口不等于计算域边界。"),
    ("分层接触支撑与交换_30d_先导", "分层接触、支撑与净交换", "production", "净交换保留反向流符号，不能直接作为井口产量的独立归因。"),
    ("预测指标与产能_先导诊断", "预先预测与实际产能", "production", "预测已在产能计算前冻结；两例不能代表134位置的排序验证。"),
    ("主先导进度与流体收支_诊断", "六个主先导：进度与流体收支", "diagnostic", "实际终止时刻不同，不能据此比较共同120秒的滤失效果。"),
    ("先导诊断_压力约束与流体收支_3s", "早期3秒压力约束诊断", "diagnostic", "早期短时诊断记录，不是120秒结果，也不代表当前模型已验证。"),
]


CSS = r'''
:root{--ink:#173740;--muted:#5e7479;--green:#176f63;--paper:#f5f4ee;--line:#d8e0db;--amber:#a65b25;--blue:#17688c;--serif:"Noto Serif SC","Source Han Serif SC","Songti SC","SimSun",serif;--sans:"Microsoft YaHei","PingFang SC",sans-serif}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.7 var(--sans)}a{color:var(--blue);text-underline-offset:4px}button,input,select{font:inherit}button,a,input,select{touch-action:manipulation}button{cursor:pointer}button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #e0ae5b;outline-offset:4px}img{max-width:100%;height:auto;display:block}h1,h2,h3,p{margin:0}h1,h2{font-family:var(--serif);font-weight:700}h1{font-size:clamp(29px,4.1vw,54px);line-height:1.3;letter-spacing:.01em}h2{font-size:27px;line-height:1.35}h3{font-size:18px}main{max-width:1440px;margin:auto;padding:0 38px 56px}.topbar{background:var(--ink);color:white}.topbar>div{max-width:1440px;margin:auto;padding:17px 38px;display:flex;align-items:center;justify-content:space-between;gap:20px}.brand{color:white;font-size:17px;letter-spacing:.08em;text-decoration:none}.topbar nav{display:flex;gap:26px}.topbar nav a{color:#dcebe6;text-decoration:none}.topbar nav a[aria-current=page]{color:#fff;border-bottom:2px solid #d9ae66}.hero{display:grid;grid-template-columns:1.65fr 1fr;gap:42px;padding:42px 0 34px;border-bottom:1px solid var(--line)}.eyebrow{font-size:12px;color:var(--green);letter-spacing:.16em;font-weight:700;margin-bottom:13px}.intro{margin-top:18px;max-width:740px;color:var(--muted);font-size:16px}.snapshot{align-self:end;border-left:3px solid var(--green);padding:5px 0 5px 22px}.snapshot strong{display:block;font-size:18px;margin-bottom:8px}.muted{color:var(--muted)}.small{font-size:12px}.stats{display:grid;grid-template-columns:repeat(3,1fr);border-bottom:1px solid var(--line);padding:24px 0;margin-bottom:33px}.stat{padding:0 24px;border-right:1px solid var(--line)}.stat:first-child{padding-left:0}.stat:last-child{border:0}.stat b{font-family:Georgia,var(--serif);font-size:42px;font-weight:400;line-height:1.2;display:block}.stat b span{font-family:var(--sans);font-size:16px;color:var(--muted);margin-left:6px}.stat p{margin-top:7px;font-size:13px;color:var(--muted)}.section-head{display:flex;align-items:flex-end;justify-content:space-between;gap:20px;margin:35px 0 20px}.section-head p{margin-top:8px;color:var(--muted)}.toolbar{display:flex;flex-wrap:wrap;gap:9px;align-items:center;margin:18px 0 24px}.pill,.button{background:white;color:var(--ink);border:1px solid #b9cbc4;border-radius:4px;padding:8px 14px;text-decoration:none;display:inline-block}.pill[aria-pressed=true],.button.primary{background:var(--green);border-color:var(--green);color:#fff}.gallery{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:30px 24px}.figure{background:#fff;border:1px solid var(--line);min-width:0}.image-open{padding:0;width:100%;background:white;border:0;display:block}.figure .image-open img{width:100%;height:290px;object-fit:contain;padding:12px}.figure figcaption{padding:18px 22px 21px;border-top:1px solid var(--line)}.figure p{font-size:13px;color:var(--muted);margin-top:7px}.downloads{display:flex;gap:16px;margin-top:12px;font-size:13px}figure{margin:0}.tag{font-size:12px;display:inline-block;border-radius:3px;padding:2px 8px;color:var(--amber);background:#f8ecdf}.tag.complete{color:#126450;background:#e4f1e8}.tag.running{color:#16627e;background:#e3f0f5}.tag.pending{color:#67767a;background:#edf0ee}.position-cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px}.position-card{display:block;background:#fff;border:1px solid var(--line);padding:22px;color:inherit;text-decoration:none}.position-card h3{font-family:Georgia,var(--sans);font-size:26px}.position-card:hover{border-color:var(--green)}.position-card p{color:var(--muted);font-size:13px;margin:6px 0}.position-card .tag{margin:8px 5px 0 0}.note{padding:16px 20px;border-left:3px solid #c38a4c;background:#f7ece0;margin:20px 0;font-size:13px}.data-links{display:flex;flex-wrap:wrap;gap:12px 24px;margin-top:15px}.footer{border-top:1px solid var(--line);margin-top:42px;padding-top:22px;color:var(--muted);font-size:12px}.detail-hero{padding:34px 0 23px;border-bottom:1px solid var(--line)}.detail-hero h1{font-size:36px}.selectors{display:flex;flex-wrap:wrap;gap:14px;align-items:center;padding:21px 0}input,select{border:1px solid #b9cbc4;background:white;border-radius:3px;padding:8px 12px;color:var(--ink)}input{width:220px}select{min-width:220px}.position-map{display:grid;grid-template-columns:repeat(17,minmax(0,1fr));gap:5px;margin-bottom:8px}.position-map button{border:1px solid #d5dfd9;background:#eef1ec;border-radius:2px;padding:5px 0;font:12px/1.5 var(--sans);color:#73817e}.position-map button.has-pilot{color:var(--green);background:#e0ede5;border-color:#a8c7b8;font-weight:700}.position-map button[aria-pressed=true]{color:white;background:var(--green);border-color:var(--green)}.legend{font-size:12px;color:var(--muted);margin-bottom:26px}.detail-head{display:flex;justify-content:space-between;gap:16px;align-items:center;border-bottom:1px solid var(--line);padding:20px 0;margin-top:10px}.detail-head h2{font-family:Georgia,var(--sans);font-size:30px}.case-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px;margin:24px 0}.case-panel{background:#fff;border:1px solid var(--line);padding:22px;min-width:0}.case-panel header{display:flex;justify-content:space-between;gap:10px;align-items:center;margin-bottom:18px}.case-panel img{width:100%;min-height:150px;object-fit:contain}.case-panel .metrics{margin-top:18px;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0 20px}.metric{padding:10px 0;border-bottom:1px solid #edf0eb}.metric span{display:block;color:var(--muted);font-size:12px}.metric b{font-weight:500;font-size:18px}.empty{padding:38px 26px;border:1px dashed #b8c8bf;text-align:center;background:#f9faf6;color:var(--muted);margin:24px 0}.empty strong{color:var(--ink);display:block;font-size:19px;margin-bottom:8px}.table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;margin-top:16px}td,th{border-bottom:1px solid var(--line);padding:12px 10px;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{font-weight:500;color:var(--muted);background:#edf1eb}.stage-note{font-size:13px;color:var(--muted);margin-top:13px}.supplement{margin-top:25px;padding:20px 24px;background:#eaf0eb;border-top:2px solid #91ae9f}.supplement h3{margin-bottom:8px}.summary-table a{font-weight:700}.dialog{border:0;padding:0;max-width:min(96vw,1700px);width:96vw;max-height:94vh;background:#fff;border-radius:4px}.dialog::backdrop{background:#10282ce6}.dialog-head{display:flex;align-items:center;justify-content:space-between;padding:11px 18px;border-bottom:1px solid var(--line)}.dialog-head button{border:0;background:var(--ink);color:white;padding:6px 15px;border-radius:3px}.dialog-body{overflow:auto;max-height:82vh;padding:12px}.dialog-body img{margin:auto;max-height:none;width:auto;max-width:100%}.dialog a{margin-left:auto;margin-right:18px}noscript{display:block;margin:20px;background:#fff1dd;padding:20px}
@media(max-width:950px){.hero{grid-template-columns:1fr}.snapshot{align-self:auto}.gallery,.case-grid{grid-template-columns:1fr}.figure .image-open img{height:auto;max-height:500px}.position-map{grid-template-columns:repeat(12,minmax(0,1fr))}.position-cards{grid-template-columns:1fr}.topbar nav{gap:14px}}
@media(max-width:600px){main{padding:0 18px 30px}.topbar>div{padding:15px 18px;display:block}.topbar nav{margin-top:10px;font-size:13px}.hero{padding:28px 0;gap:22px}.stats{gap:12px;padding:18px 0}.stat{padding:0 10px}.stat b{font-size:29px}.stat b span{font-size:12px}.stat p{font-size:11px}.section-head{display:block}.position-map{grid-template-columns:repeat(9,minmax(0,1fr))}.detail-head{display:block}.detail-head .tag{margin-top:10px}.selectors{gap:8px}.selectors input,.selectors select{min-width:0;width:100%}.case-panel{padding:15px}.case-panel header{display:block}.case-panel header .tag{margin-top:8px}.detail-hero h1{font-size:28px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
.prose{padding:28px 0;max-width:1100px}.prose p{margin:14px 0}.prose h2{font-size:23px;margin:28px 0 14px}.prose li{margin:12px 0}.prose table{font-size:12px}
'''

JS = r'''
(()=>{'use strict';const D=window.B106_DATA,base=document.body.dataset.base||'',page=document.body.dataset.page;
const $=id=>document.getElementById(id), esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(x,n=2)=>x==null||!Number.isFinite(Number(x))?'—':Number(x).toFixed(n), href=p=>base+p;
function imageButton(path,title){return `<button class="image-open" data-image="${esc(href(path))}" data-title="${esc(title)}" aria-label="放大：${esc(title)}"><img src="${esc(href(path))}" loading="lazy" alt="${esc(title)}"></button>`}
function tag(c){return `<span class="tag ${esc(c.status)}">${esc(c.status_label)}</span>`}
document.querySelectorAll('[data-generated]').forEach(e=>e.textContent=D.generated);
function openImage(path,title){$('lightbox-title').textContent=title;$('lightbox-image').src=path;$('lightbox-image').alt=title;$('lightbox-original').href=path;$('lightbox').showModal()}
document.addEventListener('click',e=>{const b=e.target.closest('[data-image]');if(b)openImage(b.dataset.image,b.dataset.title)});
$('lightbox-close').addEventListener('click',()=>$('lightbox').close());
$('lightbox').addEventListener('click',e=>{if(e.target===$('lightbox'))$('lightbox').close()});
if(page==='overview'){
 $('formal-completed').textContent=D.formal_completed;$('pilot-completed').textContent=D.pilots.filter(x=>x.passed).length;$('figure-count').textContent=D.figures.length;
 $('formal-status').textContent=D.formal_started?'正式批次已启动':'正式批次尚未启动';
 const renderFigures=category=>{const figs=D.figures.filter(x=>category==='all'||x.category===category);$('figure-grid').innerHTML=figs.map(f=>`<figure class="figure">${imageButton(f.png,f.title)}<figcaption><h3>${esc(f.title)}</h3><p>${esc(f.caption)}</p><div class="downloads">${['png','pdf','svg'].filter(k=>f[k]).map(k=>`<a href="${esc(href(f[k]))}" target="_blank" rel="noopener">${k.toUpperCase()}</a>`).join('')}</div></figcaption></figure>`).join('');$('shown-figures').textContent=`显示 ${figs.length} 张图`};
 document.querySelectorAll('[data-category]').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('[data-category]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));renderFigures(b.dataset.category)}));renderFigures('all');
 const positions=D.positions.filter(p=>p.pilots.length);$('pilot-cards').innerHTML=positions.map(p=>`<a class="position-card" href="profiles_134/index.html?case=${p.id}#detail"><h3>${p.id}</h3><p>相对位置 ${fmt(p.u_m,0)} m · 约 MD ${fmt(p.md_m)} m</p>${p.pilots.map(c=>`<p>${c.scenario==='zero'?'无滤失对照':'分层滤失'} · ${fmt(c.time_s,3)} s</p>${tag(c)}`).join('')}<p style="margin-top:16px;color:var(--green)">查看该位置的图件与数据 →</p></a>`).join('');
 if(D.supplements.length){$('supplement').hidden=false;$('supplement-content').innerHTML=D.supplements.map(c=>`<p><strong>${esc(c.case_id)}</strong>　${tag(c)}　最后保存时刻 ${fmt(c.time_s,3)} s；独立诊断，不替换主先导。</p>`).join('')}
}else{
 const byId=Object.fromEntries(D.positions.map(p=>[p.id,p]));let selected='u052';
 $('position-select').innerHTML=D.positions.map(p=>`<option value="${p.id}">${p.id} · 约 MD ${fmt(p.md_m)} m${p.pilots.length?' · 有先导':''}</option>`).join('');
 $('position-map').innerHTML=D.positions.map(p=>`<button data-position="${p.id}" class="${p.pilots.length?'has-pilot':''}" aria-pressed="false" title="${p.id}，${p.pilots.length?'有先导记录':'待正式计算'}">${p.id}</button>`).join('');
 const metric=(name,v,n=3,unit='')=>`<div class="metric"><span>${name}</span><b>${fmt(v,n)} ${unit}</b></div>`;
 function select(id){if(!byId[id])return;selected=id;const p=byId[id];$('position-select').value=id;$('position-title').textContent=id;$('position-subtitle').textContent=`相对位置 ${fmt(p.u_m,0)} m · 约 MD ${fmt(p.md_m,3)} m`;
  $('position-formal-status').textContent=p.formal.status_label;
  document.querySelectorAll('[data-position]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.position===id)));
  $('case-panels').innerHTML=p.pilots.length?p.pilots.map(c=>`<article class="case-panel"><header><h3>${c.scenario==='zero'?'无滤失对照':'分层滤失'}</h3>${tag(c)}</header>${c.image?imageButton(c.image,`${id} ${c.scenario==='zero'?'无滤失':'分层滤失'}，实际时刻 ${fmt(c.time_s,3)} s`):`<div class="empty"><strong>当前无可用水力图</strong><p>已保存的实际时刻：${fmt(c.time_s,3)} s</p></div>`}<div class="downloads">${['pdf','svg'].filter(k=>c[k]).map(k=>`<a href="${esc(href(c[k]))}" target="_blank" rel="noopener">${k.toUpperCase()}</a>`).join('')}</div><div class="metrics">${metric('最后接受时刻',c.time_s,3,'s')}${metric('种子后注入时长',c.injection_duration_s,3,'s')}${metric('含种子总流体输入',c.total_input_m3,6,'m³')}${metric('累计滤失',c.leakoff_m3,6,'m³')}${metric('缝体积',c.volume_m3,6,'m³')}${metric('缝长',c.length_m,2,'m')}${metric('缝高',c.height_m,2,'m')}${metric('最大开度',c.max_aperture_mm,3,'mm')}</div><p class="stage-note">收支相对误差 ${c.mass_relative_error==null?'—':Number(c.mass_relative_error).toExponential(3)} · 已接受 ${c.accepted_steps} 步</p>${c.passed?'<p class="stage-note">已达到120秒并通过数值检查。</p>':'<p class="stage-note">本图为实际提前终止状态，不是120秒终态，不进入支撑剂与产能计算。</p>'}</article>`).join(''):`<div class="empty" style="grid-column:1/-1"><strong>${id} 尚无本轮先导结果</strong><p>已登记该位置的正式输入；正式134组尚未启动。</p><p>此处保留待计算状态，不用旧90秒结果代替。</p></div>`;
  const production=p.pilots.filter(c=>c.production), holder=$('position-downstream');holder.innerHTML=production.length?`<div class="section-head"><div><h2>支撑剂与产能</h2><p>该位置已通过检查的无滤失对照。</p></div></div>`+production.map(c=>`${c.downstream_image?`<figure class="figure">${imageButton(c.downstream_image,`${id}：120秒裂缝、支撑与导流`)}</figure>`:''}<div class="table-wrap"><table><thead><tr><th>注入支撑剂</th><th>支撑面积</th><th>预先冻结 P_C</th><th>实际导流30d累产</th><th>无限导流30d累产</th><th>累产比</th></tr></thead><tbody><tr><td>${fmt(c.sand_kg,3)} kg</td><td>${fmt(c.production.A_p_m2,0)} m²</td><td>${fmt(c.production.P_C_frozen_m3,4)} m³</td><td>${fmt(c.production.Np_actual_30d_m3,4)} m³</td><td>${fmt(c.production.Np_infinite_30d_m3,4)} m³</td><td>${fmt(c.production.eta_C_30d*100,3)}%</td></tr></tbody></table></div>`).join('')+'<p class="stage-note">支撑面积用于描述覆盖；产能模型使用完整水力缝面与空间导流能力。此结果不代表分层滤失效果。</p>':'';
  const s=D.supplements.filter(x=>x.position_id===id);$('position-supplement').hidden=!s.length;$('position-supplement-content').innerHTML=s.map(c=>`<p><strong>${esc(c.case_id)}</strong>　${tag(c)}　最后保存时刻 ${fmt(c.time_s,3)} s。此项为独立诊断，未替换上方主先导。</p>`).join('');
  $('synthetic-note').hidden=!p.synthetic;$('previous').disabled=Number(id.slice(1))===0;$('next').disabled=Number(id.slice(1))===133;
  const url=new URL(location.href);url.searchParams.set('case',id);history.replaceState(null,'',url.pathname+url.search+url.hash);
 }
 $('position-select').addEventListener('change',e=>select(e.target.value));$('position-map').addEventListener('click',e=>{const b=e.target.closest('[data-position]');if(b)select(b.dataset.position)});
 $('previous').addEventListener('click',()=>select('u'+String(Number(selected.slice(1))-1).padStart(3,'0')));$('next').addEventListener('click',()=>select('u'+String(Number(selected.slice(1))+1).padStart(3,'0')));
 $('position-search').addEventListener('input',e=>{const q=e.target.value.trim().toLowerCase();document.querySelectorAll('[data-position]').forEach(b=>{const p=byId[b.dataset.position];b.hidden=!(p.id.includes(q)||fmt(p.md_m,3).includes(q))});$('search-count').textContent=q?`匹配 ${Array.from(document.querySelectorAll('[data-position]')).filter(b=>!b.hidden).length} 个位置`:''});
 const init=new URLSearchParams(location.search).get('case');select(byId[init]?init:'u052');
 $('index-table').innerHTML=D.positions.map(p=>`<tr><td><a href="?case=${p.id}#detail">${p.id}</a></td><td>${fmt(p.md_m,3)}</td><td>${esc(p.formal.status_label)}</td><td>${p.pilots.map(c=>`${c.scenario==='zero'?'无滤失':'分层'} ${fmt(c.time_s,3)} s · ${esc(c.status_label)}`).join('<br>')||'无本轮结果'}</td></tr>`).join('');
}
})();
'''


def shell(title: str, page: str, body: str) -> str:
    base = "../" if page == "detail" else ""
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><link rel="stylesheet" href="{base}assets/gallery.css"></head>
<body data-page="{page}" data-base="{base}"><header class="topbar"><div><a class="brand" href="{base}index.html">B106 / CHANG 7</a><nav aria-label="主导航"><a href="{base}index.html" {'aria-current="page"' if page == 'overview' else ''}>图件总览</a><a href="{base}profiles_134/index.html#detail" {'aria-current="page"' if page == 'detail' else ''}>134位置详情</a><a href="{base}data/134组模拟实时记录_生成时快照.md">运行记录快照</a></nav></div></header>
<main><noscript>本图集需要启用JavaScript以选择位置和显示图件。所有图件文件也保存在本目录的 figures 文件夹。</noscript>{body}<footer class="footer"><p>B106 · 本轮120秒分层滤失研究。页面生成于 <span data-generated></span>（北京时间）。</p><p>本页为生成时的数据快照，重新生成后更新；不是后台自动刷新的监控页面。正式计算运行期间的15分钟记录由独立Markdown程序负责。</p></footer></main>
<dialog id="lightbox" class="dialog" aria-labelledby="lightbox-title"><div class="dialog-head"><strong id="lightbox-title"></strong><a id="lightbox-original" target="_blank" rel="noopener">打开原图</a><button id="lightbox-close" type="button">关闭</button></div><div class="dialog-body"><img id="lightbox-image" alt=""></div></dialog>
<script src="{base}assets/data.js"></script><script src="{base}assets/gallery.js"></script></body></html>'''


OVERVIEW = '''<section class="hero"><div><p class="eyebrow">博士论文 · 第二、三章 / 本轮计算图件</p><h1>长7 B106<br>120秒模拟图集</h1><p class="intro">从裂缝形态，到支撑剂铺置与30天产能。汇总本轮已实际计算的图件，并保留每个位置的完成状态。</p></div><div class="snapshot"><strong id="formal-status"></strong><p>主先导结果与正式134组分别统计。</p><p class="small muted" style="margin-top:8px">快照时间：<span data-generated></span></p></div></section>
<section class="stats" aria-label="计算状态"><div class="stat"><b id="formal-completed"></b><p>正式位置通过 / 134 个</p></div><div class="stat"><b id="pilot-completed"></b><p>主先导通过120秒检查 / 6 个</p></div><div class="stat"><b id="figure-count"></b><p>本页图件 · 可放大及下载</p></div></section>
<section><div class="section-head"><div><h2>已完成与诊断图件</h2><p>图题和说明保留实际计算时刻与适用范围。</p></div><span class="muted small" id="shown-figures"></span></div><div class="toolbar" aria-label="图件筛选"><button class="pill" data-category="all" aria-pressed="true">全部</button><button class="pill" data-category="fracture" aria-pressed="false">压裂与支撑</button><button class="pill" data-category="production" aria-pressed="false">产能与压力</button><button class="pill" data-category="diagnostic" aria-pressed="false">数值诊断</button></div><div id="figure-grid" class="gallery"></div></section>
<section><div class="section-head"><div><h2>按注入位置查看</h2><p>三个先导位置各含无滤失与分层滤失工况；其余位置在详情页标为待正式计算。</p></div><a class="button primary" href="profiles_134/index.html#detail">浏览134位置 →</a></div><div class="position-cards" id="pilot-cards"></div><div class="note">提前停止的图件只用于数值诊断。终止时刻不同，不能将它们直接作为共同120秒的滤失效果比较；两例完整无滤失对照也不构成134位置的排序验证。</div><div class="supplement" id="supplement" hidden><h3>补充诊断的当前快照</h3><div id="supplement-content"></div></div></section>
<section><div class="section-head"><div><h2>数据与说明</h2><p>图件、表格与来源记录保存在同一份离线交付中。</p></div></div><div class="data-links"><a href="data/先导汇总.csv">主先导汇总 CSV</a><a href="data/134位置索引.csv">134位置索引 CSV</a><a href="data/paired_results.csv">产能配对数据 CSV</a><a href="data/本轮成果说明.md">本轮成果说明</a><a href="failure_notes.html">先导为什么失败</a><a href="data/数值边界与下游接口说明.md">模型与接口说明</a><a href="data/gallery_data.json">页面数据 JSON</a><a href="manifest.json">文件来源与校验清单</a></div></section>'''

DETAIL = '''<section class="detail-hero"><p class="eyebrow">位置索引 / 实际接受状态</p><h1>134位置 · 图件与结果详情</h1><p class="intro">选择注入位置查看本轮水力形态、输入液量和下游结果。MD为沿用原位置映射的近似值；u为模型中的相对位置。</p></section>
<section aria-label="位置选择"><div class="selectors"><label for="position-select">注入位置</label><select id="position-select"></select><button class="button" id="previous">← 前一位置</button><button class="button" id="next">后一位置 →</button><input id="position-search" aria-label="搜索位置或MD" placeholder="搜索编号或MD，如 u052"><span id="search-count" class="small muted" aria-live="polite"></span></div><div class="position-map" id="position-map"></div><p class="legend">绿色位置：有本轮主先导记录　灰色位置：待正式计算　深绿：当前选择</p></section>
<section id="detail"><div class="detail-head"><div><h2 id="position-title"></h2><p id="position-subtitle" class="muted"></p></div><span class="tag pending" id="position-formal-status"></span></div><div id="case-panels" class="case-grid"></div><p class="note" id="synthetic-note" hidden>该位置的计算域包含沿用输入中的合成扩展区域，不能将扩展区解释为新增实测地质资料。</p><div id="position-downstream"></div><div class="supplement" id="position-supplement" hidden><h3>该位置的补充诊断</h3><div id="position-supplement-content"></div></div></section>
<section><div class="section-head"><div><h2>数值索引</h2><p>正式结果与先导状态分列，不把先导完成数计入正式134组。</p></div><a href="../data/134位置索引.csv">下载位置索引 CSV</a></div><div class="table-wrap"><table class="summary-table"><thead><tr><th>位置</th><th>近似MD（m）</th><th>正式批次</th><th>本轮主先导</th></tr></thead><tbody id="index-table"></tbody></table></div></section>'''


class LocalLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()
    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if values.get("id"):
            self.ids.add(values["id"])
        for key in ("src", "href"):
            if values.get(key):
                self.links.append(values[key])


def build() -> None:
    for rel in ("assets", "figures", "data", "profiles_134"):
        (OUT / rel).mkdir(parents=True, exist_ok=True)
    mapping = read_json(ROOT / "pilot_results_registry.json")
    production = read_json(ROOT / "productivity/paired_verification.json")
    production_by_id = {r["case_id"]: r for r in production.get("pairs", [])} if production.get("passed") else {}
    pilots = []
    for u in (20, 52, 72):
        for scenario in ("zero", "layered"):
            case = f"u{u:03d}_{scenario}_pi"
            record = hydraulic_record(case, Path(mapping.get(case, str(ROOT / "runs" / case))))
            record["production"] = production_by_id.get(case)
            record["sand_kg"] = read_json(ROOT / "transport" / case / "summary.json").get("admitted_sand_kg")
            record["downstream_image"] = copy_asset(ROOT / "图件" / f"{case}_120s_裂缝支撑导流.png", OUT / "figures" / f"{case}_120s_裂缝支撑导流.png")
            pilots.append(record)
    detail_index = read_json(ROOT / "图件/位置详情/位置水力图索引.json", [])
    if isinstance(detail_index, dict):
        detail_index = detail_index.get("cases", detail_index.get("records", []))
    for item in detail_index:
        record = next((r for r in pilots if r["case_id"] == item["case_id"]), None)
        if record:
            image = Path(item["image"])
            if not image.is_absolute():
                image = ROOT / image
            if item.get("time_s") is not None and abs(float(item["time_s"]) - record["time_s"]) > 1e-7:
                raise ValueError("Detail figure time differs from actual primary history")
            record["image"] = copy_asset(image, OUT / "figures/positions" / image.name)
            for ext in ("pdf", "svg"):
                source = Path(item[ext]) if item.get(ext) else image.with_suffix("." + ext)
                if not source.is_absolute():
                    source = ROOT / source
                record[ext] = copy_asset(source, OUT / "figures/positions" / source.name)
    figures = []
    for stem, title, category, caption in FIGURES:
        if not (ROOT / "图件" / (stem + ".png")).exists():
            continue
        figures.append({"title": title, "category": category, "caption": caption, **{
            ext: copy_asset(ROOT / "图件" / (stem + "." + ext), OUT / "figures" / (stem + "." + ext)) for ext in ("png", "pdf", "svg")}})
    registry = read_json(ROOT / "formal134/registry.json")
    positions = []
    for job in registry["cases"]:
        cfg = read_json(Path(job["config"]))
        formal = hydraulic_record(job["case_id"], Path(job["output"]))
        formal["status_label"] = "正式：" + ("待计算" if formal["status"] == "pending" else formal["status_label"])
        positions.append({"id": job["case_id"], "u_m": job["u_m"], "md_m": cfg.get("scan_metadata", {}).get("approximate_MD_m"),
                          "synthetic": bool(job.get("contains_synthetic_extension_in_domain")), "formal": formal,
                          "pilots": [r for r in pilots if r["position_id"] == job["case_id"]]})
    supplements = []
    for name in ("u020_layered_dt025",):
        folder = ROOT / "runs" / name
        if folder.exists():
            supplements.append(hydraulic_record(name, folder))
    data = {"generated": datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S"),
            "formal_started": (ROOT / "formal134/launch.json").exists(),
            "formal_completed": sum(p["formal"]["passed"] for p in positions),
            "positions": positions, "pilots": pilots, "figures": figures, "supplements": supplements,
            "scope": "Current 120s campaign snapshot. Incomplete states are diagnostics; historical 90s results are not substituted."}
    assert len(positions) == 134 and len({p["id"] for p in positions}) == 134
    serialized = json.dumps(data, ensure_ascii=False, indent=2)
    (OUT / "data/gallery_data.json").write_text(serialized, "utf-8")
    (OUT / "assets/data.js").write_text("window.B106_DATA=" + serialized.replace("</", "<\\/") + ";\n", "utf-8")
    (OUT / "assets/gallery.css").write_text(CSS, "utf-8")
    (OUT / "assets/gallery.js").write_text(JS, "utf-8")
    (OUT / "index.html").write_text(shell("长7 B106 · 120秒模拟图集", "overview", OVERVIEW), "utf-8")
    (OUT / "profiles_134/index.html").write_text(shell("长7 B106 · 134位置图件与结果", "detail", DETAIL), "utf-8")
    failure_text = (ROOT / "先导失效原因说明.md").read_text("utf-8") if (ROOT / "先导失效原因说明.md").exists() else "本轮先导失效原因仍在核查，详见主先导结果与数值边界说明。"
    failure_html = '<section class="detail-hero"><p class="eyebrow">数值诊断 / 来源说明</p><h1>先导为什么失败</h1><p class="intro">以下为当前保存的原因说明；待验证的假设不作为已证明根因。</p></section><article class="prose">' + render_notes(failure_text) + '<p><a href="data/先导失效原因说明.md">下载原说明 Markdown</a></p></article>'
    # This explanatory page has no gallery controls and therefore no interaction script.
    failure_page = shell("B106 · 先导失效原因说明", "notes", failure_html)
    failure_page = failure_page.replace('<script src="assets/gallery.js"></script>', '<script>document.querySelectorAll("[data-generated]").forEach(e=>e.textContent=window.B106_DATA.generated);</script>')
    (OUT / "failure_notes.html").write_text(failure_page, "utf-8")
    for source, name in (("README.md", "本轮成果说明.md"), ("数值边界与下游接口说明.md", "数值边界与下游接口说明.md"),
                         ("productivity/paired_results.csv", "paired_results.csv"),
                         ("运行记录/134组模拟实时记录.md", "134组模拟实时记录_生成时快照.md"),
                         ("先导失效原因说明.md", "先导失效原因说明.md"),
                         ("注液排量与滤失闭合判断.md", "注液排量与滤失闭合判断.md"),
                         ("运行记录/注液排量与滤失闭合判断.json", "运行记录/注液排量与滤失闭合判断.json"),
                         ("运行记录/排量与闭合文献_Zotero回读.json", "运行记录/排量与闭合文献_Zotero回读.json"),
                         ("运行记录/失效原因证据索引_20261111.json", "失效原因证据索引.json")):
        copy_asset(ROOT / source, OUT / "data" / name)
    fields = ["case_id", "position_id", "scenario", "status", "status_label", "time_s", "injection_duration_s", "total_input_m3",
              "pumped_since_seed_m3", "leakoff_m3", "volume_m3", "length_m", "height_m", "max_aperture_mm", "mass_relative_error"]
    with (OUT / "data/先导汇总.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore"); writer.writeheader(); writer.writerows(pilots)
    with (OUT / "data/134位置索引.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["position_id", "u_m", "approximate_MD_m", "formal_status", "pilot_summary", "synthetic_extension_in_domain"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for p in positions:
            writer.writerow({"position_id": p["id"], "u_m": p["u_m"], "approximate_MD_m": p["md_m"], "formal_status": p["formal"]["status_label"],
                             "pilot_summary": "; ".join(f"{r['scenario']} {r['time_s']}s {r['status_label']}" for r in p["pilots"]),
                             "synthetic_extension_in_domain": p["synthetic"]})
    manifest = {"generated": data["generated"], "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "source_files": [{"path": path, "sha256": digest} for path, digest in sorted(SOURCES.items())],
                "output_files": [{"path": p.relative_to(OUT).as_posix(), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
                                 for p in sorted(OUT.rglob("*")) if p.is_file() and p.name not in ("manifest.json", "validation.json") and "validation" not in p.relative_to(OUT).parts],
                "historical_90s_figures_used": False,
                "layout_references": [{"path": str(REFERENCE / rel), "sha256": hashlib.sha256((REFERENCE / rel).read_bytes()).hexdigest(),
                                       "purpose": "Structure/navigation reference only; historical simulation figures not imported."}
                                      for rel in ("index.html", "profiles_134/index.html")]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), "utf-8")
    links = 0
    for file in (OUT / "index.html", OUT / "profiles_134/index.html", OUT / "failure_notes.html"):
        parser = LocalLinks(); parser.feed(file.read_text("utf-8"))
        for ref in parser.links:
            target = urlsplit(ref)
            if target.scheme or not target.path:
                continue
            resolved = (file.parent / unquote(target.path)).resolve()
            assert resolved.is_file(), (file, ref)
            resolved.relative_to(OUT.resolve()); links += 1
    for fig in figures:
        for key in ("png", "pdf", "svg"):
            if fig[key]:
                assert (OUT / fig[key]).is_file(); links += 1
    for record in pilots:
        for key in ("image", "pdf", "svg", "downstream_image"):
            if record[key]:
                assert (OUT / record[key]).is_file(); links += 1
    validation = {"generated": data["generated"], "passed": True, "local_links_checked": links, "position_count": len(positions),
                  "primary_pilots": len(pilots), "primary_passed": sum(r["passed"] for r in pilots),
                  "formal_passed": data["formal_completed"], "figures": len(figures), "detail_figures": sum(bool(r["image"]) for r in pilots),
                  "file_protocol_supported": "All scripts/data/images use local relative paths; no fetch or external dependency.",
                  "interaction_logic_receipt": "validation/interaction_logic.json",
                  "browser_interaction_verified": False,
                  "scope": "Static assets/data and separate pure-JavaScript logic checks. Browser navigation to local file URLs was disallowed by the parent tool; no alternative browser/server was used."}
    (OUT / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(validation, ensure_ascii=False))


if __name__ == "__main__":
    build()
