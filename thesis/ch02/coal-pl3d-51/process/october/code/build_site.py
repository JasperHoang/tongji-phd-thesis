"""Build a file://-compatible, self-contained viewer from the saved scan index.

This module does not run the hydraulic fracture solver or create fracture data.
All figure/data paths are relative to the delivery directory. It deliberately
retains failed, partial and pending cases instead of manufacturing results.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import html
import json
import math
import os
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


ROOT = Path(__file__).resolve().parents[1]


def escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def fmt(value: Any, digits: int = 2) -> str:
    result = number(value)
    if result is None:
        return "—"
    if result != 0 and (abs(result) >= 1e6 or abs(result) < 10 ** (-digits)):
        return f"{result:.3g}"
    return f"{result:,.{digits}f}"


def local_timestamp(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value[:19]
    if parsed.tzinfo is None:
        return value[:19]
    return parsed.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M") + " · UTC+8"


def relative_path(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.replace("\\", "/")
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc or value.startswith("/"):
        return None
    if any(part == ".." for part in Path(parsed.path).parts):
        return None
    return value


def existing_path(root: Path, value: Any) -> str | None:
    path = relative_path(value)
    if path and (root / urlsplit(path).path).is_file():
        return asset_version(root, path)
    return None


def asset_version(root: Path, value: Any) -> str | None:
    """Use each image's own saved-file identity to invalidate file:// caches."""
    path = relative_path(value)
    if path is None:
        return None
    parsed = urlsplit(path)
    target = root / parsed.path
    if target.suffix.lower() not in {".png", ".svg", ".gif"} or not target.is_file():
        return path
    stat = target.stat()
    version = f"{stat.st_mtime_ns:x}-{stat.st_size:x}"
    query = [(key, value) for key, value in parse_qsl(parsed.query) if key != "v"]
    query.append(("v", version))
    return urlunsplit(("", "", parsed.path, urlencode(query), parsed.fragment))


def asset_suffix(path: str) -> str:
    return Path(urlsplit(path).path).suffix.lower()


def display_target(case: dict[str, Any], metadata: dict[str, Any]) -> float | None:
    if metadata.get("time_display_mode") == "elapsed_from_seed":
        value = number(metadata.get("target_injection_duration_s"))
        if value is not None:
            return value
    for source, key in ((case, "target_injection_duration_s"), (case, "target_time_s"),
                        (metadata, "target_injection_duration_s"), (metadata, "target_time_s")):
        if (value := number(source.get(key))) is not None:
            return value
    return None


def nominal_target_volume(case: dict[str, Any], metadata: dict[str, Any]) -> float | None:
    rate, target = case_rate(case, metadata), display_target(case, metadata)
    if rate is not None and target is not None:
        return rate * target
    for source in (case, metadata):
        for key in ("nominal_Q_target_volume_m3", "nominal_injected_volume_m3"):
            if (value := number(source.get(key))) is not None:
                return value
    return None


def optional_artifacts(root: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Expose only saved assets; absent animation/composite files create no links."""
    sections: list[str] = []
    navigation: list[str] = []
    paths: list[str] = []
    links: list[str] = []
    stress = existing_path(root, metadata.get("stress_field_figure"))
    if stress:
        paths.append(stress)
        scales = metadata.get("stress_correlation_x_depth_m")
        scale_text = "相关尺度按本次场参数"
        if isinstance(scales, (list, tuple)) and len(scales) == 2:
            scale_text = f"目标相关尺度：水平 {fmt(scales[0], 1)} m / 深度 {fmt(scales[1], 1)} m"
        sd = number(metadata.get("stress_residual_population_sd_mpa"))
        if sd is not None:
            scale_text += f"；标称残差标准差 {fmt(sd, 2)} MPa"
        shared_note = (
            "所有起裂位置共享同一冻结二维应力场，同一物理位置不随射孔点重新抽样或重新标准化。"
            if metadata.get("field_is_shared_across_cases") is True
            else "场复用方式以本次参数文件为准。"
        )
        source_links = []
        for key, label in (("stress_field", "二维场 NPZ"), ("stress_field_metadata", "应力场参数")):
            if (path := existing_path(root, metadata.get(key))):
                paths.append(path)
                source_links.append(f'<a href="{escape(path)}" target="_blank" rel="noopener">{label} ↗</a>')
        navigation.append('<a href="#stress-field">二维应力场</a>')
        sections.append(
            '<section id="stress-field" aria-labelledby="stress-heading"><div class="section-head">'
            '<h3 id="stress-heading">共享二维非均质应力场</h3><span class="muted">固定背景 · 跨位置比较</span></div>'
            f'<figure class="overview-card artifact-media"><a href="{escape(stress)}" target="_blank" rel="noopener">'
            f'<img src="{escape(stress)}" loading="lazy" alt="本次主批使用的共享二维非均质闭合应力场"></a>'
            f'<figcaption><strong>{escape(scale_text)}</strong><br>{escape(shared_note)}'
            '分层应力基线保留层界跳变，细尺度残差属于合成情景，非新增实测分辨率。'
            f'<div class="downloads">{"".join(source_links)}</div></figcaption></figure></section>'
        )

    target = display_target({}, metadata)
    gif = existing_path(root, metadata.get("depth_sweep_gif"))
    if not gif and target is not None:
        gif = existing_path(root, f"depth_sweep/Coal_150m_3m_{target:g}s_Layered_Depth.gif")
    composite_value = metadata.get("composite_figure")
    explicit: list[Any] = [metadata.get("composite_figure_png"), metadata.get("composite_figure_page")]
    if isinstance(composite_value, dict):
        explicit.extend(composite_value.get(key) for key in ("png", "svg", "pdf", "page"))
    else:
        explicit.append(composite_value)
    formal_stem = "composite_figure/outputs/煤层51位置_非均质应力_缝长缝高综合图"
    formal_files = {f"{formal_stem}.{suffix}" for suffix in ("png", "svg", "pdf")}
    render_meta_path = relative_path(metadata.get("composite_render_metadata")) or "composite_figure/outputs/render_metadata.json"
    try:
        render_metadata = json.loads((root / urlsplit(render_meta_path).path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        render_metadata = {}
    formal_complete = isinstance(render_metadata, dict) and all(
        render_metadata.get(key) is value for key, value in (
            ("passed", True), ("all_required_positions_completed", True), ("smoke_test", False)
        )
    )
    if formal_complete and target is not None:
        rendered_target = number(render_metadata.get("target_injection_duration_s", render_metadata.get("target_time_s")))
        formal_complete = rendered_target is not None and abs(rendered_target - target) <= 1e-6

    def publishable_composite(value: Any) -> str | None:
        path = existing_path(root, value)
        if not path:
            return None
        parts = Path(urlsplit(path).path).parts
        if any(part.lower() in {"verification", "reference", "references", "example", "examples", "mock",
                                "templates", "template", "test", "tests", "qa"}
               or "smoke" in part.lower() for part in parts):
            return None
        if (urlsplit(path).path in formal_files or target is not None) and not formal_complete:
            return None
        declared_files = render_metadata.get("figure_files") if isinstance(render_metadata, dict) else None
        if target is not None and isinstance(declared_files, dict) and Path(urlsplit(path).path).name not in declared_files:
            return None
        return path

    explicit_paths = [path for value in explicit if (path := publishable_composite(value))]
    legacy_formal_paths = [path for suffix in ("png", "svg", "pdf")
                           if formal_complete and (path := publishable_composite(f"{formal_stem}.{suffix}"))]
    composite_paths = explicit_paths + legacy_formal_paths if target is not None else legacy_formal_paths + explicit_paths
    folder = root / "composite_figure"
    if folder.is_dir():
        candidates = [
            path for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in {".png", ".svg", ".pdf"}
            and any(token in path.stem.lower() for token in ("length_height", "coal_composite", "combined", "width_height"))
            and not any(token in path.stem.lower() for token in ("reference", "example", "mock", "template", "test"))
            and not any(part.lower() in {"reference", "references", "example", "examples", "mock", "templates", "template", "test", "tests", "qa"}
                        for part in path.relative_to(folder).parts[:-1])
        ]
        suffix_order = {".png": 0, ".svg": 1, ".pdf": 2}
        names = ("length_height", "coal_composite", "combined", "width_height")
        candidates.sort(key=lambda path: (next((i for i, token in enumerate(names) if token in path.stem.lower()), 9),
                                           suffix_order[path.suffix.lower()], len(path.stem), path.name))
        composite_paths.extend(path for candidate in candidates
                               if (path := publishable_composite(candidate.relative_to(root).as_posix())))
    if (page := publishable_composite("composite_figure/index.html")):
        composite_paths.append(page)
    composite_paths = list(dict.fromkeys(composite_paths))
    composite_image = next((path for path in composite_paths if asset_suffix(path) in {".png", ".svg"}), None)
    media_items = []
    if gif:
        paths.append(gif)
        links.append(f'<a href="{escape(gif)}" target="_blank" rel="noopener">逐深度裂缝 GIF</a>')
        media_items.append(
            f'<figure class="overview-card artifact-media"><a href="{escape(gif)}" target="_blank" rel="noopener">'
            f'<img src="{escape(gif)}" loading="lazy" alt="按起裂深度排列的煤层裂缝结果动画"></a>'
            '<figcaption><strong>逐深度裂缝扫掠</strong> · 按起裂位置切换独立工况结果；'
            '不是同一条裂缝随时间生长。帧定义、保存时刻及未完成工况处理以动画附带说明为准。'
            f'<div class="downloads"><a href="{escape(gif)}" target="_blank" rel="noopener">打开原始 GIF ↗</a></div></figcaption></figure>'
        )
    if composite_paths:
        paths.extend(composite_paths)
        first = composite_image or composite_paths[0]
        links.append(f'<a href="{escape(first)}" target="_blank" rel="noopener">三联综合图</a>')
        image_html = (
            f'<a href="{escape(composite_image)}" target="_blank" rel="noopener">'
            f'<img src="{escape(composite_image)}" loading="lazy" alt="煤层裂缝缝长缝高与分布三联综合图"></a>'
            if composite_image else ""
        )
        file_links_parts = []
        for path in composite_paths:
            stem = Path(urlsplit(path).path).stem.lower()
            label = "缝长–缝高 " if "length_height" in stem or "缝长缝高" in stem else "缝宽–缝高 " if "width_height" in stem else ""
            label += "说明页" if asset_suffix(path) == ".html" else asset_suffix(path)[1:].upper()
            file_links_parts.append(f'<a href="{escape(path)}" target="_blank" rel="noopener">{label} ↗</a>')
        file_links = "".join(file_links_parts)
        media_items.append(
            f'<figure class="overview-card artifact-media">{image_html}<figcaption><strong>三联小提琴综合图</strong> · '
            '指标定义、统计范围与未完成工况处理以图注为准。'
            f'<div class="downloads">{file_links}</div></figcaption></figure>'
        )
    if media_items:
        navigation.append('<a href="#scan-media">深度动画与综合图</a>')
        sections.append(
            '<section id="scan-media" aria-labelledby="media-heading"><div class="section-head">'
            '<h3 id="media-heading">深度动画与综合图</h3><span class="muted">已生成文件 · 可直接打开</span></div>'
            f'<div class="overview-grid">{"".join(media_items)}</div></section>'
        )

    archive = existing_path(root, "archive_q010_view/index.html") or existing_path(root, "index_q010_archive.html")
    history_html = ""
    if archive:
        paths.append(archive)
        navigation.append('<a href="#history">历史排量图集</a>')
        links.append(f'<a href="{escape(archive)}" target="_blank" rel="noopener">历史 0.6 m³/min 图集</a>')
        current = number(metadata.get("injection_rate_m3_s"))
        current_text = f"当前主批 {fmt(current * 60, 2)} m³/min" if current is not None else "当前主批"
        history_html = (
            '<section id="history" aria-labelledby="history-heading"><div class="section-head">'
            '<h3 id="history-heading">历史排量图集</h3><span class="muted">历史数据 · 单独保留</span></div>'
            '<div class="overview-card"><p style="margin:0 0 8px"><strong>旧排量 0.6 m³/min（0.01 m³/s）</strong></p>'
            f'<p style="font-size:12px;color:var(--muted);margin:0 0 12px">旧计算状态与图件仅用于追溯，'
            f'与{escape(current_text)}分别归档；不得混入当前主批的完成数或几何统计。</p>'
            f'<a href="{escape(archive)}" target="_blank" rel="noopener">打开历史排量图集 ↗</a></div></section>'
        )
    return {"sections": "".join(sections), "navigation": "".join(navigation),
            "links": "".join(links), "history": history_html,
            "paths": list(dict.fromkeys(paths)), "stress_field": stress,
            "depth_sweep_gif": gif, "composite_files": composite_paths, "archive": archive}


def case_status(case: dict[str, Any]) -> str:
    status = str(case.get("status", "pending")).lower()
    if status in {"completed", "partial", "failed", "pending", "running"}:
        return status
    return "pending"


STATUS_LABELS = {
    "completed": "数值完成",
    "partial": "未完成 / 校验未通过",
    "failed": "计算失败",
    "pending": "等待计算",
    "running": "计算中",
}


def time_mode(case: dict[str, Any], metadata: dict[str, Any]) -> str:
    return str(case.get("time_display_mode") or metadata.get("time_display_mode") or "solver_time")


def injection_duration(case: dict[str, Any], metadata: dict[str, Any]) -> float | None:
    value = number(case.get("injection_duration_s"))
    if value is None and time_mode(case, metadata) == "elapsed_from_seed":
        value = number(case.get("last_time_s"))
    return value


def accepted_time(case: dict[str, Any]) -> float | None:
    value = number(case.get("last_accepted_time_s"))
    return value if value is not None else number(case.get("last_time_s"))


def case_rate(case: dict[str, Any], metadata: dict[str, Any]) -> float | None:
    value = number(case.get("injection_rate_m3_s"))
    return value if value is not None else number(metadata.get("injection_rate_m3_s"))


def pressure_flag(case: dict[str, Any]) -> bool:
    for key in ("negative_fluid_cells", "abs_pnet_gt100mpa_cells", "abs_pnet_gt1000mpa_cells"):
        if (number(case.get(key)) or 0) > 0:
            return True
    values = [number(case.get(key)) for key in ("pnet_min_mpa", "pnet_max_mpa")]
    return any(value is not None and abs(value) > 100 for value in values)


def links_for_case(case: dict[str, Any]) -> str:
    labels = [
        ("figure", "完整裂缝图"),
        ("raw_npz", "原始 NPZ"),
        ("all_cells_csv", "全网格 CSV"),
        ("config", "计算参数"),
        ("pressure_risk_json", "接受步压力风险诊断"),
    ]
    return "".join(
        f'<a href="{escape(path)}" target="_blank" rel="noopener">{label} ↗</a>'
        for key, label in labels
        if (path := relative_path(case.get(key)))
    )


def normalise_document(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("summary.json must contain a cases list")
    metadata = data.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("summary metadata must be an object")
    cases = data["cases"]
    if any(not isinstance(case, dict) for case in cases):
        raise ValueError("each case must be an object")
    identifiers = [str(case.get("case_id", "")) for case in cases]
    if any(not identifier for identifier in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("case_id values must be nonempty and unique")
    cases = sorted((dict(case) for case in cases), key=lambda case: number(case.get("injection_depth_m")) or 0)
    expected = display_target({}, metadata)
    if metadata.get("time_display_mode") == "elapsed_from_seed" and expected is not None:
        for case in cases:
            if case_status(case) != "completed":
                continue
            declared = next((value for key in ("target_injection_duration_s", "requested_injection_duration_s", "target_time_s")
                             if (value := number(case.get(key))) is not None), None)
            actual = injection_duration(case, metadata)
            solver_target, seed = number(case.get("solver_target_time_s")), number(case.get("seed_time_s"))
            mismatch = declared is None or abs(declared - expected) > 1e-6 or actual is None or abs(actual - expected) > 1e-6
            mismatch = mismatch or (solver_target is not None and seed is not None and abs(solver_target - seed - expected) > 1e-6)
            if mismatch:
                case["renderer_reported_status"] = case["status"]
                case["status"] = "partial"
                reason = f"本例声明目标或实际保存终态与当前注液{fmt(expected, 0)}s不一致，不能计为本次完成结果"
                case["web_target_validation_reason"] = reason
                flags = list(case.get("quality_flags") or [])
                if reason not in flags:
                    flags.append(reason)
                case["quality_flags"] = flags
    return {"metadata": metadata, "cases": cases}


CSS = r"""
:root{--nav:#112c3a;--nav2:#1d4050;--paper:#f5f5ef;--card:#fff;--ink:#18323d;--muted:#5e727a;--line:#d7dfdd;--accent:#147b86;--accent2:#b55d30;--good:#227960;--bad:#b03a34;--warning:#8c5a17;--radius:7px;color-scheme:light}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font-family:"Microsoft YaHei UI","Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-size:14px;line-height:1.7}a{color:var(--accent);text-underline-offset:3px}button,input,select{font:inherit}button,a,input,select{touch-action:manipulation}button{cursor:pointer}button:disabled{cursor:default;opacity:.4}button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #efb04e;outline-offset:3px}button,select{border:1px solid var(--line);border-radius:5px;background:#fff;color:var(--ink);padding:8px 12px}button:hover:not(:disabled){border-color:var(--accent);background:#edf6f5}.hidden,[hidden]{display:none!important}
.shell{display:grid;grid-template-columns:238px minmax(0,1fr);min-height:100vh}.side{position:sticky;top:0;height:100vh;background:var(--nav);color:#dae9e9;padding:30px 23px;display:flex;flex-direction:column;overflow:auto}.wordmark{letter-spacing:.2em;font-family:"Bahnschrift","Trebuchet MS",sans-serif;font-size:10px;color:#9bb8bf}.side h1{font-size:24px;line-height:1.5;font-weight:600;margin:16px 0 6px;letter-spacing:.03em}.side .sub{font-size:12px;color:#adc4c9;margin:0 0 28px}.side nav{border-top:1px solid #46616c;padding-top:20px;display:grid;gap:7px}.side nav a{color:#d8e8e8;text-decoration:none;border-radius:4px;padding:8px 10px}.side nav a:first-child,.side nav a:hover{background:var(--nav2);color:#fff}.side-data{margin-top:30px;display:grid;gap:15px}.side-data label{display:block;color:#93b2bc;font-size:10px;letter-spacing:.12em;text-transform:uppercase}.side-data strong{font-family:"Bahnschrift","Trebuchet MS",sans-serif;font-size:19px;font-weight:400;color:#fff}.side-bottom{margin-top:auto;padding-top:32px;font-size:11px;line-height:1.8;color:#9fbac0}.side-bottom a{color:#d5e6e7}.main{min-width:0;padding:32px 40px 45px;max-width:1800px;width:100%;margin:auto}.topline{display:flex;justify-content:space-between;gap:20px;align-items:flex-start;border-bottom:1px solid var(--line);padding-bottom:20px}.eyebrow{font-family:"Bahnschrift","Trebuchet MS",sans-serif;letter-spacing:.15em;color:var(--accent);font-size:11px;text-transform:uppercase}.topline h2{font-size:29px;letter-spacing:.04em;line-height:1.4;margin:8px 0 5px;font-weight:600}.topline p{margin:0;color:var(--muted)}.stamp{font-family:"Bahnschrift","Trebuchet MS",sans-serif;white-space:nowrap;font-size:11px;color:var(--muted);text-align:right}.stamp strong{font-size:24px;color:var(--ink);font-weight:400}.summary-strip{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border:1px solid var(--line);background:#fff;margin:24px 0 18px}.summary-cell{padding:14px 20px;border-right:1px solid var(--line)}.summary-cell:last-child{border-right:0}.summary-cell .value{font:28px/1.3 "Bahnschrift","Trebuchet MS",sans-serif;letter-spacing:.02em}.summary-cell small{display:block;color:var(--muted);font-size:11px}.summary-cell .good{color:var(--good)}.summary-cell .warn{color:var(--warning)}.notice{padding:13px 18px;border-left:3px solid var(--accent2);background:#f8ede1;font-size:12px;line-height:1.8;margin:0 0 25px}.notice strong{color:#854824}.section-head{display:flex;justify-content:space-between;gap:15px;align-items:baseline;margin:24px 0 12px}.section-head h3{font-size:19px;font-weight:600;margin:0}.section-head .muted{color:var(--muted);font-size:12px}.selector{padding:18px 20px;background:#e8eeeb;border:1px solid var(--line);border-bottom:none;border-radius:var(--radius) var(--radius) 0 0}.select-row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.select-row label{font-size:12px;color:var(--muted)}.select-row select{min-width:205px}.select-row .case-counter{margin-left:auto;color:var(--muted);font:12px "Bahnschrift","Trebuchet MS",sans-serif}.slider-row{display:flex;align-items:center;gap:14px;margin-top:13px}.slider-row span{font:11px "Bahnschrift","Trebuchet MS",sans-serif;white-space:nowrap;color:var(--muted)}input[type=range]{width:100%;accent-color:var(--accent);height:20px;cursor:pointer}.viewer{border:1px solid var(--line);background:#fff;border-radius:0 0 var(--radius) var(--radius);overflow:hidden}.viewer-header{display:flex;align-items:center;justify-content:space-between;gap:18px;padding:18px 22px;border-bottom:1px solid var(--line);background:#fbfcf8}.viewer-header h4{margin:0;font-size:20px;font-weight:600}.viewer-header p{margin:3px 0 0;font-size:12px;color:var(--muted)}.status{display:inline-flex;align-items:center;gap:6px;font-size:11px;line-height:1.6;border:1px solid #cbd6d7;border-radius:3px;padding:3px 8px;color:var(--muted);background:#f4f6f4;white-space:nowrap}.status:before{content:"";width:5px;height:5px;border-radius:50%;background:currentColor}.status.completed{background:#edf6ee;color:var(--good);border-color:#b9d8c9}.status.partial{background:#fff3e0;color:var(--warning);border-color:#e5caa2}.status.failed{background:#fff0ed;color:var(--bad);border-color:#e8c0ba}.status.running{color:var(--accent);background:#eaf5f5;border-color:#b6d5d8}.viewer-body{display:grid;grid-template-columns:minmax(0,1fr) 276px}.figure-panel{margin:0;padding:18px;border-right:1px solid var(--line);display:flex;flex-direction:column;min-width:0}.figure-panel .image-link{display:block;text-align:center;background:#fff;min-height:280px}.figure-panel img{max-width:100%;height:auto;max-height:720px;object-fit:contain;vertical-align:middle}.figure-panel figcaption{font-size:11px;color:var(--muted);padding:12px 6px 0}.empty-figure{height:330px;display:flex;flex-direction:column;align-items:center;justify-content:center;background:repeating-linear-gradient(0deg,#fbfcf9,#fbfcf9 23px,#edf0eb 24px),repeating-linear-gradient(90deg,transparent,transparent 23px,#edf0eb 24px);color:var(--muted);text-align:center;padding:30px}.empty-figure strong{font-size:19px;color:var(--ink);font-weight:500}.detail{padding:20px 21px;min-width:0}.detail h5{font-size:12px;font-weight:600;letter-spacing:.04em;margin:0 0 12px}.metric-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px 12px;padding-bottom:18px;border-bottom:1px solid var(--line);margin-bottom:18px}.metric-grid small{display:block;font-size:10px;color:var(--muted)}.metric-grid strong{font:20px/1.5 "Bahnschrift","Trebuchet MS",sans-serif;font-weight:400}.metric-grid strong em{font-style:normal;color:var(--muted);font-size:10px}.detail dl{display:grid;grid-template-columns:1fr auto;gap:7px 10px;font-size:11px;margin:0 0 18px}.detail dt{color:var(--muted)}.detail dd{margin:0;font-family:"Bahnschrift","Trebuchet MS",sans-serif;text-align:right;overflow-wrap:anywhere}.quality-note{font-size:11px;line-height:1.75;padding:10px 12px;background:#f5f7f3;border-left:2px solid #a6bdb9;overflow-wrap:anywhere}.quality-note.flagged{background:#fff2e6;border-left-color:#bb7b34;color:#7a501d}.downloads{display:flex;flex-wrap:wrap;gap:8px 12px;font-size:11px;margin-top:15px}.downloads a{text-decoration:none;border-bottom:1px solid #b2ced0}.frame-tools{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px;font-size:11px;color:var(--muted)}.frame-tools select{padding:4px 8px;min-width:130px}.overview-grid{display:grid;grid-template-columns:1fr;gap:18px}.overview-card{margin:0;background:#fff;border:1px solid var(--line);border-radius:var(--radius);padding:18px}.overview-card img{width:100%;height:auto;display:block}.overview-card figcaption{font-size:12px;color:var(--muted);margin-top:10px}.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:14px 0 18px}.controls input[type=search]{padding:9px 12px;border:1px solid var(--line);border-radius:5px;min-width:230px;background:#fff}.filters{display:flex;gap:5px;flex-wrap:wrap}.filters button{font-size:11px;padding:7px 11px}.filters button[aria-pressed=true]{background:var(--nav2);border-color:var(--nav2);color:#fff}.result-count{margin-left:auto;color:var(--muted);font-size:12px}.case-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:17px}.case-card{min-width:0;border:1px solid var(--line);border-radius:var(--radius);background:#fff;overflow:hidden;transition:box-shadow .18s,border-color .18s}.case-card:hover{border-color:#87acaf;box-shadow:0 6px 19px #183b4810}.card-top{padding:14px 16px;display:flex;justify-content:space-between;gap:10px;align-items:flex-start}.case-card h4{font-size:16px;line-height:1.4;margin:0}.case-card h4 button{border:0;padding:0;background:none;font:inherit;font-weight:600;text-align:left;color:var(--ink);cursor:pointer}.case-card h4 button:hover{color:var(--accent);background:none}.case-id{font:10px "Bahnschrift","Trebuchet MS",sans-serif;color:var(--muted);display:block;margin-top:5px}.card-image{display:block;border-top:1px solid #edf0ed;border-bottom:1px solid #edf0ed;background:#fff;aspect-ratio:1.35;overflow:hidden;text-align:center}.card-image img{width:100%;height:100%;object-fit:contain;vertical-align:middle}.card-image .card-empty{height:100%;display:flex;align-items:center;justify-content:center;background:#f4f6f1;color:var(--muted);font-size:12px}.card-body{padding:12px 16px 16px}.card-metrics{font-size:11px;line-height:1.9;margin:0;color:#3e5b66}.card-quality{font-size:10px;line-height:1.65;margin:8px 0 0;color:var(--muted)}.card-quality.flagged{color:#965c24}.card-links{display:flex;gap:13px;margin-top:11px;font-size:10px;flex-wrap:wrap}.card-links a{text-decoration:none}.no-results{padding:35px;text-align:center;color:var(--muted);border:1px dashed var(--line)}.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:var(--radius);margin-top:18px;background:#fff}.result-table{width:100%;border-collapse:collapse;font-size:11px;font-variant-numeric:tabular-nums;white-space:nowrap}.result-table th{background:#edf1ec;font-weight:500;text-align:right;color:#3b5b66;padding:11px 12px;border-bottom:1px solid var(--line)}.result-table td{padding:9px 12px;text-align:right;border-bottom:1px solid #edf0ed}.result-table th:first-child,.result-table td:first-child{text-align:left;position:sticky;left:0;background:#fff}.result-table th:first-child{background:#edf1ec}.result-table tr:last-child td{border:0}.result-table button{border:0;padding:0;background:none;color:var(--accent);font:inherit}.method{margin-top:18px;display:grid;grid-template-columns:1.2fr 1fr;gap:30px;padding:24px;background:#eaf0eb;border-top:2px solid #769b99}.method h4{font-size:13px;margin:0 0 8px}.method p,.method li{font-size:12px;color:#4d666d;margin:0 0 7px}.method ul{padding-left:18px;margin:0}.footer{display:flex;justify-content:space-between;gap:20px;border-top:1px solid var(--line);padding-top:20px;margin-top:30px;font-size:11px;color:var(--muted)}.footer nav{display:flex;gap:16px;flex-wrap:wrap}noscript .notice{margin-top:20px}
.artifact-media img{max-height:820px;object-fit:contain;background:#fff}
.shell:not(.show-progress) .progress-content{display:none}.overview-final-pending{padding:17px 20px;border:1px dashed #b8c8c3;color:var(--muted);font-size:12px;background:#f0f4ef}.shell.show-progress .overview-final-pending{display:none}
.final-goal{border:1px solid #8aafaa;border-left:5px solid var(--accent);background:#e8f2ed;padding:17px 21px;margin:0 0 18px;display:flex;justify-content:space-between;gap:18px;align-items:center}.final-goal strong{display:block;font-size:23px;font-weight:600;letter-spacing:.03em;color:#174d4d}.final-goal p{margin:3px 0 0;font-size:12px;color:#45696b}.final-goal .goal-state{font-size:13px;font-weight:600;color:#315b60;text-align:right}.progress-option{display:flex;gap:9px;align-items:center;border-top:1px solid #cbd8d0;margin-top:14px;padding-top:12px;font-size:12px;color:#4c696d;cursor:pointer}.progress-option input{width:16px;height:16px;accent-color:var(--accent);margin:0}.wait-for-final{display:none;font-size:12px;color:var(--muted);padding:8px 0}.shell:not(.show-progress) .case-card:not([data-status="completed"]) .progress-content{display:none}.shell:not(.show-progress) .case-card:not([data-status="completed"]) .wait-for-final{display:block}
@media(min-width:1600px){.case-grid{grid-template-columns:repeat(4,minmax(0,1fr))}}
@media(max-width:1250px){.main{padding:27px}.shell{grid-template-columns:205px minmax(0,1fr)}.side{padding:25px 18px}.case-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.viewer-body{grid-template-columns:minmax(0,1fr) 238px}.detail{padding:18px 15px}}
@media(max-width:930px){.shell{display:block}.side{position:static;height:auto;padding:20px 26px;display:grid;grid-template-columns:1fr auto;gap:10px 22px}.side h1{font-size:22px;margin:5px 0}.side .sub{margin:0}.wordmark{font-size:9px}.side nav{border:0;padding:0;display:flex;align-items:center;flex-wrap:wrap;justify-content:flex-end}.side nav a{padding:6px 10px;font-size:12px}.side-data{display:none}.side-bottom{display:none}.main{padding:25px}.viewer-body{grid-template-columns:minmax(0,1fr) 250px}.topline h2{font-size:25px}}
@media(max-width:650px){.side{display:block;padding:18px 20px}.side nav{justify-content:flex-start;margin-top:12px;gap:4px}.side nav a{padding:5px 8px}.main{padding:20px 16px}.topline{display:block;padding-bottom:17px}.topline h2{font-size:24px}.stamp{display:none}.summary-strip{grid-template-columns:1fr 1fr;margin-top:20px}.summary-cell{padding:13px 16px;border-bottom:1px solid var(--line)}.summary-cell:nth-child(2){border-right:0}.summary-cell:nth-child(n+3){border-bottom:0}.summary-cell .value{font-size:25px}.viewer-body{display:block}.figure-panel{border-right:0;border-bottom:1px solid var(--line);padding:12px}.figure-panel .image-link{min-height:120px}.viewer-header{padding:15px}.viewer-header h4{font-size:18px}.detail{padding:18px}.metric-grid{grid-template-columns:repeat(3,1fr)}.detail dl{grid-template-columns:1fr auto}.selector{padding:13px}.select-row{gap:8px}.select-row select{min-width:0;flex:1}.select-row button{padding:7px 9px}.select-row .case-counter{width:100%;margin-left:0}.case-grid{grid-template-columns:1fr}.controls{align-items:stretch}.controls input[type=search]{width:100%;min-width:0}.result-count{margin-left:0}.section-head{align-items:flex-start}.section-head .muted{max-width:45%;text-align:right}.method{grid-template-columns:1fr;padding:20px;gap:18px}.footer{display:block}.footer nav{margin-top:12px}.frame-tools{gap:6px}.notice{font-size:11px;padding:12px}.card-image{aspect-ratio:1.35}.empty-figure{height:230px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}*{transition:none!important}}
@media(max-width:650px){.final-goal{display:block;padding:15px}.final-goal strong{font-size:20px}.final-goal .goal-state{text-align:left;margin-top:10px}.progress-option{align-items:flex-start}}
@media print{.side,.controls,.selector,.downloads,.filters,.footer nav{display:none!important}.shell{display:block}.main{padding:0;max-width:none}.case-grid{grid-template-columns:1fr 1fr}.case-card{break-inside:avoid}.viewer-body{grid-template-columns:1fr 240px}.notice{border:1px solid #999}.summary-strip{margin-top:15px}a{color:inherit;text-decoration:none}}
"""


SCRIPT = r"""
'use strict';
const MODEL=JSON.parse(document.getElementById('scan-data').textContent);
const CASES=MODEL.cases, META=MODEL.metadata;
let selected=0, filter='completed', showProgress=false;
const $=id=>document.getElementById(id);
const N=v=>(v===null||v===undefined||v===''||typeof v==='boolean'||!Number.isFinite(Number(v)))?null:Number(v);
const fmt=(v,d=2)=>{let n=N(v);if(n===null)return '—';if(n!==0&&(Math.abs(n)>=1e6||Math.abs(n)<10**(-d)))return n.toExponential(2);return n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});};
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function localPath(v){if(typeof v!=='string'||!v||/^(?:[a-z][a-z0-9+.-]*:|\/|\\)/i.test(v))return null;let s=v.replace(/\\/g,'/');return s.split('/').some(p=>p==='..')?null:s;}
const labels={completed:'数值完成',partial:'未完成 / 校验未通过',failed:'计算失败',pending:'等待计算',running:'计算中'};
function state(c){return Object.hasOwn(labels,c.status)?c.status:'pending';}
function elapsed(c){return (c.time_display_mode??META.time_display_mode??'solver_time')==='elapsed_from_seed';}
function timeLabel(c){return elapsed(c)?'注液时长':'求解器时刻';}
function duration(c){return N(c.injection_duration_s)??(elapsed(c)?N(c.last_time_s):null);}
function solverTime(c){return N(c.solver_time_s)??(!elapsed(c)?N(c.last_time_s):null);}
function acceptedTime(c){return N(c.last_accepted_time_s)??N(c.last_time_s);}
function rate(c){return N(c.injection_rate_m3_s??META.injection_rate_m3_s);}
function targetTime(c={}){return (META.time_display_mode==='elapsed_from_seed'?N(META.target_injection_duration_s):null)??N(c.target_injection_duration_s)??N(c.target_time_s)??N(META.target_injection_duration_s)??N(META.target_time_s);}
function nominalVolume(c){return rate(c)!==null&&targetTime(c)!==null?rate(c)*targetTime(c):N(c.nominal_Q_target_volume_m3)??N(c.nominal_injected_volume_m3)??N(META.nominal_Q_target_volume_m3)??N(META.nominal_injected_volume_m3);}
function goal(c){return `${elapsed(c)?'实际注液':'求解器时刻'}${fmt(targetTime(c),0)}s`;}
function flagged(c){return ['negative_fluid_cells','abs_pnet_gt100mpa_cells','abs_pnet_gt1000mpa_cells'].some(k=>(N(c[k])??0)>0)||['pnet_min_mpa','pnet_max_mpa'].some(k=>N(c[k])!==null&&Math.abs(N(c[k]))>100);}
function badge(c){let s=state(c);return `<span class="status ${s}">${labels[s]}</span>`;}
function quality(c){
 let messages=[];
 if((N(c.negative_fluid_cells)??0)>0)messages.push(`负流体压力变量 ${fmt(c.negative_fluid_cells,0)} 格`);
 if((N(c.abs_pnet_gt1000mpa_cells)??0)>0)messages.push(`|净压| > 1000 MPa：${fmt(c.abs_pnet_gt1000mpa_cells,0)} 格`);
 else if((N(c.abs_pnet_gt100mpa_cells)??0)>0)messages.push(`|净压| > 100 MPa：${fmt(c.abs_pnet_gt100mpa_cells,0)} 格`);
 else if(flagged(c))messages.push('净压力极值触发 100 MPa 描述性标记');
 const extra=Array.isArray(c.quality_flags)?c.quality_flags:[];
 extra.filter(v=>typeof v==='string'&&v).forEach(v=>{if(!messages.includes(v))messages.push(v)});
 if(c.failure_reason)messages.push(String(c.failure_reason));
 if(!messages.length){if(state(c)==='pending')messages.push('尚无求解结果');else if(N(c.pnet_min_mpa)===null||N(c.negative_fluid_cells)===null)messages.push('压力诊断数据未完整保存');else messages.push('未触发所列终态压力标记');}
 return messages.join('；');
}
function downloads(c){let defs=[['figure','完整裂缝图'],['raw_npz','原始 NPZ'],['all_cells_csv','全网格 CSV'],['config','计算参数'],['pressure_risk_json','接受步压力风险诊断']];return defs.filter(([k])=>localPath(c[k])).map(([k,t])=>`<a href="${esc(localPath(c[k]))}" target="_blank" rel="noopener">${t} ↗</a>`).join('');}
function setImage(c,frame=null){
 const path=localPath(frame?.figure??c.figure), link=$('detail-image-link'), img=$('detail-image'), empty=$('detail-empty');
 if(path){link.hidden=false;empty.hidden=true;link.href=path;img.alt=`起裂深度 ${fmt(c.injection_depth_m,1)} m，${timeLabel(c)} ${fmt(frame?.time_s??c.last_time_s,3)} s 的裂缝开度图`;img.src=path;}
 else{link.hidden=true;empty.hidden=false;img.removeAttribute('src');$('empty-status').textContent=labels[state(c)];$('empty-message').textContent=state(c)==='pending'?'该位置尚无已保存裂缝场。':(c.failure_reason||'该位置没有可显示的全场图。');}
 const rawTime=frame?(N(frame.solver_time_s)??(!elapsed(c)?N(frame.time_s):null)):solverTime(c);
 const frontNote=META.partial_cell_rendering?'部分占据单元按已保存前缘边界裁剪，开度不再乘或除占据率。':'';
 const intermediate=state(c)!=='completed'||(frame&&N(frame.time_s)!==null&&targetTime(c)!==null&&N(frame.time_s)<targetTime(c)-1e-6);
 const stageNote=intermediate?`实际计算进度，非${goal(c)}终态。`:`${goal(c)}终态。`;
 const acceptedNote=showProgress?`当前推进 ${fmt(acceptedTime(c),3)} 秒；图片对应已保存 ${fmt(frame?.time_s??c.last_time_s,3)} 秒（${timeLabel(c)}）。标量推进不代表已保存新全场图。`:'';
 $('figure-caption').textContent=`${stageNote}${acceptedNote}色值为整格平均开度（mm）。${frontNote}当前图件：${timeLabel(c)} ${fmt(frame?.time_s??c.last_time_s,3)} s；原求解器时刻 ${fmt(rawTime,3)} s。右侧几何与压力数值对应最后完整保存的网格场。点击图件可查看原尺寸。`;
}
function selectCase(index,scroll=false){
 if(!CASES.length)return;
 selected=Math.max(0,Math.min(CASES.length-1,Number(index)||0));let c=CASES[selected];
 const visible=state(c)==='completed'||showProgress;
 const d=visible?c:{...c,last_time_s:null,solver_time_s:null,injection_duration_s:null,post_seed_injected_volume_m3:null,leakoff_m3:null,mass_relative_error:null,pnet_min_mpa:null,pnet_max_mpa:null,top_depth_m:null,bottom_depth_m:null,length_m:null,height_m:null,area_m2:null,volume_m3:null,max_aperture_mm:null,target_coal_area_m2:null};
 $('page-shell').classList.toggle('show-progress',showProgress);
 $('depth-select').value=String(selected);$('depth-range').value=String(selected);$('depth-range').setAttribute('aria-valuetext',`${fmt(c.injection_depth_m,1)} 米`);$('case-counter').textContent=`${String(selected+1).padStart(2,'0')} / ${String(CASES.length).padStart(2,'0')}`;
 $('prev').disabled=selected===0;$('next').disabled=selected===CASES.length-1;
 $('detail-title').textContent=`起裂深度 ${fmt(c.injection_depth_m,1)} m`;
 const q=rate(c);$('detail-subtitle').textContent=visible?`${c.case_id} · 排量 ${q===null?'—':fmt(q*60,2)} m³/min · ${timeLabel(c)} ${fmt(c.last_time_s,3)} s / 目标 ${fmt(targetTime(c),0)} s`:`${c.case_id} · 排量 ${q===null?'—':fmt(q*60,2)} m³/min · 尚无通过校验的${goal(c)}终态`;
 if(showProgress)$('detail-subtitle').textContent=`${c.case_id} · 排量 ${q===null?'—':fmt(q*60,2)} m³/min · 当前推进 ${fmt(acceptedTime(c),3)} 秒；图片对应最近保存 ${fmt(c.last_time_s,3)} 秒（${timeLabel(c)}）`;
 $('detail-badge').innerHTML=badge(c);
 $('geometry-heading').textContent=`${showProgress&&state(c)!=='completed'?'实际进度（非目标终态）':goal(c)+'终态'} · 几何与开度`;
 $('diagnostics-heading').textContent=`${showProgress&&state(c)!=='completed'?'实际进度':goal(c)+'终态'} · 施工与诊断`;
 const metrics=[['缝长',d.length_m,'m',2],['缝高',d.height_m,'m',2],['裂缝面积',d.area_m2,'m²',2],['储液体积',d.volume_m3,'m³',3],['最大缝宽',d.max_aperture_mm,'mm',3],['煤内接触面积',d.target_coal_area_m2,'m²',2]];
 $('detail-metrics').innerHTML=metrics.map(([label,v,unit,d])=>`<div><small>${label}</small><strong>${fmt(v,d)} <em>${unit}</em></strong></div>`).join('');
 const budget=[['本例注入排量',q===null?'—':`${fmt(q*60,2)} m³/min`],['实际注液时长（种子后）',`${fmt(duration(d),3)} s`],['实际注入量（种子后）',`${fmt(d.post_seed_injected_volume_m3,4)} m³`],[`${elapsed(c)?'目标 ':''}Q×${fmt(targetTime(c),0)}s ${elapsed(c)?'注入量':'参考量'}`,`${fmt(nominalVolume(c),4)} m³`],['种子对应求解器时刻',`${fmt(c.seed_time_s,3)} s`],['已保存求解器时刻',`${fmt(solverTime(d),3)} s`],['目标求解器时刻',`${fmt(c.solver_target_time_s??(!elapsed(c)?targetTime(c):null),3)} s`],['已累计滤失',`${fmt(d.leakoff_m3,4)} m³`],['缝顶 / 缝底',`${fmt(d.top_depth_m,2)} / ${fmt(d.bottom_depth_m,2)} m`],['净压力下限',`${fmt(d.pnet_min_mpa,3)} MPa`],['净压力上限',`${fmt(d.pnet_max_mpa,3)} MPa`],['质量相对误差',N(d.mass_relative_error)===null?'—':`${fmt(N(d.mass_relative_error)*100,4)} %`]];
 if(elapsed(c))budget.splice(1,0,['目标注液时长',`${fmt(targetTime(c),0)} s`]);
 if(showProgress){budget.splice(1,0,['当前推进（'+timeLabel(c)+'）',`${fmt(acceptedTime(c),3)} s`],['当前推进原求解器时刻',`${fmt(c.solver_last_accepted_time_s,3)} s`]);budget.forEach(row=>{if(row[0]==='实际注液时长（种子后）')row[0]='图片对应注液时长';if(row[0]==='实际注入量（种子后）')row[0]='图片对应新增注入量';});}
 $('detail-budget').innerHTML=budget.map(([k,v])=>`<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('');
 $('detail-quality').classList.toggle('flagged',flagged(c)||state(c)==='failed'||state(c)==='partial');$('detail-quality').textContent=visible?quality(c):`尚无通过校验的${goal(c)}终态。实际计算进度保留，可主动查看。${flagged(c)?'已保存进度的压力风险：'+quality(c):(c.failure_reason?'失败/停止原因：'+c.failure_reason:'')}`;$('detail-downloads').innerHTML=downloads(c);
 const frames=(Array.isArray(c.snapshots)?c.snapshots:[]).filter(f=>f&&localPath(f.figure)).sort((a,b)=>(N(a.time_s)??0)-(N(b.time_s)??0));
 const fs=$('frame-select');fs.replaceChildren();
 $('frame-time-label').textContent=`已保存${timeLabel(c)}`;
 const terminal=document.createElement('option');terminal.value='terminal';terminal.textContent=`所选终态 · ${fmt(c.last_time_s,3)} s`;fs.append(terminal);
 frames.forEach((f,j)=>{let o=document.createElement('option');o.value=String(j);o.textContent=`${timeLabel(c)} · ${fmt(f.time_s,3)} s`;fs.append(o)});
 $('frame-tools').hidden=frames.length===0||!showProgress;
 fs.onchange=()=>setImage(c,fs.value==='terminal'?null:frames[Number(fs.value)]);
 if(visible)setImage(c);else{$('detail-image-link').hidden=true;$('detail-image').removeAttribute('src');$('detail-empty').hidden=false;$('empty-status').textContent=state(c)==='failed'?`该位置未获得${goal(c)}终态`:`尚在计算${goal(c)}终态`;$('empty-message').textContent='中间快照和未完成结果可勾选“查看实际计算进度”后查看，失败状态仍保留。';$('figure-caption').textContent=`此处默认等待${goal(c)}并通过数值校验的终态。3s、30s等仅为同次模拟的中间快照。`;}
 if(scroll)$('viewer').scrollIntoView({block:'start',behavior:window.matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});
 try{history.replaceState(null,'',`#case-${encodeURIComponent(c.case_id)}`)}catch(_error){}
}
function applyFilters(){
 const query=$('search').value.trim().toLowerCase();let count=0;
 document.querySelectorAll('.case-card').forEach(el=>{let c=CASES[Number(el.dataset.index)];let matches=!query||`${c.case_id} ${c.injection_depth_m} ${c.host_layer??''} ${rate(c)===null?'':fmt(rate(c)*60,2)}`.toLowerCase().includes(query);let group=filter==='all'||filter==='flag'&&flagged(c)||filter==='completed'&&state(c)==='completed'||filter==='unfinished'&&state(c)!=='completed';let visible=matches&&group;el.hidden=!visible;count+=visible?1:0;});
 $('result-count').textContent=`显示 ${count} / ${CASES.length} 个工况`;$('no-results').hidden=count!==0;
 $('no-results').textContent=filter==='completed'&&!CASES.some(c=>state(c)==='completed')?`尚在计算${elapsed(CASES[0]??{})?'实际注液':'求解器时刻'}${fmt(targetTime(),0)}s终态，尚无通过校验的完成结果。可主动选择查看实际计算进度。`:'没有匹配的工况，请调整搜索或筛选条件。';
 document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.filter===filter?'true':'false'));
}
document.querySelectorAll('[data-select]').forEach(b=>b.addEventListener('click',()=>selectCase(Number(b.dataset.select),true)));
document.querySelectorAll('[data-filter]').forEach(b=>b.addEventListener('click',()=>{filter=b.dataset.filter;applyFilters()}));
$('progress-mode').addEventListener('change',e=>{showProgress=Boolean(e.target.checked);let choice=selected;if(showProgress){if(!localPath(CASES[choice]?.figure)){let match=CASES.findIndex(c=>localPath(c.figure));if(match>=0)choice=match}filter='all'}else{let match=CASES.findIndex(c=>state(c)==='completed');choice=match>=0?match:0;filter='completed'}selectCase(choice);applyFilters();});
$('depth-select').addEventListener('change',e=>selectCase(Number(e.target.value)));$('depth-range').addEventListener('input',e=>selectCase(Number(e.target.value)));
$('prev').addEventListener('click',()=>selectCase(selected-1));$('next').addEventListener('click',()=>selectCase(selected+1));$('search').addEventListener('input',applyFilters);
document.addEventListener('keydown',e=>{if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName))return;if(e.key==='ArrowLeft'){e.preventDefault();selectCase(selected-1)}else if(e.key==='ArrowRight'){e.preventDefault();selectCase(selected+1)}});
$('detail-image').addEventListener('error',()=>{if(!$('detail-image').getAttribute('src'))return;$('detail-image-link').hidden=true;$('detail-empty').hidden=false;$('empty-status').textContent='图件尚不可读';$('empty-message').textContent='原始数据状态保留，请检查图件是否已生成或文件夹是否完整。'});
let initial=CASES.findIndex(c=>localPath(c.figure)&&state(c)==='completed');if(initial<0)initial=CASES.findIndex(c=>state(c)==='completed');if(initial<0)initial=0;
const hashDepth=Number(location.hash.replace('#depth-',''));if(location.hash.startsWith('#depth-')&&Number.isFinite(hashDepth)){let match=CASES.findIndex(c=>N(c.injection_depth_m)!==null&&Math.abs(N(c.injection_depth_m)-hashDepth)<1e-6);if(match>=0)initial=match;}
if(location.hash.startsWith('#case-')){try{let wanted=decodeURIComponent(location.hash.slice(6));let match=CASES.findIndex(c=>c.case_id===wanted);if(match>=0)initial=match;}catch(_error){}}
const LIVE_STATE_KEY='coal-live-state-v1:'+String(location.pathname??'');
function readLiveState(){let raw=null;try{raw=window.sessionStorage.getItem(LIVE_STATE_KEY);window.sessionStorage.removeItem(LIVE_STATE_KEY)}catch(_error){}if(!raw&&String(window.name??'').startsWith('__coalLiveState:')){try{let bag=JSON.parse(window.name.slice(16));if(bag.key===LIVE_STATE_KEY)raw=JSON.stringify(bag.state);window.name=''}catch(_error){}}try{let s=raw?JSON.parse(raw):null;return s&&Date.now()-Number(s.savedAt)<3600000?s:null}catch(_error){return null}}
function saveLiveState(){const saved={case_id:CASES[selected]?.case_id,hash:location.hash,showProgress,filter,search:$('search').value,scrollX:window.scrollX??0,scrollY:window.scrollY??0,savedAt:Date.now()};try{window.sessionStorage.setItem(LIVE_STATE_KEY,JSON.stringify(saved))}catch(_error){window.name='__coalLiveState:'+JSON.stringify({key:LIVE_STATE_KEY,state:saved})}return saved;}
const restored=readLiveState();if(restored){showProgress=Boolean(restored.showProgress);$('progress-mode').checked=showProgress;filter=['all','completed','flag','unfinished'].includes(restored.filter)?restored.filter:'completed';$('search').value=typeof restored.search==='string'?restored.search:'';let match=CASES.findIndex(c=>c.case_id===restored.case_id);if(match>=0)initial=match;}
selectCase(initial);applyFilters();
if(restored){if(typeof restored.hash==='string'){try{history.replaceState(null,'',restored.hash)}catch(_error){}}const restoreScroll=()=>window.scrollTo({left:Number(restored.scrollX)||0,top:Number(restored.scrollY)||0,behavior:'instant'});if(typeof window.requestAnimationFrame==='function')window.requestAnimationFrame(restoreScroll);if(typeof window.addEventListener==='function')window.addEventListener('load',restoreScroll,{once:true});}
let liveRevision=String(META.live_revision??''),liveActive=META.live_updates_active===true,liveTimer=null,liveScript=null,liveReloadPending=false;
function updateLiveLabel(payload){let stamp=payload?.updated_utc??META.live_updated_utc??'';try{if(stamp)stamp=new Date(stamp).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false})}catch(_error){}const node=$('live-update-state');if(node)node.textContent=(payload?.active===false?'实时更新已停止':'实时更新中 · 每10秒检查本地结果')+(stamp?' · 最近信号 '+stamp:'')+'；图片只随真实保存状态更新。';}
function stopLivePolling(){liveActive=false;if(liveTimer!==null){window.clearInterval(liveTimer);liveTimer=null;}}
window.__coalLiveRevision=function(payload){if(!payload||typeof payload!=='object')return;updateLiveLabel(payload);const incoming=String(payload.revision??'');if(incoming&&incoming!==liveRevision&&!liveReloadPending){liveReloadPending=true;stopLivePolling();saveLiveState();const target=new URL(location.href);target.searchParams.set('live',incoming);window.location.replace(target.href);return;}if(payload.active===false)stopLivePolling();};
function pollLiveRevision(){if(!liveActive||liveScript||liveReloadPending)return;const script=document.createElement('script');liveScript=script;script.async=true;script.src='live_revision.js?nocache='+Date.now();const cleanup=()=>{if(liveScript===script)liveScript=null;if(typeof script.remove==='function')script.remove()};script.onload=cleanup;script.onerror=()=>{cleanup();if(liveActive)$('live-update-state').textContent='等待本地更新信号；当前已保存图片保留，稍后自动重试。';};document.head.append(script);}
updateLiveLabel({active:liveActive,updated_utc:META.live_updated_utc});if(liveActive){liveTimer=window.setInterval(pollLiveRevision,10000);pollLiveRevision();}
"""


def render_cards(cases: list[dict[str, Any]], metadata: dict[str, Any]) -> str:
    result = []
    for index, case in enumerate(cases):
        depth = fmt(case.get("injection_depth_m"), 1)
        status = case_status(case)
        progress_class = " progress-content" if status != "completed" else ""
        elapsed = time_mode(case, metadata) == "elapsed_from_seed"
        clock_label = "图片对应注液时长" if elapsed else "图片对应求解器时刻"
        rate = case_rate(case, metadata)
        q_text = f"{fmt(rate * 60)} m³/min" if rate is not None else "—"
        injection_line = (
            f'种子后注入量 {fmt(case.get("post_seed_injected_volume_m3"), 3)} m³'
            if elapsed
            else f'实际注液 {fmt(injection_duration(case, metadata), 3)} s · 注入 {fmt(case.get("post_seed_injected_volume_m3"), 3)} m³'
        )
        figure = relative_path(case.get("figure"))
        if figure:
            image = (
                f'<a class="card-image{progress_class}" href="{escape(figure)}" target="_blank" rel="noopener">'
                f'<img src="{escape(figure)}" loading="lazy" alt="起裂深度 {depth} m 的裂缝开度图"></a>'
            )
        else:
            image = f'<div class="card-image{progress_class}"><div class="card-empty">{STATUS_LABELS[status]} · 无已保存图件</div></div>'
        flag = pressure_flag(case)
        if flag:
            quality = ("目标终态" if status == "completed" else "进度状态") + "压力触发描述性标记；保留原始值"
        elif status == "completed":
            quality = "数值到时；仍需物理与离散验证"
        else:
            quality = str(case.get("failure_reason") or "未获得通过校验的目标时刻结果")
        result.append(
            f'<article class="case-card" data-index="{index}" data-status="{status}">'
            f'<div class="card-top"><div><h4><button data-select="{index}" type="button">{depth} m</button></h4>'
            f'<span class="case-id">{escape(case["case_id"])}</span></div>'
            f'<span class="status {status}">{STATUS_LABELS[status]}</span></div>{image}'
            f'<div class="card-body"><p class="wait-for-final">尚无通过校验的目标终态；实际进度保留，可主动查看。</p><p class="card-metrics{progress_class}">'
            f'本例排量 <strong>{q_text}</strong><br>'
            f'当前推进 {fmt(accepted_time(case), 3)} 秒；图片最近保存 {fmt(case.get("last_time_s"), 3)} 秒<br>'
            f'{clock_label} <strong>{fmt(case.get("last_time_s"), 3)} s</strong><br>'
            f'{injection_line}<br>'
            f'缝长 {fmt(case.get("length_m"))} m · 缝高 {fmt(case.get("height_m"))} m<br>'
            f'面积 {fmt(case.get("area_m2"))} m² · 最大缝宽 {fmt(case.get("max_aperture_mm"), 3)} mm</p>'
            f'<p class="card-quality {"flagged" if flag else ""}">{escape(quality)}</p>'
            f'<div class="card-links">{links_for_case(case)}</div></div></article>'
        )
    return "\n".join(result)


def render_table(cases: list[dict[str, Any]], metadata: dict[str, Any]) -> str:
    rows = []
    for index, case in enumerate(cases):
        values = [
            fmt((rate * 60) if (rate := case_rate(case, metadata)) is not None else None, 2),
            fmt(accepted_time(case), 3),
            fmt(injection_duration(case, metadata), 3),
            fmt(case.get("post_seed_injected_volume_m3"), 4),
            fmt(case.get("solver_time_s", case.get("last_time_s") if time_mode(case, metadata) != "elapsed_from_seed" else None), 3),
            fmt(case.get("length_m")),
            fmt(case.get("height_m")),
            fmt(case.get("area_m2")),
            fmt(case.get("volume_m3"), 3),
            fmt(case.get("max_aperture_mm"), 3),
            fmt(case.get("pnet_min_mpa"), 3),
            fmt(case.get("pnet_max_mpa"), 3),
        ]
        rows.append(
            f'<tr><td><button type="button" data-select="{index}">{fmt(case.get("injection_depth_m"), 1)} m</button></td>'
            + "".join(f"<td>{value}</td>" for value in values)
            + f'<td>{STATUS_LABELS[case_status(case)]}</td></tr>'
        )
    return "\n".join(rows)


def quick_preview_section(root: Path) -> tuple[str, list[str]]:
    """Expose explicitly partial figure delivery without changing final gates."""
    path = root / "quick_figures/manifest.json"
    if not path.is_file():
        return "", []
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if manifest.get("passed") is not True or manifest.get("preview") is not True:
        return "", []
    count, planned = int(manifest["qualified_case_count"]), int(manifest["planned_case_count"])
    keys = ("gallery_png", "gallery_pdf", "gallery_svg", "gif", "animation_page", "composite_png", "composite_pdf")
    paths = [manifest[key] for key in keys]
    if not all(existing_path(root, value) for value in paths):
        return "", []
    url = lambda key: escape(asset_version(root, manifest[key]) or manifest[key])
    section = f'''<section id="quick-results" aria-labelledby="quick-heading" style="margin:28px 0;padding:24px;background:#fff;border:1px solid #dce3e8;border-radius:14px">
<div class="section-head"><h3 id="quick-heading">最新阶段出图 · 120 s合格结果 {count}/{planned}</h3><span class="muted">更新于 {escape(local_timestamp(manifest['generated_utc']))}</span></div>
<p>排量1.8 m³/min，注液120 s，每例新增注液3.6 m³。下图仅包含已通过核验的{count}个层位，其余{planned-count}个层位保留缺口；动图按已有合格深度切换。</p>
<p><a href="{url('gallery_png')}" target="_blank">图集 PNG</a> · <a href="{url('gallery_pdf')}" target="_blank">图集 PDF</a> · <a href="{url('gallery_svg')}" target="_blank">图集 SVG</a> · <a href="{url('composite_pdf')}" target="_blank">综合图 PDF</a> · <a href="{url('gif')}" target="_blank">深度动图 GIF</a> · <a href="{url('animation_page')}" target="_blank">逐深度播放</a></p>
<figure style="margin:20px 0"><a href="{url('gallery_png')}" target="_blank"><img src="{url('gallery_png')}" alt="{count}个真实120秒合格案例的裂缝形态图集" style="width:100%;height:auto;border:1px solid #e5e9ed"></a><figcaption>裂缝终态图集：统一空间比例与开度色标，边界来自真实保存结果。</figcaption></figure>
<figure style="margin:20px 0"><a href="{url('composite_png')}" target="_blank"><img src="{url('composite_png')}" alt="地质参数、占据长度、裂缝形态及缝长缝高综合图" style="width:100%;height:auto;border:1px solid #e5e9ed"></a><figcaption>综合图：按51个计划深度排列，未完成位置留空。</figcaption></figure>
<figure style="margin:20px 0;text-align:center"><a href="{url('animation_page')}" target="_blank"><img src="{url('gif')}" alt="{count}个120秒终态随射孔深度变化的阶段动图" style="max-width:100%;max-height:740px;width:auto;height:auto;border:1px solid #e5e9ed"></a><figcaption>每帧为独立层位的120 s终态；尚缺{planned-count}个层位，深度间存在缺口。</figcaption></figure>
</section>'''
    return section, paths


def live_depth_section(root: Path) -> tuple[str, list[str]]:
    path = root / "live_depth/manifest.json"
    if not path.is_file():
        return "", []
    try:
        manifest = json.loads(path.read_text("utf-8-sig"))
        if manifest.get("passed") is not True:
            return "", []
        cards, paths = [], []
        labels = {"live": "实时测深响应：最大缝长、最大缝高、面积、开度及收支",
                  "qualified": "统一注液120 s：通过检查的终态测深响应",
                  "diagnostics": "注液进度、压力、守恒及目标煤层占比"}
        for kind, label in labels.items():
            files = manifest["outputs"][kind]
            image = existing_path(root, files["png"])
            if not image:
                return "", []
            paths.append(image)
            downloads = []
            for suffix in ("png", "pdf", "svg"):
                asset = existing_path(root, files[suffix])
                if asset:
                    paths.append(asset)
                    downloads.append(f'<a href="{escape(asset)}" target="_blank" rel="noopener">{suffix.upper()} ↗</a>')
            cards.append(f'<figure class="overview-card"><a href="{escape(image)}" target="_blank" rel="noopener">'
                         f'<img src="{escape(image)}" loading="lazy" alt="{escape(label)}"></a>'
                         f'<figcaption><strong>{escape(label)}</strong><div class="downloads">{"".join(downloads)}</div></figcaption></figure>')
        links = []
        for key, label in (("csv_latest", "当前接受态数据 CSV"), ("csv_qualified", "120 s合格结果 CSV")):
            asset = existing_path(root, manifest[key])
            if asset:
                paths.append(asset)
                links.append(f'<a href="{escape(asset)}" target="_blank" rel="noopener">{label} ↗</a>')
        qualified = manifest["qualified_case_count"]
        text = (f'<section id="live-depth-metrics" style="margin:28px 0;padding:24px;background:#fff;border:1px solid #dce3e8;border-radius:14px">'
                '<div class="section-head"><h3>随测深指标 · 同步更新</h3>'
                f'<span class="muted">{escape(local_timestamp(manifest["generated_utc"]))} · 每60秒检查新保存结果</span></div>'
                f'<p>统一120 s合格结果 <strong>{qualified}/51</strong>。蓝色为通过检查的120 s结果；空心灰色点为最新真实接受态，注液时长各异。'
                '缺失位置留空，曲线在缺失处断开。缝长、缝高取逐行/逐列占据长度的最大值，裂缝面积为单平面投影面积。</p>'
                '<div class="overview-grid">' + "".join(cards) + '</div><div class="downloads">' + "".join(links) + '</div></section>')
        return text, paths
    except (OSError, KeyError, ValueError):
        return "", []


def build_site(root: Path, summary_path: Path | None = None) -> dict[str, Any]:
    root = root.resolve()
    summary_path = summary_path or root / "summary.json"
    data = normalise_document(json.loads(summary_path.read_text(encoding="utf-8-sig")))
    cases, metadata = data["cases"], data["metadata"]
    for case in cases:
        if case.get("pressure_risk_json"):
            case["pressure_risk_json"] = existing_path(root, case["pressure_risk_json"])
        if case.get("figure"):
            case["figure"] = asset_version(root, case["figure"])
        for snapshot in case.get("snapshots") or []:
            if isinstance(snapshot, dict) and snapshot.get("figure"):
                snapshot["figure"] = asset_version(root, snapshot["figure"])
    counts = {status: sum(case_status(case) == status for case in cases) for status in STATUS_LABELS}
    flagged = sum(pressure_flag(case) for case in cases)
    depth_start = metadata.get("depth_start_m", min((number(case.get("injection_depth_m")) or 0 for case in cases), default=1950))
    depth_end = metadata.get("depth_end_m", max((number(case.get("injection_depth_m")) or 0 for case in cases), default=2100))
    step = metadata.get("scan_step_m", 3)
    target = display_target({}, metadata)
    document_time_mode = metadata.get("time_display_mode", "solver_time")
    elapsed_display = document_time_mode == "elapsed_from_seed"
    target_label = "目标注液时长" if elapsed_display else "目标求解器时刻"
    target_sidebar_label = "Injection duration after seed" if elapsed_display else "Solver stop time"
    time_note = (
        "注液时长从预置种子状态起算；原始NPZ/CSV的time_s仍保留求解器时刻。"
        if elapsed_display
        else "本页主时间为求解器时刻，实际种子后注液时长单列；求解器时刻不等于注液时长。"
    )
    if document_time_mode == "mixed":
        target_label = "目标时间（见各工况定义）"
        target_sidebar_label = "Case-defined time target"
        time_note = "本页时间定义按每个工况标注；种子后注液时长与原求解器时刻分别列出。"
    rate = number(metadata.get("injection_rate_m3_s"))
    rates = sorted({value for value in (case_rate(case, metadata) for case in cases) if value is not None})
    if not rates:
        rates = sorted({value for raw in (metadata.get("rate_options_m3_s") or []) if (value := number(raw)) is not None})
    rate_text = f"{fmt(rate * 60)} m³/min" if rate is not None and len(rates) <= 1 else "逐例设置"
    if len(rates) > 1:
        rate_text += " · " + " / ".join(fmt(value * 60, 2) for value in rates) + " m³/min"
    nominal_volume = nominal_target_volume({}, metadata)
    volume_sidebar = ""
    if nominal_volume is not None and len(rates) <= 1:
        volume_label = "Target fluid added after seed" if elapsed_display else f"Reference volume Q×{fmt(target, 0)}s"
        volume_sidebar = f'<div><label>{volume_label}</label><strong>{fmt(nominal_volume, 2)} m³</strong></div>'
    unique_depths = {number(case.get("injection_depth_m")) for case in cases}
    unique_depths.discard(None)
    multi_case_depths = len(unique_depths) < len(cases)
    depth_increment_text = (
        f"{len(unique_depths)} depths / {len(cases)} cases"
        if multi_case_depths else f"{fmt(step, 0)} m / {len(cases)} cases"
    )
    scope_text = (
        f"{len(unique_depths)} 个起裂深度 · {len(cases)} 个独立工况"
        if multi_case_depths else f"间隔 {fmt(step, 0)} m · {len(cases)} 个独立工况"
    )
    title = str(metadata.get("title") or "煤层压裂 · 150 m 深度扫描")
    title_escaped = escape(title)
    generated = str(metadata.get("generated_at") or metadata.get("created_at") or "2026-10-27")
    generated_local = local_timestamp(generated)
    assumed = metadata.get("assumptions", [])
    if isinstance(assumed, dict):
        assumed = [f"{key}：{value}" for key, value in assumed.items()]
    elif isinstance(assumed, str):
        assumed = [assumed]
    elif not isinstance(assumed, list):
        assumed = []
    assumptions_html = "".join(f"<li>{escape(value)}</li>" for value in assumed)
    if not assumptions_html:
        assumptions_html = "<li>统一弹性参数；分层应力、韧度与滤失按本次输入配置。各位置独立计算。</li>"
    artifacts = optional_artifacts(root, metadata)
    common_links = '<a href="summary.json" target="_blank" rel="noopener">完整结果索引</a>'
    if (root / "summary.csv").is_file():
        common_links += '<a href="summary.csv" target="_blank" rel="noopener">汇总 CSV</a>'
    layer_table = relative_path(metadata.get("layer_table_csv") or metadata.get("source_model"))
    if layer_table:
        common_links += f'<a href="{escape(layer_table)}" target="_blank" rel="noopener">地层输入表</a>'
    if (root / "README.md").is_file():
        common_links += '<a href="README.md" target="_blank" rel="noopener">阅读说明</a>'
    common_links += artifacts["links"]
    front_note = (
        "部分占据尖端单元按保存的分段线性前缘边界裁剪显示；开度色值仍为整格平均开度，未再乘或除占据率。"
        if metadata.get("partial_cell_rendering") else ""
    )
    overview_items = [
        ("figures/overview.png", "深度扫描总览", "各点使用实际保存的结果；未完成工况单独标记。"),
        ("figures/geology.png", "150 m 地层与模拟输入", "深度使用本模型的绝对深度，不采用长7测深换算。"),
        ("figures/pressure_diagnostics.png", "压力与数值诊断", "描述性压力标记用于提示复核，不等同现场验收门槛。"),
    ]
    incomplete_overview = counts["completed"] < len(cases)
    overview_parts = []
    for path, label, caption in overview_items:
        if not (root / path).is_file():
            continue
        path = asset_version(root, path)
        progress_only = incomplete_overview and urlsplit(path).path != "figures/geology.png"
        extra_class = " progress-content" if progress_only else ""
        qualifier = f"实际进度总览（非全体{fmt(target, 0)}s终态） · " if progress_only else ""
        overview_parts.append(
            f'<figure class="overview-card{extra_class}"><a href="{path}" target="_blank" rel="noopener"><img src="{path}" loading="lazy" alt="{label}"></a>'
            f'<figcaption><strong>{qualifier}{label}</strong> · {caption}</figcaption></figure>'
        )
    overview_html = "".join(overview_parts)
    if incomplete_overview:
        overview_html = (
            f'<div class="overview-final-pending">全体{fmt(target, 0)}s终态总览尚在汇总。已有进度图保留，'
            '可勾选上方“查看实际计算进度”后查看；地层与共享应力场属于输入条件，可直接查看。</div>'
            + overview_html
        )
    if not overview_html:
        overview_html = '<div class="no-results">全局图件将在有实际结果后生成。</div>'
    options_html = "".join(
        f'<option value="{index}">{fmt(case.get("injection_depth_m"), 1)} m · Q={fmt((rate * 60) if (rate := case_rate(case, metadata)) is not None else None)} m³/min · {STATUS_LABELS[case_status(case)]}</option>'
        for index, case in enumerate(cases)
    )
    encoded_data = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    encoded_data = encoded_data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    unfinished = len(cases) - counts["completed"]
    goal_text = f"最终目标：{'实际注液' if elapsed_display else '求解器时刻'}{fmt(target, 0)}s"
    goal_state = (
        f"已完成 {counts['completed']} / {len(cases)} 个目标终态，默认展示完成结果"
        if counts["completed"] else f"尚在计算{fmt(target, 0)}s终态 · 暂无通过校验的完成结果"
    )
    goal_inputs = f"排量 {rate_text}"
    if nominal_volume is not None and len(rates) <= 1:
        goal_inputs += f" · {'种子后目标新增注液量' if elapsed_display else 'Q×'+fmt(target, 0)+'s参考量'} {fmt(nominal_volume, 2)} m³ / 工况"
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="煤层PL3D压裂结果；实际保存裂缝图、注液时长与注入量、数值诊断和原始数据。">
<title>{title_escaped}</title><style>{CSS}</style></head>
<body><div class="shell" id="page-shell"><aside class="side"><div><div class="wordmark">FRACTURE / DEPTH ATLAS</div><h1>煤层压裂<br>深度扫描</h1><p class="sub">单平面三维 · 独立注入位置</p></div>
<nav aria-label="页面导航"><a href="#viewer">逐深度查看</a>{artifacts['navigation']}<a href="#overview">全局图件</a><a href="#all-cases">全部工况</a><a href="#method">模型与口径</a></nav>
<div class="side-data"><div><label>Model depth / m</label><strong>{fmt(depth_start, 0)} — {fmt(depth_end, 0)}</strong></div><div><label>Depth / cases</label><strong>{depth_increment_text}</strong></div><div><label>{target_sidebar_label}</label><strong>{fmt(target, 0)} s</strong></div><div><label>Injection rate</label><strong>{escape(rate_text)}</strong></div>{volume_sidebar}</div>
<div class="side-bottom">每个深度从独立初态开始。<br>保存数据与诊断可逐案追溯。<br><br>{common_links}</div></aside>
<main class="main"><header class="topline"><div><div class="eyebrow">Coal reservoir · depth response</div><h2>{title_escaped}</h2><p>{fmt(depth_start,0)}～{fmt(depth_end,0)} m · {scope_text} · {target_label} {fmt(target,0)} s</p></div><div class="stamp">SCAN SERIES<br><strong>{len(cases):02d}</strong> CASES<br>{escape(generated_local)}</div></header>
<section class="summary-strip" aria-label="扫描统计"><div class="summary-cell"><div class="value">{len(cases):02d}</div><small>计划独立工况</small></div><div class="summary-cell"><div class="value good">{counts['completed']:02d}<span style="font-size:15px;color:var(--muted)"> / {len(cases)}</span></div><small>到达目标时刻并通过数值校验</small></div><div class="summary-cell"><div class="value warn">{flagged:02d}</div><small>已有保存状态的压力标记</small></div><div class="summary-cell"><div class="value">{unfinished:02d}</div><small>未完成、失败或等待计算</small></div></section>
<div class="final-goal" aria-label="最终模拟目标"><div><strong>{goal_text}</strong><p>{escape(goal_inputs)}</p></div><span class="goal-state">{goal_state}</span></div>
<p id="live-update-state" style="font-size:12px;color:var(--muted);margin:0 0 14px" aria-live="polite">本地结果更新状态正在初始化。</p>
<div class="notice"><strong>结果解释：</strong>{time_note} 数值完成与压力可信度分别记录。裂缝图显示已保存网格的整格平均开度，几何面积并非支撑导流面积；压力异常保留原值。各工况独立计算，不代表同一裂缝沿井深连续生长。{escape(str(metadata.get('evidence_note') or '本地层为已有区域综合模型，参数来源与近似见下方说明。'))}</div>
<section id="viewer" aria-labelledby="viewer-heading"><div class="section-head"><h3 id="viewer-heading">逐深度查看</h3><span class="muted">可拖动深度条，或按 ← / → 切换</span></div>
<div class="selector"><div class="select-row"><label for="depth-select">起裂深度</label><button type="button" id="prev" aria-label="上一个工况">← 上一工况</button><select id="depth-select" aria-label="选择起裂深度和排量">{options_html}</select><button type="button" id="next" aria-label="下一个工况">下一工况 →</button><span class="case-counter" id="case-counter">—</span></div><div class="slider-row"><span>{fmt(depth_start,0)} m</span><input id="depth-range" type="range" min="0" max="{max(0,len(cases)-1)}" step="1" value="0" aria-label="按深度顺序浏览工况"><span>{fmt(depth_end,0)} m</span></div><label class="progress-option"><input type="checkbox" id="progress-mode">查看实际计算进度（含中间快照、未完成与失败工况；不作为{fmt(target, 0)}s最终结果）</label></div>
<article class="viewer"><header class="viewer-header"><div><h4 id="detail-title">选择起裂位置</h4><p id="detail-subtitle">默认仅展示通过校验的目标终态</p></div><div id="detail-badge"></div></header><div class="viewer-body"><figure class="figure-panel"><div class="frame-tools" id="frame-tools" hidden><label for="frame-select" id="frame-time-label">已保存时间</label><select id="frame-select"></select><span>实际进度查看；数值栏保持本工况最后保存状态</span></div><a class="image-link" id="detail-image-link" target="_blank" rel="noopener" hidden><img id="detail-image" alt="所选位置裂缝图"></a><div class="empty-figure" id="detail-empty"><strong id="empty-status">选择起裂位置</strong><p id="empty-message">通过深度菜单查看实际保存结果。</p></div><figcaption id="figure-caption">色值为整格平均开度（mm）。</figcaption></figure><div class="detail"><h5 id="geometry-heading">目标终态 · 几何与开度</h5><div class="metric-grid" id="detail-metrics"></div><h5 id="diagnostics-heading">目标终态 · 施工与数值诊断</h5><dl id="detail-budget"></dl><div class="quality-note" id="detail-quality"></div><div class="downloads" id="detail-downloads"></div></div></div></article></section>
{artifacts['sections']}
<section id="overview" aria-labelledby="overview-heading"><div class="section-head"><h3 id="overview-heading">全局图件</h3><span class="muted">保留统一深度与指标定义</span></div><div class="overview-grid">{overview_html}</div></section>
<section id="all-cases" aria-labelledby="all-heading"><div class="section-head"><h3 id="all-heading">全部工况</h3><span class="muted">默认筛选已完成终态；其他状态保留</span></div><div class="controls"><input id="search" type="search" aria-label="搜索深度、排量或工况编号" placeholder="搜索深度、排量或编号"><div class="filters" role="group" aria-label="工况筛选"><button type="button" data-filter="all" aria-pressed="false">全部状态</button><button type="button" data-filter="completed" aria-pressed="true">已完成终态</button><button type="button" data-filter="flag" aria-pressed="false">压力标记</button><button type="button" data-filter="unfinished" aria-pressed="false">未完成 / 失败</button></div><span id="result-count" class="result-count" aria-live="polite">{len(cases)} 个工况</span></div><div class="case-grid">{render_cards(cases, metadata)}</div><p id="no-results" class="no-results" hidden>尚在计算目标终态。</p>
<details class="table-wrap"><summary style="padding:12px 16px;cursor:pointer;font-size:12px">展开全部工况数值表（含实际进度；几何数值对应最近完整图片状态）</summary><table class="result-table"><thead><tr><th>起裂深度</th><th>排量 / m³/min</th><th>当前推进 / s</th><th>图片对应注液 / s</th><th>图片态对应注入 / m³</th><th>图片求解器时刻 / s</th><th>缝长 / m</th><th>缝高 / m</th><th>面积 / m²</th><th>体积 / m³</th><th>最大缝宽 / mm</th><th>最小净压 / MPa</th><th>最大净压 / MPa</th><th>计算状态</th></tr></thead><tbody>{render_table(cases, metadata)}</tbody></table></details></section>
<section id="method" aria-labelledby="method-heading"><div class="section-head"><h3 id="method-heading">模型与结果口径</h3><span class="muted">用于探索性数值研究</span></div><div class="method"><div><h4>本次输入条件</h4><ul>{assumptions_html}</ul></div><div><h4>读取与比较</h4><p>{time_note}实际注入量为种子后累计泵注量，和裂缝内储液体积分别列出。</p><p>深度坐标为本模型绝对深度，单位 m。未到目标时间或校验未通过的工况不视为完成，也不以其较小裂缝面积解释为低可压性。</p><p>面积由网格占据率计算；体积由整格平均开度积分，不重复乘占据率。{front_note}压力阈值为描述性标记，未触发标记不等同物理验证。</p><p>页面直接使用同目录结果索引，无远程依赖。查看数据时请保留整个交付文件夹。</p></div></div></section>
{artifacts['history']}
<noscript><div class="notice">浏览器未启用 JavaScript：下方全部工况卡片、数值表和数据下载仍可使用；逐深度交互需要启用 JavaScript。</div></noscript>
<footer class="footer"><span>COAL FRACTURE ATLAS · {escape(generated_local[:10])}<br>图件、数值状态与原始数据分别保存。</span><nav aria-label="数据下载">{common_links}<a href="#viewer">返回深度查看 ↑</a></nav></footer></main></div>
<script id="scan-data" type="application/json">{encoded_data}</script><script>{SCRIPT}</script></body></html>
"""
    quick_section, quick_paths = quick_preview_section(root)
    if quick_section:
        marker = '<section id="overview"'
        if marker not in document:
            marker = '<section id="all-cases"'
        document = document.replace(marker, quick_section + marker, 1)
    live_section, live_paths = live_depth_section(root)
    if live_section:
        marker = '<section id="quick-results"' if '<section id="quick-results"' in document else '<section id="overview"'
        document = document.replace(marker, live_section + marker, 1)
        document = document.replace('<a href="#overview">全局图件</a>', '<a href="#live-depth-metrics">随测深同步图</a><a href="#overview">全局图件</a>', 1)
    runtime = metadata.get("runtime_status")
    if isinstance(runtime, dict) and "actual_solver_count" in runtime:
        active_count = int(runtime["actual_solver_count"])
        runtime_label = "计算未运行 · 实际求解进程 0" if active_count == 0 else f"正在计算 · {active_count} 个实际求解进程"
        runtime_html = ('<div id="runtime-status" class="notice" role="status">'
                        f'<strong>{escape(runtime_label)}</strong><br>'
                        f'核查时间：{escape(local_timestamp(runtime.get("checked_utc", "")))}。'
                        f'{escape(str(runtime.get("incident_note", "")))}</div>')
        document = document.replace('<div class="final-goal"', runtime_html + '<div class="final-goal"', 1)
    output = root / "index.html"
    temporary_output = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary_output.write_text(document, encoding="utf-8")
    temporary_output.replace(output)
    local_fields = ("figure", "raw_npz", "all_cells_csv", "config", "pressure_risk_json")
    missing_links = []
    for case in cases:
        for key in local_fields:
            if (path := relative_path(case.get(key))) and not (root / urlsplit(path).path).is_file():
                missing_links.append({"case_id": case["case_id"], "field": key, "path": path})
    report = {
        "output": str(output),
        "case_count": len(cases),
        "status_counts": counts,
        "pressure_flag_positions": flagged,
        "unique_injection_depth_count": len(unique_depths),
        "time_display_mode": metadata.get("time_display_mode", "solver_time"),
        "target_injection_duration_s": target if elapsed_display else metadata.get("target_injection_duration_s"),
        "display_target_time_s": target,
        "nominal_target_volume_m3": nominal_volume,
        "completion_rejected_case_ids": [case["case_id"] for case in cases if case.get("web_target_validation_reason")],
        "rate_options_m3_s": rates,
        "available_optional_artifacts": artifacts["paths"],
        "available_stage_figure_assets": quick_paths,
        "available_live_depth_assets": live_paths,
        "stress_field_figure": artifacts["stress_field"],
        "depth_sweep_gif": artifacts["depth_sweep_gif"],
        "composite_files": artifacts["composite_files"],
        "historical_q010_page": artifacts["archive"],
        "inline_data": True,
        "remote_assets": False,
        "fetch_required": False,
        "local_file_use_supported": True,
        "missing_referenced_files": missing_links,
        "browser_visual_validation": "not_run",
        "atomic_html_write": True,
        "live_revision": metadata.get("live_revision"),
        "live_updates_active": metadata.get("live_updates_active", False),
        "live_script": "live_revision.js",
        "live_poll_seconds": 10,
        "image_cache_version": "mtime_ns-and-size query v",
    }
    (root / "site_build_verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    print(json.dumps(build_site(args.root, args.summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
