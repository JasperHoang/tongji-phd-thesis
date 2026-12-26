"""Create a consistent read-only stage snapshot while PDE and plotting continue."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import html
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import shutil
import sys
import time
from urllib.parse import unquote, urlsplit
import zipfile

import numpy as np

from audit_full_continuation import decode

ROOT = Path(__file__).resolve().parents[1]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(path: Path):
    return json.loads(path.read_text("utf-8-sig"))


def stable_bytes(path: Path) -> bytes:
    for _ in range(5):
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            return data
        time.sleep(.2)
    raise RuntimeError("File changed repeatedly while reading: " + str(path))


def snapshot() -> tuple[dict, dict, dict, dict, dict]:
    for _ in range(25):
        try:
            raw = stable_bytes(ROOT / "live_depth/manifest.json")
            live = json.loads(raw)
            quick_bytes = stable_bytes(ROOT / "quick_figures/manifest.json")
            quick = json.loads(quick_bytes)
            summary = read(ROOT / "summary.json")
            campaign = read(ROOT / "campaign.json")
            count = sum(row["status"] == "completed" for row in summary["cases"])
            assert count == live["qualified_case_count"] == quick["qualified_case_count"]
            assets = {}
            expected = {**live["figure_sha256"], **quick["figure_sha256"]}
            for key in ("composite_svg", "composite_render_metadata", "animation_verification"):
                if quick.get(key):
                    expected.setdefault(quick[key], None)
            for path, wanted in expected.items():
                data = stable_bytes(ROOT / path)
                if wanted is not None:
                    assert digest(data) == wanted, "A plot generation is being replaced"
                assets[path] = data
            assert stable_bytes(ROOT / "live_depth/manifest.json") == raw
            assert stable_bytes(ROOT / "quick_figures/manifest.json") == quick_bytes
            assets["live_depth/manifest.json"] = raw
            assets["quick_figures/manifest.json"] = quick_bytes
            return live, quick, summary, campaign, assets
        except (AssertionError, OSError, ValueError):
            time.sleep(1)
    raise RuntimeError("No coherent plot generation was available; nothing was stopped")


def csv_bytes(rows: list[dict]) -> bytes:
    scalar = [{k: v for k, v in row.items() if not isinstance(v, (dict, list))} for row in rows]
    columns = list(dict.fromkeys(k for row in scalar for k in row))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(scalar)
    return stream.getvalue().encode("utf-8-sig")


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("src", "href") and value and not value.startswith(("#", "data:")):
                parsed = urlsplit(value)
                if not parsed.scheme and not parsed.netloc:
                    self.paths.append(unquote(parsed.path))


def build() -> dict:
    live, quick, summary, campaign, assets = snapshot()
    now = datetime.now(timezone(timedelta(hours=8)))
    stamp = now.strftime("%Y%m%d_%H%M%S")
    count = live["qualified_case_count"]
    name = f"Coal_PL3D_Stage_{stamp}"
    folder = ROOT / "packages" / name
    folder.mkdir(parents=True, exist_ok=False)
    records, original_sources = [], {}

    def save(relative: str, data: bytes, source: str | None = None) -> str:
        path = folder / relative
        path.resolve().relative_to(folder.resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        assert digest(path.read_bytes()) == digest(data)
        records.append({"file": relative, "bytes": len(data), "sha256": digest(data), "original_source": source})
        return relative

    def copy(source: Path, relative: str, expected: str | None = None) -> str:
        data = stable_bytes(source)
        if expected is not None:
            assert digest(data) == expected, str(source)
        original_sources[str(source.resolve())] = digest(data)
        return save(relative, data, str(source.resolve()))

    # Freeze the exact generation of all three English depth-response figures.
    for files in live["outputs"].values():
        for source in files.values():
            save("figures/depth_response/" + Path(source).name, assets[source], source)
    for key in ("composite_png", "composite_pdf", "composite_svg"):
        source = quick[key]
        save("figures/english_width_atlas/" + Path(source).name, assets[source], source)
    for key in ("gallery_png", "gallery_pdf", "gallery_svg"):
        source = quick[key]
        save("figures/fracture_gallery/" + Path(source).name, assets[source], source)
    save("metadata/live_depth_manifest_original.json", assets["live_depth/manifest.json"])
    save("metadata/figure_manifest_original.json", assets["quick_figures/manifest.json"])
    if quick.get("composite_render_metadata"):
        source = quick["composite_render_metadata"]
        save("metadata/english_width_render_metadata.json", assets[source], source)
    rows_file = ROOT / "composite_figure/outputs/data/width_violin_rows_en.csv"
    if rows_file.exists():
        copy(rows_file, "data/english_width_violin_rows.csv")
    for source in (ROOT / "depth_sweep/available120_preview").rglob("*"):
        if source.is_file() and source.suffix.lower() in {".png", ".gif", ".html", ".json"}:
            relative = source.relative_to(ROOT / "depth_sweep/available120_preview").as_posix()
            data = assets.get(source.relative_to(ROOT).as_posix())
            if data is None:
                copy(source, "animation/" + relative)
            else:
                save("animation/" + relative, data, str(source))

    by_case = {row["case_id"]: row for row in summary["cases"]}
    campaign_cases = {row["case_id"]: row for row in campaign["cases"]}
    packaged_rows, qualifications = [], []
    maximum_metric_error = 0.
    for row in live["source_rows"]:
        identifier = row["case_id"]
        assert re.fullmatch(r"z\d{4}", identifier)
        source = Path(row["source"])
        path = f"data/saved_states/{identifier}/state.npz"
        copy(source, path, row["source_sha256"])
        schema = source.with_name(source.stem + "_schema.json")
        packaged = {**row, "package_state_npz": path, "package_schema": ""}
        if schema.exists():
            schema_relative = f"data/saved_states/{identifier}/state_schema.json"
            copy(schema, schema_relative, row.get("source_schema_sha256"))
            packaged["package_schema"] = schema_relative
            packaged["raw_format"] = "Full fracture attributes; decode with sibling JSON schema"
            full = decode(source)
            fill = np.zeros(full.mesh.NumberOfElts)
            fill[np.asarray(full.EltChannel, dtype=int)] = 1.
            fill[np.asarray(full.EltTip, dtype=int)] = full.FillF
            nx, ny, hx, hy = full.mesh.nx, full.mesh.ny, full.mesh.hx, full.mesh.hy
            width = full.w
        else:
            packaged["raw_format"] = "Exported grid NPZ; direct named arrays"
            with np.load(source, allow_pickle=False) as raw:
                fill, width = raw["fill_fraction"], raw["aperture_m"]
                nx, ny, hx, hy = int(raw["nx"]), int(raw["ny"]), float(raw["hx_m"]), float(raw["hy_m"])
        expected = {"max_row_length_m": float(fill.reshape(ny, nx).sum(1).max() * hx),
                    "max_column_height_m": float(fill.reshape(ny, nx).sum(0).max() * hy),
                    "area_m2": float(fill.sum() * hx * hy), "volume_m3": float(width.sum() * hx * hy),
                    "max_aperture_mm": float(width.max() * 1000)}
        for key, value in expected.items():
            error = abs(value - row[key])
            maximum_metric_error = max(maximum_metric_error, error)
            assert error <= 1.e-10
        packaged_rows.append(packaged)
        if not row["qualified120"]:
            continue
        assert abs(row["elapsed_s"] - 120.) < 1.e-7
        case = by_case[identifier]
        image = ROOT / case["figure"]
        render_meta = image.with_suffix(".render.json")
        if render_meta.exists():
            record = read(render_meta)
            assert record["source_npz_sha256"] == row["source_sha256"]
            assert record["png_sha256"] == digest(stable_bytes(image))
            copy(render_meta, f"figures/qualified_fractures/{identifier}.render.json")
        copy(image, f"figures/qualified_fractures/{identifier}.png")
        if case.get("all_cells_csv"):
            copy(ROOT / case["all_cells_csv"], f"data/qualified120/{identifier}/all_cells.csv.gz")
        save(f"data/qualified120/{identifier}/delivery_case_record.json",
             json.dumps(case, ensure_ascii=False, indent=2).encode("utf-8"))
        request = ROOT / campaign_cases[identifier]["config"]
        copy(request, f"data/qualified120/{identifier}/requested_config.json")
        run = ROOT / case["run_directory"]
        for name, target in (("config.json", "source_run_config.json"), ("results/history.csv", "source_run_history.csv"),
                             ("results/validation.json", "original_run_validation.json"), ("execution.json", "original_execution.json")):
            source_file = run / name
            if source_file.exists():
                copy(source_file, f"data/qualified120/{identifier}/" + target)
        for key in ("terminal_snapshot_audit_json", "strict_continuation_certificate"):
            if case.get(key):
                source_file = Path(case[key])
                source_file = source_file if source_file.is_absolute() else ROOT / source_file
                copy(source_file, f"data/qualified120/{identifier}/" + key + ".json")
        qualifications.append({"case_id": identifier, "qualified120": True,
                               "completion_qualification": case.get("completion_qualification"),
                               "state": path, "source_sha256": row["source_sha256"]})
    save("data/depth_metrics_latest_51.csv", csv_bytes(packaged_rows))
    save(f"data/depth_metrics_qualified120_{count}.csv", csv_bytes([row for row in packaged_rows if row["qualified120"]]))
    save("metadata/qualification_index.json", json.dumps(qualifications, ensure_ascii=False, indent=2).encode("utf-8"))
    for key, target in (("source_model", "model_layers.csv"), ("stress_field", "shared_stress_field.npz"),
                        ("stress_field_metadata", "shared_stress_field_metadata.json"), ("stress_field_figure", "shared_stress_field.png")):
        source = Path(campaign["metadata"][key])
        source = source if source.is_absolute() else ROOT / source
        copy(source, "model_inputs/" + target)
    parameters = {"MD_start_m": 1950., "MD_end_m": 2100., "spacing_m": 3., "planned_cases": 51,
                  "injection_duration_after_seed_s": 120., "rate_m3_min": 1.8, "added_fluid_target_m3": 3.6,
                  "qualified120_cases": count, "latest_accepted_states": len(packaged_rows),
                  "layer_Carter_coefficients_retained": True, "leakoff_supply_pressure_constrained": True,
                  "one_frozen_shared_2D_heterogeneous_stress_field": True,
                  "physical_field_calibration_claimed": False}
    save("model_inputs/stage_parameters.json", json.dumps(parameters, indent=2).encode("utf-8"))
    local_time = now.strftime("%Y-%m-%d %H:%M:%S UTC+8")
    readme = f"""煤层PL3D阶段成果包 / Coal PL3D stage snapshot

打包时间：{local_time}
测深：1950～2100 m，间距3 m，共51个独立起裂位置。
目标：排量1.8 m³/min，种子后注液120 s，每例新增目标注液量3.6 m³。

当前仅{count}/51个案例为通过数值检查的120 s终态。51个位置均有实际保存状态；其余{51-count}个是中间或失败前最后接受态，实际时长在CSV中逐例列明。不得将它们当成51个120 s终态。本包是打包时的只读快照，后台求解与同步绘图继续运行。

解压后双击index.html浏览图件和下载入口。
- figures/depth_response：英文实时测深8指标、英文120 s合格终态8指标、英文6指标诊断；PNG(300 dpi)、PDF、SVG。
- figures/english_width_atlas：英文宽度小提琴综合图，横向宽度编码w(z)，无开度colorbar。
- figures/fracture_gallery及qualified_fractures：{count}个120 s合格案例裂缝图集及单案图（保留其原图语言）。
- animation：{count}帧真实120 s终态深度GIF及可拖动预览；深度有缺口，未插值。
- data/depth_metrics_latest_51.csv：51个实际保存态与真实时长；data/depth_metrics_qualified120_{count}.csv仅列合格终态。
- data/saved_states：51个图表对应的原始NPZ。全对象NPZ保留JSON schema；普通网格NPZ直接含aperture_m、fill_fraction、front_segments_m等字段。所有NPZ逐字复制，未修改原数组。
- data/qualified120：合格案例的全网格CSV.gz、请求参数、源运行历史与原验证/执行记录。
- model_inputs：原层表、共享二维非均质应力场、当前120 s参数说明。

最大缝长=max_z sum_x(FillF)*dx；最大缝高=max_x sum_z(FillF)*dy。
面积=sum(FillF)*dx*dy，为单平面投影面积。体积=sum(整格平均开度)*dx*dy，不重复乘FillF。
CSV另保留真实前缘外包络缝长/缝高，两者与占据条带最大值的定义不同。
蓝色曲线：120 s合格终态。空心灰点：实际时长不同的最新接受态。缺失处留空，不插值补造。

部分合格终态来自原长运行的120 s真实保存态，并通过独立前缀审核。为保留原始记录，源运行参数/历史/验证中可能出现旧180 s目标或之后的时刻；它们不是本包新增的180 s模拟，也不能改写为原长运行成功。最终资格逐案见delivery_case_record.json及metadata/qualification_index.json。
这是区域合成地质情景的数值结果，尚未完成现场物理校准。

This is an immutable stage snapshot, not a live copy. Only {count}/51 cases are qualified 120 s results; the other saved states have different durations. PDE workers and the live plot publisher were not stopped for packaging. See actual elapsed times and qualification flags in the CSV tables. The shared 2D heterogeneous stress field and layer Carter coefficients are retained. No interpolation, pressure clipping, aperture editing, or extra FillF aperture scaling was introduced.

Verify file integrity with checksums.sha256 or manifest.json. Provenance JSON retains original source paths; portable paths inside this package are provided in the CSV package_state_npz/package_schema columns.
"""
    save("README_阅读说明.txt", readme.encode("utf-8-sig"))
    cards = []
    for kind, title in (("live", "Latest accepted depth response"), ("qualified", "Qualified 120 s depth response"),
                        ("diagnostics", "Progress, pressure and target-coal diagnostics")):
        files = live["outputs"][kind]
        links = " ".join(f'<a href="figures/depth_response/{html.escape(Path(value).name)}">{suffix.upper()}</a>' for suffix, value in files.items())
        cards.append(f'<section><h2>{title}</h2><p>{links}</p><img src="figures/depth_response/{Path(files["png"]).name}"></section>')
    table = "".join(f'<tr><td>{row["depth_m"]:.0f}</td><td>{row["elapsed_s"]:.4f}</td><td>{"Qualified 120 s" if row["qualified120"] else "Intermediate accepted state"}</td>'
                    f'<td><a href="{row["package_state_npz"]}">NPZ</a>' +
                    (f' · <a href="{row["package_schema"]}">Schema</a>' if row["package_schema"] else "") + '</td></tr>' for row in packaged_rows)
    index = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Coal PL3D stage snapshot</title>
<style>body{{font:16px/1.6 Arial,sans-serif;background:#f2f4f1;color:#20394a;margin:0}}main{{max-width:1300px;margin:auto;padding:30px}}section{{background:white;padding:22px;margin:22px 0}}img{{max-width:100%;height:auto}}a{{color:#0f4d92;margin-right:16px}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:7px;border-bottom:1px solid #ddd}}</style>
<main><h1>Coal PL3D | Stage snapshot</h1><p>{html.escape(local_time)} · Q = 1.8 m³/min · target = 120 s · qualified <b>{count}/51</b></p><p>Blue: qualified 120 s results. Gray diamonds: intermediate accepted states with different durations. No interpolation. This archive stays fixed while the original simulations continue.</p>
<p><a href="README_阅读说明.txt">Read me / 阅读说明</a><a href="data/depth_metrics_latest_51.csv">Latest data: 51 depths</a><a href="data/depth_metrics_qualified120_{count}.csv">Qualified 120 s data</a><a href="manifest.json">File manifest</a><a href="checksums.sha256">SHA256 checksums</a></p>
{"".join(cards)}<section><h2>English width violin atlas</h2><p>Horizontal violin span encodes maximum aperture by depth row; aperture colorbars are removed.</p><p><a href="figures/english_width_atlas/{Path(quick['composite_pdf']).name}">PDF</a><a href="figures/english_width_atlas/{Path(quick['composite_svg']).name}">SVG</a></p><img src="figures/english_width_atlas/{Path(quick['composite_png']).name}"></section>
<section><h2>Qualified fracture gallery / 深度动图</h2><p><a href="figures/fracture_gallery/{Path(quick['gallery_png']).name}">Gallery PNG</a><a href="figures/fracture_gallery/{Path(quick['gallery_pdf']).name}">Gallery PDF</a><a href="animation/index.html">Depth slider</a><a href="animation/{Path(quick['gif']).name}">GIF</a></p><img src="figures/fracture_gallery/{Path(quick['gallery_png']).name}"></section>
<section><h2>Actual saved durations and portable raw files</h2><table><thead><tr><th>Perforation MD / m</th><th>Actual injection / s</th><th>Qualification</th><th>Raw data</th></tr></thead><tbody>{table}</tbody></table></section></main></html>'''
    save("index.html", index.encode("utf-8"))
    missing = []
    assert all(digest(Path(path).read_bytes()) == value for path, value in original_sources.items()), "An original source changed during packaging"
    manifest = {"created_local": local_time, "package_name": name, "stage_snapshot": True,
                "qualified120_cases": count, "latest_saved_cases": len(packaged_rows), "planned_cases": 51,
                "plot_generation_utc": live["generated_utc"], "plot_source_identity": live["source_identity"],
                "source_states_copied_byte_exact": True, "original_sources_unchanged_at_finish": True,
                "independent_metric_max_abs_error": maximum_metric_error, "PDE_or_plot_workers_stopped": False,
                "missing_portable_HTML_links": missing, "files": records}
    save("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
    checksums = "".join(record["sha256"] + "  " + record["file"] + "\n" for record in records)
    save("checksums.sha256", checksums.encode("utf-8"))
    # Validate after the manifest and checksum targets actually exist.
    for path in folder.rglob("*.html"):
        parser = Links()
        parser.feed(path.read_text("utf-8"))
        for value in parser.paths:
            target = (path.parent / value).resolve()
            if not target.is_relative_to(folder.resolve()) or not target.is_file():
                missing.append(str(path.relative_to(folder)) + ": " + value)
    assert not missing, missing
    zip_path = ROOT / f"煤层PL3D_阶段成果_{count}of51_{stamp}.zip"
    temporary = zip_path.with_suffix(".zip.part")
    with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                compression = zipfile.ZIP_STORED if path.suffix.lower() in {".npz", ".png", ".gif", ".gz"} else zipfile.ZIP_DEFLATED
                archive.write(path, name + "/" + path.relative_to(folder).as_posix(), compress_type=compression, compresslevel=1)
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
        assert len(archive.infolist()) == len(records)
    temporary.replace(zip_path)
    report = {"passed": True, "zip": str(zip_path), "folder": str(folder), "file_count": len(records),
              "bytes": zip_path.stat().st_size, "zip_sha256": digest(zip_path.read_bytes()),
              "CRC_test_passed": True, "qualified120_cases": count, "latest_saved_cases": len(packaged_rows),
              "raw_metric_max_abs_error": maximum_metric_error, "source_files_modified": False,
              "worker_stop_commands_issued": False}
    (ROOT / "verification/current_stage_package.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False), flush=True)
