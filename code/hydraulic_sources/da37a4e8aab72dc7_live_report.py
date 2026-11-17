"""Update a 134-position Markdown ledger every 15 minutes while formal jobs run.

This is a job-local progress reporter, not an application reminder. Read only
accepted history, atomically replace latest Markdown, and retain dated copies.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import time
import os
import re
import uuid

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    try:
        return json.loads(path.read_text("utf-8-sig"))
    except (OSError, ValueError):
        return None


def read_rows(path):
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            # A solver may be in the middle of appending or rewriting history.
            # Display only complete numeric rows rather than crashing a heartbeat.
            rows=list(csv.DictReader(stream))
        complete=[]
        for row in rows:
            if any(v is None or v=="" for v in row.values()):continue
            try:
                for key in ("time_s","volume_m3","pumped_since_seed_m3"):float(row[key])
            except (KeyError,TypeError,ValueError):continue
            complete.append(row)
        return complete
    except (OSError, ValueError):
        return []


def number(value, places=4):
    try:
        return f"{float(value):.{places}f}"
    except (TypeError, ValueError):
        return "—"


def update():
    now = datetime.now().astimezone()
    progress = ROOT / "运行记录"
    snapshots = progress / "历史记录"
    snapshots.mkdir(parents=True, exist_ok=True)
    registry = read_json(ROOT / "formal134/registry.json") or {"cases": []}
    jobs = {row["case_id"]: row for row in registry["cases"]}
    launched = (ROOT / "formal134/launch.json").exists()
    completed=read_json(ROOT/"formal134/completed.json")
    batch_failure=read_json(ROOT/"formal134/driver_failure.json")
    batch_state=("批次程序异常停止；各算例按实际记录列示，未确认状态需核对。" if batch_failure else "已结束；以下保留实际结果与未完成项。" if completed else "已启动；以下只记录实际接受的时间步。" if launched else "尚未启动，当前为先导验证阶段。")
    lines = ["# B106 134位置压裂计算实时记录", "", f"更新时间：{now.isoformat(timespec='seconds')}", "",
             "正式批次状态：" + batch_state, "",
             "更新周期：运行期间每15分钟；启动、完成或异常停止时另写一份。目标注液时长120 s，排量0.02 m³/s，名义注液量2.4 m³。", "",
             "时间为求解器接受状态的绝对模拟时刻；种子之后的累计注液量按Q×(t−t_seed)计算。含种子的总流体输入为V_seed+累计注液量，两者分列，不能把种子近似误差隐藏在2.4 m³中。失败试步不计为完成进度。回退重算时按当前有效分支更新，已达时刻可能暂时下降。", "",
             "|位置|相对深度(m)|状态|已达时刻(s)|种子后注入时长(s)|种子后累计注液(m³)|含种子总输入(m³)|滤失(m³)|缝体积(m³)|缝长(m)|缝高(m)|收支相对误差|接受步数|", 
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    counts = {}
    details = ([f"- 批次程序：{batch_failure.get('type', '异常')}；{batch_failure.get('message', '见正式批次异常记录')}"] if batch_failure else [])
    for i in range(134):
        case = f"u{i:03d}"
        job = jobs.get(case)
        state = "未启动"
        row, steps = {}, 0
        total = None
        duration=None
        if job:
            path = Path(job["output"])
            hist = read_rows(path / "history.csv")
            summary = read_json(path / "summary.json")
            check = read_json(path / "hydraulic_acceptance.json")
            failure = read_json(path / "failure.json") or read_json(path / "interruption.json")
            launch = read_json(ROOT / "formal134/logs" / (case+"_launch.json"))
            execution=read_json(ROOT/"formal134/logs"/(case+"_exit.json"))
            if launch:state="初始化/计算中"
            if hist:
                row, steps = hist[-1], max(0, len(hist)-1)
                seed = float(hist[0]["volume_m3"])
                total = seed + float(row["pumped_since_seed_m3"])
                duration=float(row["time_s"])-float(hist[0]["time_s"])
                state = "运行中" if launch or launched else "已有部分结果"
            if summary:
                state = "完成，待核验" if summary.get("reached_final_time") else "未达120s"
            if check and check.get("passed"):
                state = "已通过数值检查"
            if failure:
                state = "停止/失败"
                details.append(f"- {case}：{failure.get('message', failure.get('reason', failure.get('status', '见失败记录')))}")
            if execution and execution.get("returncode",0)!=0:
                state="停止/失败"
            if batch_failure and launch and not execution and not summary and not failure:
                state="批次异常，本例待核对"
            journal=path/"actual_attempt_journal.jsonl"
            if journal.exists():
                try:
                    events=[json.loads(line) for line in journal.read_text("utf-8").splitlines()]
                    returned=[e for e in events if e.get("stage")=="attempt_return"]
                    failed=sum(e["returned_status"]!=1 for e in returned)
                    if failed:details.append(f"- {case}：已记录{len(returned)}次完成的PDE试步，其中{failed}次被拒绝；仅接受状态计入上表。")
                except (OSError,ValueError):
                    details.append(f"- {case}：试步日志正在写入，下次刷新读取完整记录。")
        counts[state] = counts.get(state, 0)+1
        vals = [case, number(job.get("u_m"),2) if job else "—",state, number(row.get("time_s"), 3),number(duration,3),number(row.get("pumped_since_seed_m3")), number(total),
                number(row.get("leakoff_m3")), number(row.get("volume_m3")), number(row.get("length_m"), 2),
                number(row.get("height_m"), 2), f"{float(row['mass_relative_error']):.3e}" if row.get("mass_relative_error") else "—", str(steps) if job else "—"]
        lines.append("|"+"|".join(vals)+"|")
    lines += ["", "状态统计："+"；".join(f"{k} {v}个" for k,v in counts.items()), "", "## 异常与重试", ""]
    lines += details or ["正式批次暂无异常记录。先导试算另见下表。"]
    lines += ["", "## 先导试算（不计入正式134组完成数）", "", "|试算|最后接受时刻(s)|种子后注液(m³)|滤失(m³)|缝体积(m³)|状态|", "|---|---:|---:|---:|---:|---|"]
    for p in sorted((ROOT / "runs").glob("*/history.csv")):
        rows = read_rows(p)
        if not rows:
            continue
        r = rows[-1]
        summ = read_json(p.parent/"summary.json")
        fail = read_json(p.parent/"failure.json")
        interruption = read_json(p.parent/"interruption.json")
        label = "人工停止（未完成）" if interruption else "停止/失败" if fail else ("已达120s" if summ and summ.get("reached_final_time") and abs(float(r['time_s'])-120)<1e-7 else "短时诊断完成" if summ and summ.get("reached_final_time") else "未达目标" if summ else "运行中/待核对")
        lines.append("|"+"|".join([p.parent.name, number(r.get("time_s"),3),number(r.get("pumped_since_seed_m3")),number(r.get("leakoff_m3")),number(r.get("volume_m3")),label])+"|")
    lines += ["", "## 已通过压裂与运移检查的先导下游计算", "",
              "产能时长取该算例已经写出的报告时刻；累计产量与导流比仅在对应计算结束后填写。未完成结果不补齐、不外推。", "",
              "|算例|注入支撑剂(kg)|支撑面积(m²)|实际导流已达(d)|实际导流30d累产(m³)|无限导流已达(d)|无限导流30d累产(m³)|30d累产比|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    frozen=read_json(ROOT/"predictions/prediction_freeze.json") or {"cases":[]}
    predictions={r["case_id"]:r for r in frozen["cases"]}
    for path in sorted((ROOT / "transport").glob("*/summary.json")):
        transport=read_json(path)
        if not transport or not transport.get("passed"):continue
        values=[];totals=[]
        for mode in ("actual","infinite"):
            folder=ROOT/"productivity"/(path.parent.name+"_s1_"+mode)
            result=read_json(folder/"summary.json")
            if result:
                days=result["config"]["schedule"]["days"]
                total=result.get("report",{}).get("30d",{}).get("Np_sc_m3")
            else:
                total=None;days=None
                try:
                    reports=re.findall(r"t\s*=\s*([\d.]+)\s*d",(folder/"run.log").read_text("utf-8")[-12000:])
                    if reports:days=float(reports[-1])
                except OSError:pass
            values.extend([number(days,2),number(total)]);totals.append(total)
        ratio=totals[0]/totals[1] if all(x is not None for x in totals) and totals[1]>0 else None
        mass=transport.get("admitted_sand_kg")
        area=predictions.get(path.parent.name,{}).get("A_p_raster_m2")
        lines.append("|"+"|".join([path.parent.name,number(mass,3),number(area,2),*values,number(ratio,5)])+"|")
    text = "\n".join(lines)+"\n"
    latest = progress / "134组模拟实时记录.md"
    temporary = latest.with_name(latest.name+f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(text, "utf-8")
    temporary.replace(latest)
    (snapshots / f"运行记录_{now:%Y%m%d_%H%M%S_%f}.md").write_text(text, "utf-8")
    return latest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        print(update(), flush=True)
        if not args.watch or (ROOT / "formal134/completed.json").exists() or (ROOT / "formal134/stop_reporter.flag").exists():
            break
        time.sleep(900)
