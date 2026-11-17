"""批量结果验收。运行：python -I check_batch.py --tag batch134_base --expect 134

通过条件（任一不满足即退出码 1）：
- 每例 actual 与 infinite 各一行且 status=ok，没有重复运行；
- 质量守恒误差 < 1e-6，外边界压降 < 5% Δp，线性残差告警为零，p_wf 不低于饱和压力；
- η_C = N_p(actual)/N_p(infinite) 有限且在 (0, 1]；
- 所有运行用的是同一份层表、同一套代码、同一个支撑剂目录、同一组参数（只允许 mode 不同）。
已知、不算失败的告警：缝面超出层表、缝面孤岛、产量部分来自层表外复制层（只计数）。
"""
from __future__ import annotations

import site
import sys
from pathlib import Path

site.addsitedir(site.getusersitepackages())

import argparse  # noqa: E402
import collections  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
KNOWN = {"层表（K1–K135）以外": "缝面超出层表", "孤岛": "缝面孤岛", "来自层表外复制层": "产量部分来自层表外"}
FATAL = {"饱和压力": "p_wf 低于饱和压力", "外边界": "外边界压降过大", "守恒": "质量守恒误差偏大", "残差": "线性残差偏大"}


def classify(w: str) -> tuple[str, bool]:
    for key, name in FATAL.items():
        if key in w:
            return name, True
    for key, name in KNOWN.items():
        if key in w:
            return name, False
    return f"未分类：{w[:40]}", True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--expect", type=int, required=True, help="应有的例数")
    ap.add_argument("--modes", nargs="*", default=["actual", "infinite"])
    ap.add_argument("--out", type=Path, default=BASE_DIR / "outputs")
    args = ap.parse_args()
    d = args.out / args.tag
    df = pd.read_csv(d / "runs_summary.csv", encoding="utf-8-sig")
    problems: list[str] = []
    for r in df[df["status"] != "ok"].itertuples():
        problems.append(f"{r.run} 失败：{r.error}")
    ok = df[df["status"] == "ok"]
    dup = ok.loc[ok["run"].duplicated(), "run"].tolist()
    if dup:
        problems.append(f"重复运行：{dup}")
    for mode in args.modes:
        n = ok.loc[ok["mode"] == mode, "case_id"].nunique()
        if n != args.expect:
            problems.append(f"{mode} 成功 {n} 例，应为 {args.expect}")
    for col, lim in (("mass_err", 1e-6), ("boundary_D_over_dp", 0.05)):
        bad = ok.loc[ok[col] > lim, "run"].tolist()
        if bad:
            problems.append(f"{col} 超过 {lim}：{bad}")
    eta_cols = [c for c in df.columns if c.startswith("etaC_")]
    if "actual" in args.modes and "infinite" in args.modes:
        eta = ok.loc[ok["mode"] == "actual", eta_cols[-1]].to_numpy(float)
        if not np.all(np.isfinite(eta)) or np.any(eta <= 0) or np.any(eta > 1 + 1e-6):
            problems.append(f"{eta_cols[-1]} 有非有限值或超出 (0, 1]")
    seen = collections.defaultdict(set)
    kinds: collections.Counter = collections.Counter()
    for run in ok["run"]:
        s = json.loads((d / run / "summary.json").read_text(encoding="utf-8"))
        seen["层表"].add(s["inputs"]["layer_table_sha256"])
        seen["代码"].add(json.dumps(s["code_sha256"], sort_keys=True))
        seen["支撑剂目录"].add(str(Path(s["inputs"]["proppant_file"]).parent.parent))
        seen["参数"].add(json.dumps({k: v for k, v in s["config"].items() if k != "mode"}, sort_keys=True))
        for w in s["warnings"]:
            name, fatal = classify(w)
            kinds[name] += 1
            if fatal:
                problems.append(f"{run}：{w}")
    for k, v in seen.items():
        if len(v) != 1:
            problems.append(f"{k}不唯一：{len(v)} 种（批量中途改了代码、参数或输入？）")
    print(f"{args.tag}：{len(df)} 行，成功 {len(ok)}，失败 {len(df) - len(ok)}")
    print("告警计数（按运行）：", dict(kinds))
    np_col = [c for c in ok.columns if c.startswith("Np_") and c.endswith("d_m3")][-1]
    for mode in args.modes:
        v = ok.loc[ok["mode"] == mode, np_col]
        if len(v):
            print(f"{mode} {np_col}：{v.min():.2f}–{v.max():.2f}，中位 {v.median():.2f}")
    if eta_cols and "actual" in args.modes:
        e = ok.loc[ok["mode"] == "actual", eta_cols[-1]].dropna()
        if len(e):
            print(f"{eta_cols[-1]}：{e.min():.3f}–{e.max():.3f}")
    print(f"总用时 {ok['runtime_s'].sum() / 3600:.1f} h")
    if problems:
        print(f"未通过（{len(problems)} 项）：")
        for p in problems:
            print("  -", p)
        return 1
    print("验收通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
