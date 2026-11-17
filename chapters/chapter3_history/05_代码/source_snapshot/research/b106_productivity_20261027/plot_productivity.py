"""产能结果图：(a) 产量—时间双对数（实际导流 vs 无限导流）；(b) 30 天累产按类别分解；(c) 导流三区面积。

运行：python -I plot_productivity.py --tag demo
输出：outputs/<tag>/fig_productivity.png、.pdf
"""
from __future__ import annotations

import site
import sys
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
SHAPES = {"u020": "倒T型", "u041": "正T型", "u043": "正工字型", "u052": "长条形", "u062": "倒工字型", "u127": "椭圆形"}
CLASS_COLORS = {"砂质层": "#d9a441", "泥质层": "#6b6b6b", "C73底部": "#4a6fa5"}   # 层表外复制层并入所复制类别
ZONE_COLORS = {"有效支撑": "#b2182b", "部分单层": "#f4a582", "无支撑": "#d1d1d1"}

plt.rcParams.update({"font.family": ["Microsoft YaHei", "Arial"], "font.size": 8, "axes.unicode_minus": False,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="demo")
    args = ap.parse_args()
    d = BASE_DIR / "outputs" / args.tag
    runs = pd.read_csv(d / "runs_summary.csv", encoding="utf-8-sig")
    act = runs[(runs["status"] == "ok") & (runs["mode"] == "actual") & runs["coupling"].astype(bool)]
    cases = [c for c in SHAPES if c in set(act["case_id"])]
    if not cases:
        raise SystemExit("runs_summary.csv 中没有 actual 结果")
    fig, axes = plt.subplots(1, 3, figsize=(9.15, 2.9), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    cmap = plt.get_cmap("tab10")
    ax = axes[0]
    for n, cid in enumerate(cases):
        run_act = act.loc[act["case_id"] == cid, "run"].iat[0]          # 形如 u052_s1_actual
        for mode, ls in (("actual", "-"), ("infinite", "--")):
            f = d / run_act.replace("_actual", f"_{mode}") / "timeseries.csv"
            if f.exists():
                t = pd.read_csv(f, encoding="utf-8-sig")
                ax.loglog(t["t_day"], t["q_sc_m3d"], ls, color=cmap(n), lw=1.0,
                          label=f"{SHAPES[cid]}" if mode == "actual" else None)
    ax.plot([], [], "k-", lw=1, label="实际导流")
    ax.plot([], [], "k--", lw=1, label="足迹内无限导流")
    ax.set_xlabel("试油时间 / d")
    ax.set_ylabel("地面产油量 / (m$^3$·d$^{-1}$)")
    ax.set_title("(a) 产量随时间", loc="left")
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    ax.grid(True, which="both", lw=0.3, alpha=0.4)

    last = [c for c in act.columns if c.startswith("Np_") and c.endswith("d_m3")][-1]
    ax = axes[1]
    for n, cid in enumerate(cases):
        r = act[act["case_id"] == cid].iloc[0]
        by = pd.read_csv(d / r["run"] / "by_class.csv", encoding="utf-8-sig")
        share = by.groupby("class_base")["inflow_share"].sum()
        bottom = 0.0
        for cls, col in CLASS_COLORS.items():
            v = float(share.get(cls, 0.0)) * r[last]
            ax.bar(n, v, bottom=bottom, color=col, width=0.7, label=cls if n == 0 else None)
            bottom += v
        eta = r.get(last.replace("Np_", "etaC_"), np.nan)
        if np.isfinite(eta):
            ax.text(n, bottom, f"η$_C$={eta:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(cases)), [SHAPES[c] for c in cases], rotation=30, ha="right")
    ax.set_ylabel(f"累产 N$_p$({last[3:-3]}) / m$^3$")
    ax.set_title("(b) 累产按层类别（缝面入流）", loc="left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)                       # 给 η_C 标注和图例留出顶部空间
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper left")

    ax = axes[2]
    for n, cid in enumerate(cases):
        r = act[act["case_id"] == cid].iloc[0]
        bottom = 0.0
        for z, col in ZONE_COLORS.items():
            ax.bar(n, r[f"{z}_m2"], bottom=bottom, color=col, width=0.7, label=f"{z}区" if n == 0 else None)
            bottom += r[f"{z}_m2"]
    ax.set_xticks(range(len(cases)), [SHAPES[c] for c in cases], rotation=30, ha="right")
    ax.set_ylabel("缝面面积（单侧） / m$^2$")
    ax.set_title("(c) 闭合后导流三区", loc="left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="upper left")
    meta = json.loads((d / act["run"].iat[0] / "summary.json").read_text(encoding="utf-8"))
    sch = meta["config"]["schedule"]
    fig.text(0.01, 0.005, f"{meta['scheme_name']}；生产压差 {sch['dp_MPa']:g} MPa；无支撑缝 C$_{{u0}}$ = "
             f"{meta['config']['fracture']['Cu0_um2cm']:g} μm$^2$·cm（占位）；实验铺砂浓度 "
             f"{meta['config']['fracture']['lab_conc_kg_m2']:g} kg/m$^2$（占位）", fontsize=6.5, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(d / f"fig_productivity.{ext}", dpi=300)
    print(d / "fig_productivity.png")


if __name__ == "__main__":
    main()
