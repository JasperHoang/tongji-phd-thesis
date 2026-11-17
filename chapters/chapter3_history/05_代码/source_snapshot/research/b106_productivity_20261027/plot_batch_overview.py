"""134 例产能总览图：横轴为射孔测深，背景为地层小层（与图 2.8 同宽、同配色）。

(a) K 层孔隙度分类条带（φ ≥ 6% 为砂质层；颜色同 d）
(b) 累产 N_p：实际导流（实心，填色 = 射孔所在层类别）与足迹内无限导流（空心），对数纵轴；
    6 个代表形态（图 2.8 贴图）在顶部标注
(c) 导流效率 η_C = N_p(实际) / N_p(无限导流)
(d) 实际导流下缝面入流按层类别的占比（堆叠；斜线 = 其中来自层表外复制层）
(e) 闭合后导流三区面积（单侧，堆叠）

运行：python -I plot_batch_overview.py --tag batch134_base [--day 30] [--out-dir <目录>]
批量没跑完时也能运行：只画已成功的例子，底注写明 n/134；runs_summary.csv 正被写入时自动重试读取。
输出：<out-dir>/fig_overview_<day>d.png（300 dpi）、.pdf，以及作图数据 fig_overview_<day>d_data.csv。
"""
from __future__ import annotations

import site
import sys
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from plot_productivity import CLASS_COLORS, SHAPES, ZONE_COLORS  # noqa: E402  （同时设置字体 rcParams）

BASE_DIR = Path(__file__).resolve().parent
STRATA_CSV = BASE_DIR.parent / "b106_length_height_violin_20261022" / "data" / "strata_intervals.csv"
LAYER_CSV = BASE_DIR / "data" / "layer_table_K1_135.csv"
N_CASES = 134
MD0, MD_SCALE = 1818.0, 143.38 / 143.31          # 与 case_input.to_MD 相同
XLIM = (MD0 + MD_SCALE * -2.5, MD0 + MD_SCALE * (N_CASES + 1.5))
# 与图 2.8 相同：颜色只区分地层小层（同一亚段深浅交替），不代表岩性
STRATA_FILL = {"长6₁": "#e6e7e9", "长6₂": "#dcdee1", "长6₃": "#e3e4e7", "长7₁¹": "#d4e3ec", "长7₁²": "#b8d1e0",
               "长7₂¹": "#d8e8d2", "长7₂²": "#bcd4b3", "长7₃": "#ead6db"}
SUBSCRIPTS = dict(zip("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
SUPERSCRIPTS = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789"))
C_ACT_LINE, C_INF = "#333333", "#b2182b"
# 图例放在分图右上方框外（与左对齐的分图标题同一行），134 例铺满横轴时不压数据
LEGEND_ABOVE = dict(fontsize=6.3, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.99), borderaxespad=0.0,
                    handletextpad=0.3, columnspacing=1.0)


def tex(text: str) -> str:
    """Unicode 上下标改写为 mathtext（微软雅黑缺 ₁₂₃ 字形）：'长7₁¹' → '长7$_{1}^{1}$'。"""
    out, sub, sup = [], "", ""
    for ch in text + " ":
        if ch in SUBSCRIPTS:
            sub += SUBSCRIPTS[ch]
        elif ch in SUPERSCRIPTS:
            sup += SUPERSCRIPTS[ch]
        else:
            if sub or sup:
                out.append("$" + (f"_{{{sub}}}" if sub else "") + (f"^{{{sup}}}" if sup else "") + "$")
                sub = sup = ""
            out.append(ch)
    return "".join(out)[:-1]


def read_runs(path: Path) -> pd.DataFrame:
    """批量进程每例重写一次 runs_summary.csv；读到半截文件时重试。"""
    err: Exception | None = None
    for _ in range(10):
        try:
            return pd.read_csv(path, encoding="utf-8-sig")
        except (PermissionError, pd.errors.EmptyDataError, pd.errors.ParserError) as e:
            err = e
            time.sleep(1.0)
    raise RuntimeError(f"无法读取 {path}：{err}")


def load_table(d: Path, day: float) -> tuple[pd.DataFrame, dict, dict]:
    runs = read_runs(d / "runs_summary.csv")
    col = f"Np_{day:g}d_m3"
    if col not in runs.columns:
        raise SystemExit(f"runs_summary.csv 没有 {col}；可选：{[c for c in runs.columns if c.startswith('Np_')]}")
    ok = runs[(runs["status"] == "ok") & runs["coupling"].astype(bool)].drop_duplicates("run", keep="last")
    act = ok[ok["mode"] == "actual"].set_index("case_id")
    inf = ok[ok["mode"] == "infinite"].set_index("case_id")
    rows = []
    for cid in sorted(set(act.index) | set(inf.index)):
        a = act.loc[cid] if cid in act.index else None
        i = inf.loc[cid] if cid in inf.index else None
        src = a if a is not None else i
        r = {"case_id": cid, "shape": SHAPES.get(cid, ""), "perf_MD_m": float(src["perf_MD_m"]),
             "Np_actual_m3": float(a[col]) if a is not None else np.nan,
             "Np_infinite_m3": float(i[col]) if i is not None else np.nan}
        r["etaC"] = r["Np_actual_m3"] / r["Np_infinite_m3"]
        for k in ("sand", "mud", "C73", "beyond_table"):
            r[f"share_{k}"] = float(a[f"inflow_share_{k}"]) if a is not None else np.nan
        for z in ZONE_COLORS:
            r[f"{z}_m2"] = float(src[f"{z}_m2"])
        r["n_islands"] = int(src["n_islands"])
        rows.append(r)
    if not rows:
        raise SystemExit("runs_summary.csv 中还没有成功的运行")
    tab = pd.DataFrame(rows).sort_values("perf_MD_m").reset_index(drop=True)
    lt = pd.read_csv(LAYER_CSV, encoding="utf-8-sig")
    k = np.searchsorted(lt["top_MD_m"].to_numpy(), tab["perf_MD_m"].to_numpy(), side="right") - 1
    inside = (k >= 0) & (tab["perf_MD_m"].to_numpy() < lt["bot_MD_m"].to_numpy()[np.clip(k, 0, None)])
    tab["perf_class"] = np.where(inside, lt["class"].to_numpy()[np.clip(k, 0, None)], "层表外")
    first = (act if len(act) else inf)["run"].iat[0]
    meta = json.loads((d / first / "summary.json").read_text(encoding="utf-8"))
    counts = {"actual": int(len(act)), "infinite": int(len(inf))}
    return tab, meta, counts


def strata_background(axes, strata: pd.DataFrame) -> None:
    for ax in axes:
        for r in strata.itertuples():
            ax.axvspan(r.top_MD_m, r.bottom_MD_m, color=STRATA_FILL.get(r.name, "#eeeeee"), lw=0, zorder=0)
            ax.axvline(r.top_MD_m, color="#8c8c8c", lw=0.5, ls=(0, (3, 2)), zorder=0.5)
        ax.set_xlim(*XLIM)


def class_strip(ax, strata: pd.DataFrame) -> None:
    lt = pd.read_csv(LAYER_CSV, encoding="utf-8-sig")
    for top, bot, cls in zip(lt["top_MD_m"], lt["bot_MD_m"], lt["class"]):
        ax.axvspan(top, bot, color=CLASS_COLORS.get(cls, "#cccccc"), lw=0, zorder=1)
    ax.set_yticks([])
    ax.set_ylabel("(a) K层\n分类", rotation=0, ha="right", va="center", fontsize=7, labelpad=4)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for r in strata.itertuples():
        lo, hi = max(r.top_MD_m, XLIM[0]), min(r.bottom_MD_m, XLIM[1])
        if hi - lo >= 6.0:                                     # 只露出一窄条的小层不标名字
            ax.text(0.5 * (lo + hi), 1.35, tex(r.name), transform=tr, ha="center", va="bottom", fontsize=7.5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="batch134_base")
    ap.add_argument("--day", type=float, default=30.0, help="用哪个报告时刻的累产，默认 30 天")
    ap.add_argument("--out-dir", type=Path, default=None, help="默认写到 outputs/<tag>/")
    ap.add_argument("--in-dir", type=Path, default=None, help="批量结果目录，默认 outputs/<tag>/")
    args = ap.parse_args()
    d = args.in_dir or BASE_DIR / "outputs" / args.tag
    out = args.out_dir or d
    out.mkdir(parents=True, exist_ok=True)
    tab, meta, counts = load_table(d, args.day)
    strata = pd.read_csv(STRATA_CSV, encoding="utf-8-sig")
    x = tab["perf_MD_m"].to_numpy()
    w = 0.85 * MD_SCALE

    fig, axes = plt.subplots(5, 1, figsize=(9.15, 6.1), sharex=True,
                             gridspec_kw={"height_ratios": [0.11, 1.3, 0.8, 0.8, 0.8]})
    ax_s, ax_np, ax_eta, ax_sh, ax_z = axes
    strata_background(axes[1:], strata)
    class_strip(ax_s, strata)
    ax_s.set_xlim(*XLIM)

    # (b) 累产
    ax = ax_np
    ax.plot(x, tab["Np_infinite_m3"], "-", color=C_INF, lw=0.6, zorder=2)
    ax.scatter(x, tab["Np_infinite_m3"], s=9, facecolor="white", edgecolor=C_INF, lw=0.6, zorder=3, label="足迹内无限导流")
    ax.plot(x, tab["Np_actual_m3"], "-", color=C_ACT_LINE, lw=0.6, zorder=2)
    classes = [c for c in CLASS_COLORS if c in set(tab["perf_class"])]
    classes += sorted(set(tab["perf_class"]) - set(classes))          # 意外类别也画出来（灰色），不静默丢点
    for cls in classes:
        m = (tab["perf_class"] == cls).to_numpy()
        ax.scatter(x[m], tab.loc[m, "Np_actual_m3"], s=11, color=CLASS_COLORS.get(cls, "#bbbbbb"),
                   edgecolor="#222222", lw=0.35, zorder=4, label=f"实际导流（射孔在{cls}）")
    ax.set_yscale("log")
    vals = tab[["Np_actual_m3", "Np_infinite_m3"]].to_numpy().ravel()
    vals = vals[np.isfinite(vals) & (vals > 0)]
    ax.set_ylim(vals.min() * 0.5, vals.max() * 6.0)            # 顶部留给代表形态标注
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for r in tab[tab["shape"] != ""].itertuples():
        ax.plot([r.perf_MD_m] * 2, [0.80, 0.99], color="#555555", lw=0.5, transform=tr, zorder=1)
        ax.text(r.perf_MD_m + 0.4, 0.985, r.shape, rotation=90, transform=tr, ha="left", va="top", fontsize=6,
                color="#333333")
    ax.set_ylabel(f"N$_p$({args.day:g} d) / m$^3$")
    ax.set_title(f"(b) {args.day:g} 天地面累产油量", loc="left", fontsize=8)
    ax.legend(**LEGEND_ABOVE, ncol=4)

    # (c) 导流效率
    ax = ax_eta
    ax.plot(x, tab["etaC"], "-o", color="#1f4e79", lw=0.6, ms=2.2, zorder=3)
    top = np.nanmax(tab["etaC"].to_numpy()) if tab["etaC"].notna().any() else 1.0
    ax.set_ylim(0, min(1.05, max(0.1, top * 1.25)))
    ax.set_ylabel("η$_C$")
    ax.set_title("(c) 导流效率 η$_C$ = N$_p$(实际) / N$_p$(无限导流)", loc="left", fontsize=8)

    # (d) 入流按层类别
    ax = ax_sh
    bottom = np.zeros(len(tab))
    for key, cls in (("sand", "砂质层"), ("mud", "泥质层"), ("C73", "C73底部")):
        v = tab[f"share_{key}"].fillna(0.0).to_numpy()
        ax.bar(x, v, bottom=bottom, width=w, color=CLASS_COLORS[cls], lw=0, zorder=2, label=cls)
        bottom += v
    beyond = tab["share_beyond_table"].fillna(0.0).to_numpy()
    m = beyond > 1e-3
    if m.any():   # 层表外复制层并入所复制类别（实际只有 1961.4 m 以下复制 K135 = C73底部），斜线画在堆叠顶部
        ax.bar(x[m], beyond[m], bottom=bottom[m] - beyond[m], width=w, fill=False, hatch="//////",
               edgecolor="#333333", lw=0, zorder=3, label="其中来自层表外复制层")
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("入流占比")
    ax.set_title("(d) 实际导流下缝面入流按层类别", loc="left", fontsize=8)
    ax.legend(**LEGEND_ABOVE, ncol=4)

    # (e) 导流三区
    ax = ax_z
    bottom = np.zeros(len(tab))
    for z, colr in ZONE_COLORS.items():
        v = tab[f"{z}_m2"].to_numpy()
        ax.bar(x, v, bottom=bottom, width=w, color=colr, lw=0, zorder=2, label=f"{z}区")
        bottom += v
    ax.set_ylim(0, bottom.max() * 1.08)
    ax.set_ylabel("面积 / m$^2$")
    ax.set_title("(e) 闭合后导流三区（单侧缝面）", loc="left", fontsize=8)
    ax.legend(**LEGEND_ABOVE, ncol=3)
    ax.set_xlabel("射孔测深 MD / m")

    cfg = meta["config"]
    fig.text(0.01, 0.006,
             f"{meta['scheme_name']}；生产压差 {cfg['schedule']['dp_MPa']:g} MPa；无支撑缝 C$_{{u0}}$ = "
             f"{cfg['fracture']['Cu0_um2cm']:g} μm$^2$·cm（占位）；实验铺砂浓度 {cfg['fracture']['lab_conc_kg_m2']:g} kg/m$^2$"
             f"（占位）；已完成 actual {counts['actual']}/{N_CASES}、infinite {counts['infinite']}/{N_CASES}。\n"
             "背景色块为 Petrel 井分层的地层小层，不表示岩性；(a) 为孔隙度分类（φ≥6% 为砂质层）；MD 为近似测深。",
             fontsize=6.3, color="#555555", va="bottom")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.955, bottom=0.115, hspace=0.42)
    stem = f"fig_overview_{args.day:g}d"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=300)
    tab.to_csv(out / f"{stem}_data.csv", index=False, encoding="utf-8-sig")
    print(out / f"{stem}.png", f"（{len(tab)} 例）")


if __name__ == "__main__":
    main()
