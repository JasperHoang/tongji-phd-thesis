"""B106 支撑剂运移结果出图与源区诊断。只读 <out>/summary.csv 与 <out>/fields/*.npz。

运行：python plot_b106_proppant.py                       # 主结果（R=2 m 局部源）
     python plot_b106_proppant.py --out outputs/sensitivity/R3
输出：<out>/fig_proppant_fields.png/.pdf、<out>/source_check.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, PowerNorm

from run_b106_proppant import CASES, PHI_M, schemes, to_MD

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
OUT = BASE_DIR / "outputs"            # main() 可用 --out 改写
PHI_PROPPED, PHI_PACKED = 0.05, 0.90   # 与包内 _diagnose 判据一致（φ_b）


def load(case_id: str, k: int) -> dict:
    with np.load(OUT / "fields" / f"{case_id}_s{k}.npz", allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def source_check(rows: dict) -> list[dict]:
    """源区诊断与“中间竖条”检查。

    源区：液相与支撑剂共用的注入格（局部源时为射孔周围半径 R 内的活动格）。
    竖条检查：射孔所在三列（|x|≤1 m）在源区之外、离射孔 >3 m 处的 φ 中位，与同深度
    |x|=2–4 m 邻列的 φ 中位对比。整列源时前者远高于后者（人为高值），局部源时两者同量级。
    """
    out = []
    for cid, shape in CASES:
        for k, spec in enumerate(schemes()):
            f, r = load(cid, k), rows[(cid, k)]
            w, act, src = f["width_m"], f["active"], f["source_mask"]
            x, u, phi = f["x_m"], f["u_m"], f["phib"] * PHI_M
            far = (np.abs(u - float(f["source_u_m"])) > 3)[:, None]
            centre = act & (np.abs(x) <= 1)[None, :] & far & ~src
            side = act & ((np.abs(x) >= 2) & (np.abs(x) <= 4))[None, :] & far
            out.append({"case_id": cid, "shape": shape, "scheme": spec.name,
                        "source_mode": str(f["source_mode"]), "source_radius_m": float(f["source_radius_m"]),
                        "perf_MD_m": float(r["injection_MD_m"]), "source_cells": int(src.sum()),
                        "source_w_min_mm": float(w[src].min() * 1e3),
                        "source_w_max_mm": float(w[src].max() * 1e3),
                        "source_cells_immobile": float((w[src] < 3 * spec.d_p).mean()),
                        "centre_phi_median": float(np.median(phi[centre])) if centre.any() else np.nan,
                        "side_phi_median": float(np.median(phi[side])) if side.any() else np.nan,
                        "centre_phi_max": float(phi[centre].max()) if centre.any() else np.nan})
    return out


def plot_fields(rows: dict) -> None:
    specs = schemes()
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
                         "font.size": 7.5, "axes.unicode_minus": False, "axes.linewidth": .5,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    cmap = plt.get_cmap("YlOrBr")
    norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=PHI_M)   # 包的配色：vmax=φ_m，γ=0.5 拉开低浓度
    fig, axes = plt.subplots(len(CASES), len(specs), figsize=(7.4, 9.6), constrained_layout=True)
    for i, (cid, shape) in enumerate(CASES):
        for k, spec in enumerate(specs):
            ax, f, r = axes[i, k], load(cid, k), rows[(cid, k)]
            x, md = f["x_m"], to_MD(f["u_m"])
            frac = f["fracture"] & (f["width_m"] > 1e-5)
            dx, dz = x[1] - x[0], md[1] - md[0]
            ext = (x[0] - dx / 2, x[-1] + dx / 2, md[-1] + dz / 2, md[0] - dz / 2)
            # 底色：缝内白、w<3d_p（颗粒不可动）灰
            base = np.where(frac, np.where(f["width_m"] < 3 * spec.d_p, 1, 0), np.nan)
            ax.imshow(base, extent=ext, cmap=ListedColormap(["#f7f7f7", "#c9c9c9"]),
                      vmin=0, vmax=1, interpolation="none", aspect="equal")
            phi = np.ma.masked_where(~frac | (f["phib"] * PHI_M <= 1e-4), f["phib"] * PHI_M)
            im = ax.imshow(phi, extent=ext, cmap=cmap, norm=norm, interpolation="none", aspect="equal")
            X, Y = np.meshgrid(x, md)
            if (f["phib"] >= PHI_PROPPED).any():
                ax.contour(X, Y, f["phib"], levels=[PHI_PROPPED], colors="#555555",
                           linewidths=.5, linestyles=[(0, (3, 2))])
            if f["packed"].any():
                ax.contour(X, Y, f["packed"].astype(float), levels=[.5], colors="black", linewidths=.7)
            seg = f["front_segments_m"]
            ax.add_collection(LineCollection(
                np.stack([np.c_[seg[:, 0], to_MD(seg[:, 1])], np.c_[seg[:, 2], to_MD(seg[:, 3])]], 1),
                colors="#7a1f1f", linewidths=.6))
            ax.contour(X, Y, f["source_mask"].astype(float), levels=[.5], colors="#1565c0",
                       linewidths=.6)
            ax.plot(float(f["source_x_m"]), float(r["injection_MD_m"]), marker="o", ms=2.0,
                    color="#1565c0", zorder=5)
            x0, x1 = seg[:, [0, 2]].min() - 3, seg[:, [0, 2]].max() + 3
            ax.set_xlim(x0, x1)
            ax.set_ylim(to_MD(seg[:, [1, 3]].max()) + 2, to_MD(seg[:, [1, 3]].min()) - 2)
            ax.tick_params(length=2, width=.4, labelsize=6.5, pad=1)
            so = float(r["t_screenout_s"])
            kg = float(r["proppant_in_fracture_m3"]) * float(r["rho_p"])
            note = f"\n射孔处脱砂 {so:.0f} s，入缝 {kg:.0f} kg" if so == so else ""
            ax.text(.02, .03, f"覆盖 {100 * float(r['coverage']):.0f}%  可达 {100 * float(r['reach_area_ratio']):.0f}%\n"
                    f"截留(B<1) {100 * float(r['share_in_partly_blocked_cells']):.0f}%{note}",
                    transform=ax.transAxes, fontsize=6, va="bottom", color="#222222")
            if i == 0:
                ax.set_title(spec.name, fontsize=8)
            if k == 0:
                ax.set_ylabel(f"{shape}\n测深 MD / m", fontsize=7.5)
            if i == len(CASES) - 1:
                ax.set_xlabel("x / m", fontsize=7.5)
    cbar = fig.colorbar(im, ax=axes, shrink=.35, aspect=25, pad=.01)
    cbar.set_label("支撑剂体积浓度 φ（φ$_m$=0.585）", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.5)
    first = load(CASES[0][0], 0)
    source_text = (f"射孔周围 R={float(first['source_radius_m']):.0f} m 局部注入"
                   if str(first["source_mode"]) == "radius" else "整列注入（包原源项）")
    fig.suptitle(f"B106 90 s 冻结缝宽上的支撑剂运移（Q=0.02 m³/s，μ=30 mPa·s，{source_text}）\n"
                 "灰：w<3d$_p$ 颗粒不可动；虚线：有效支撑 φ$_b$≥0.05；黑线：密实堆积；红线：裂缝前缘；"
                 "蓝圈：注入源区；蓝点：射孔", fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"fig_proppant_fields.{suffix}", dpi=300)
    plt.close(fig)


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="run_b106_proppant.py 的输出目录")
    OUT = parser.parse_args().out
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    names = [s.name for s in schemes()]
    rows = {}
    with (OUT / "summary.csv").open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            rows[(r["case_id"], names.index(r["scheme"]))] = r
    check = source_check(rows)
    with (OUT / "source_check.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(check[0]))
        writer.writeheader()
        writer.writerows(check)
    for c in check:
        logger.info("%s %-6s %-14s 源区 %d 格 w %.2f–%.2f mm（w<3d %.0f%%）｜中间列 φ 中位 %.3f vs 邻列 %.3f",
                    c["case_id"], c["shape"], c["scheme"], c["source_cells"], c["source_w_min_mm"],
                    c["source_w_max_mm"], 100 * c["source_cells_immobile"], c["centre_phi_median"],
                    c["side_phi_median"])
    plot_fields(rows)
    logger.info("图：%s", (OUT / "fig_proppant_fields.png").resolve())


if __name__ == "__main__":
    main()
