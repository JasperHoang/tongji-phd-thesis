"""B106 长7 134个射孔深度的缝长—缝高对比图（第2章 图2.8 重绘）。

运行：python plot_length_height.py
输入：data/ 下由 prepare_data.py 从90 s NPZ快照导出的CSV；本脚本不读NPZ、不求解裂缝。
输出：outputs/fig_length_height.png（600 dpi）、.pdf、.svg 与 render_metadata.json（长度版）；
     outputs/fig_width_height.* 与 render_metadata_width.json（宽度版：(b)小提琴改表逐深度行最大裂缝宽度
     w(z)，贴图与小提琴共用右侧色标、不画贴图小色标，图例统一称“宽度”）。
版面按A4横排页 1:1 设计（23.2×13.6 cm），插入Word时保持原尺寸即为设计字号。

(a) 地层小层柱＋井旁原生σh,min与静态E合并道；(b) 每个射孔深度一个“长度小提琴”：
逐深度行的裂缝占据网格数×hx，宽度与颜色（截取viridis）同表L(z)；黑点为最大裂缝开度所在深度
（数据为注入列x=0上的最大开度行），
品红圈为工字型裂缝注入列的两个开度峰；
(c) 逐深度行扫描的最大缝长L_max、逐列扫描的最大缝高H_max，以及L_max所在深度行的左、右半长。
所有子图以K层土色为地质背景。
(b) 上另贴5个典型裂缝面（PlotConfig.insets）：按前缘裁剪的开度场，同一比例、真实纵横比，
透明底、无坐标；沿1:1射孔线两侧的平行线作对角稀疏矩阵式排布（layout_insets自动求解），
箭头指向该例射孔点。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 后台绘图，不依赖交互窗口。
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import MultipleLocator

from inset_layout import draw_insets

logger = logging.getLogger(__name__)


# ==================== 常用修改项 ====================
@dataclass(frozen=True)
class PlotConfig:
    dpi: int = 600
    font_scale: float = 1.0
    font_families: tuple[str, ...] = ("Microsoft YaHei", "Arial", "DejaVu Sans")
    math_font: str = "Arial"
    # (b)小提琴表达的量："length"＝逐深度行横向占据长度 L(z)；"width"＝逐深度行最大裂缝宽度 w(z)
    # （整格平均开度沿x取最大，同图3代码包）。两种口径分别导出 fig_length_height.* 与 fig_width_height.*。
    violin_quantity: str = "length"
    # L(z)色谱：基础色谱取 length_cmap_range 区间（viridis去掉过暗紫端与过亮黄端），与贴图开度的jet区分。
    length_cmap: str = "viridis"
    length_cmap_range: tuple[float, float] = (0.10, 0.88)
    length_limits_m: tuple[float, float] = (0.0, 110.0)
    # w(z)色谱：与贴图同一物理量，沿用图3的jet 0–3 mm；宽度版贴图也用这一色谱，与小提琴共用右侧色标。
    width_cmap: str = "jet"
    width_cmap_range: tuple[float, float] = (0.0, 1.0)
    width_limits_mm: tuple[float, float] = (0.0, 3.0)
    # 色标上限长度对应的小提琴总宽 / 相邻射孔间距；<1 保证相邻小提琴不重叠。
    violin_fill_of_spacing: float = 0.88
    earth_colors: tuple[str, ...] = ("#f5f2eb", "#e4d8c4", "#cfc8bd")
    stress_color_limits_MPa: tuple[float, float] = (18, 30)
    stress_axis_MPa: tuple[float, float] = (18, 30)
    young_axis_GPa: tuple[float, float] = (10, 50)
    length_axis_m: tuple[float, float] = (0, 130)
    depth_padding_m: float = 3.0
    perforation_padding_m: float = 1.5
    # 版面（英寸）。地层柱、地质力学道、主图零间隙；(c)与(b)同宽并共用x轴。
    width_in: float = 9.15  # 23.24 cm：A4横排、左右页边距3.17 cm时的版心宽23.36 cm
    left_in: float = 0.56
    strata_in: float = 0.48
    track_in: float = 0.95
    right_in: float = 0.62
    colorbar_gap_in: float = 0.08
    colorbar_in: float = 0.10
    top_in: float = 0.67
    main_in: float = 2.78
    row_gap_in: float = 0.50
    bottom_panel_in: float = 1.00
    bottom_margin_in: float = 0.42
    ink: str = "#1d3442"
    muted: str = "#5b6e7a"
    stress_color: str = "#26323a"
    young_color: str = "#13806f"
    length_color: str = "#2166ac"
    height_color: str = "#d6604d"
    # (c)中L_max所在深度行的左、右半长：与L_max蓝、H_max红区分，线型也不同（灰度下可辨）。
    left_half_color: str = "#1b9e77"
    right_half_color: str = "#7570b3"
    lobe_color: str = "#d01c8b"
    strata_line_color: str = "#3b4a52"
    # (b)中的典型裂缝面贴图：(案例, 形态名, 所在侧)。对角稀疏矩阵式排布：同侧贴图中心落在同一条
    # 平行于1:1射孔深度线的直线上；"below"在1:1线左下方、标签在贴图上方，"above"在右上方、标签在下方。
    # 同侧按射孔深度由浅到深从左到右；与1:1线的距离和沿线位置由 layout_insets 自动求解。
    insets: tuple[tuple[str, str, str], ...] = (
        ("u020", "倒T型", "below"),
        ("u041", "正T型", "below"),
        ("u043", "正工字型", "below"),
        ("u052", "长条形", "above"),
        ("u062", "倒工字型", "above"),
        ("u127", "椭圆形", "above"),
    )
    inset_scale_in_per_m: float = 0.012  # 所有贴图同一比例、真实纵横比
    inset_pad_m: float = 0.5  # 无边框，仅留前缘线宽余量
    inset_gap_in: float = 0.08        # 同侧相邻贴图单元（贴图＋标签）的水平间隙
    inset_label_gap_in: float = 0.02  # 标签与贴图之间
    inset_clearance_in: float = 0.03  # 与小提琴、1:1线、色标、(b)边框的最小距离
    inset_symmetric_offset: bool = True  # 上下两侧与1:1线等距（对称带状）；False则各侧单独求最近
    inset_search_step_MD: float = 0.5
    inset_max_extra_spacing_MD: float = 60.0  # 同侧间距在最小可行值之上最多再放宽多少
    inset_candidates_checked: int = 200
    # 以下三项只用于长度版：贴图自带的开度色谱与小色标。宽度版贴图改用 width_cmap/width_limits_mm。
    inset_cmap: str = "jet"
    inset_aperture_limits_mm: tuple[float, float] = (0.0, 3.0)
    # 裂缝开度色标在(b)中的位置：(左x, 右x, 色条上缘y)，单位 MD m；放在浅部小提琴与u052贴图之间的空白。
    inset_colorbar_MD: tuple[float, float, float] = (1844.0, 1862.0, 1820.0)


CONFIG = PlotConfig()
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILES = ("case_metrics.csv", "row_lengths.csv", "native_layer_intervals.csv",
               "well_geology_samples.csv", "strata_intervals.csv", "inset_cells.csv",
               "inset_fronts.csv")
# 颜色只区分地层小层（同一亚段深浅交替），不代表砂岩/泥岩岩性。
STRATA_FILL = {
    "长6₁": "#e6e7e9", "长6₂": "#dcdee1", "长6₃": "#e3e4e7",
    "长7₁¹": "#d4e3ec", "长7₁²": "#b8d1e0", "长7₂¹": "#d8e8d2", "长7₂²": "#bcd4b3",
    "长7₃": "#ead6db",
}
SUBSCRIPTS = dict(zip("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
SUPERSCRIPTS = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789"))


@dataclass(frozen=True)
class Case:
    case_id: str
    injection_MD_m: float
    front_top_MD_m: float
    front_bottom_MD_m: float
    L_max_m: float
    H_max_m: float
    body_MD_m: float
    lobe_peaks_MD_m: tuple[float, ...]
    L_left_half_m: float   # L_max所在深度行：注入点到最左活动格外缘
    L_right_half_m: float  # L_max所在深度行：注入点到最右活动格外缘


@dataclass(frozen=True)
class Row:
    top_MD_m: float
    bottom_MD_m: float
    length_m: float
    aperture_mm: float  # 该深度行最大裂缝宽度：活动格整格平均开度沿x取最大

    def value(self, quantity: str) -> float:
        """小提琴宽度所表达的量：length → L(z) / m，width → w(z) / mm。"""
        return self.length_m if quantity == "length" else self.aperture_mm


@dataclass(frozen=True)
class Layer:
    grid_k: int
    top_MD_m: float
    bottom_MD_m: float
    stress_MPa: float
    young_GPa: float


@dataclass(frozen=True)
class Stratum:
    name: str
    top_surface: str
    bottom_surface: str
    top_MD_m: float
    bottom_MD_m: float
    k_first: int
    k_last: int


@dataclass(frozen=True)
class FractureFace:
    """贴图用裂缝面：规则网格上的整格平均开度（非活动格为掩码）与原始前缘段(x1,u1,x2,u2)。"""
    x_edges: np.ndarray
    u_edges: np.ndarray
    aperture_mm: np.ma.MaskedArray
    front: np.ndarray
    injection_u_m: float


@dataclass
class Dataset:
    cases: list[Case]
    rows: dict[str, list[Row]]
    layers: list[Layer]
    strata: list[Stratum]
    faces: dict[str, FractureFace]
    input_sha256: dict[str, str]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_faces(data_dir: Path, info: dict[str, tuple[float, float, float]]) -> dict[str, FractureFace]:
    """把贴图案例的活动网格重排回规则网格；网格间距与注入深度u取自 case_metrics。"""
    cells: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    fronts: dict[str, list[list[float]]] = defaultdict(list)
    for r in read_csv(data_dir / "inset_cells.csv"):
        cells[r["case_id"]].append((float(r["x_m"]), float(r["u_m"]), float(r["aperture_mm"])))
    for r in read_csv(data_dir / "inset_fronts.csv"):
        fronts[r["case_id"]].append([float(r[k]) for k in ("x1_m", "u1_m", "x2_m", "u2_m")])
    faces = {}
    for cid, values in cells.items():
        hx, hy, injection_u = info[cid]
        a = np.array(values)
        ix = np.rint((a[:, 0] - a[:, 0].min()) / hx).astype(int)
        iu = np.rint((a[:, 1] - a[:, 1].min()) / hy).astype(int)
        if not (np.allclose(a[:, 0].min() + ix * hx, a[:, 0]) and np.allclose(a[:, 1].min() + iu * hy, a[:, 1])):
            raise ValueError(f"{cid} 的贴图网格不是规则网格。")
        grid = np.ma.masked_all((iu.max() + 1, ix.max() + 1))
        grid[iu, ix] = a[:, 2]
        x0, u0 = a[:, 0].min() - hx / 2, a[:, 1].min() - hy / 2
        faces[cid] = FractureFace(x0 + hx * np.arange(ix.max() + 2), u0 + hy * np.arange(iu.max() + 2),
                                  grid, np.array(fronts[cid]), injection_u)
    return faces


def load_data(data_dir: Path) -> Dataset:
    """读取数据CSV并检查案例、深度行、层位与贴图的完整性。"""
    metrics = read_csv(data_dir / "case_metrics.csv")
    cases = [Case(
        r["case_id"], float(r["injection_MD_m"]), float(r["front_top_MD_m"]),
        float(r["front_bottom_MD_m"]), float(r["L_max_m"]), float(r["H_max_m"]),
        float(r["body_MD_m"]),
        tuple(float(v) for v in r["lobe_peak_MD_m"].split(";")) if int(r["lobe_count"]) >= 2 else (),
        float(r["L_left_half_m"]), float(r["L_right_half_m"]),
    ) for r in metrics]
    faces = load_faces(data_dir, {r["case_id"]: (float(r["hx_m"]), float(r["hy_m"]), float(r["u_m"]))
                                  for r in metrics})
    rows: dict[str, list[Row]] = defaultdict(list)
    for r in read_csv(data_dir / "row_lengths.csv"):
        rows[r["case_id"]].append(Row(float(r["row_top_MD_m"]), float(r["row_bottom_MD_m"]),
                                      float(r["length_count_m"]), float(r["max_aperture_mm"])))
    samples: dict[int, dict[str, str]] = {}
    for r in read_csv(data_dir / "well_geology_samples.csv"):
        samples.setdefault(int(float(r["grid_k"])), r)
    layers = [Layer(int(r["grid_k"]), float(r["top_MD_m"]), float(r["bottom_MD_m"]),
                    float(samples[int(r["grid_k"])]["minimum_stress_MPa"]),
                    float(samples[int(r["grid_k"])]["young_modulus_GPa"]))
              for r in read_csv(data_dir / "native_layer_intervals.csv")]
    strata = []
    for r in read_csv(data_dir / "strata_intervals.csv"):
        top, bottom = float(r["top_MD_m"]), float(r["bottom_MD_m"])
        ks = [layer.grid_k for layer in layers
              if top <= (layer.top_MD_m + layer.bottom_MD_m) / 2 <= bottom]
        strata.append(Stratum(r["name"], r["top_surface"], r["bottom_surface"],
                              top, bottom, min(ks), max(ks)))
    ids = [case.case_id for case in cases]
    if not cases or len(set(ids)) != len(ids) or set(rows) != set(ids):
        raise ValueError("案例编号必须唯一，且与逐深度长度行完整对应。")
    if not np.all(np.diff([case.injection_MD_m for case in cases]) > 0):
        raise ValueError("案例必须按射孔MD由浅到深排列。")
    for case in cases:
        case_rows = rows[case.case_id]
        if (min(row.length_m for row in case_rows) <= 0
                or not np.isclose(max(row.length_m for row in case_rows), case.L_max_m)
                or any(row.bottom_MD_m <= row.top_MD_m for row in case_rows)
                or any(not np.isfinite(row.aperture_mm) or row.aperture_mm < 0 for row in case_rows)):
            raise ValueError(f"{case.case_id} 的逐行长度、宽度或深度区间无效。")
    return Dataset(cases, dict(rows), layers, strata, faces,
                   {name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
                    for name in INPUT_FILES})


def tex(text: str) -> str:
    """Unicode上下标改写为mathtext（微软雅黑缺₁₂₃字形）：'长7₁¹' → '长7$_{1}^{1}$'。"""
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


def fs(size: float, cfg: PlotConfig) -> float:
    return size * cfg.font_scale


def configure_style(cfg: PlotConfig) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": list(cfg.font_families),
        "font.size": fs(8, cfg), "axes.linewidth": 0.6, "xtick.major.width": .6,
        "ytick.major.width": .6, "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "xtick.labelsize": fs(7.5, cfg), "ytick.labelsize": fs(7.5, cfg),
        "mathtext.fontset": "custom", "mathtext.rm": cfg.math_font,
        "mathtext.it": f"{cfg.math_font}:italic", "mathtext.bf": f"{cfg.math_font}:bold",
        "svg.fonttype": "none", "pdf.fonttype": 42, "axes.unicode_minus": False,
        "figure.facecolor": "white", "savefig.facecolor": "white", "hatch.linewidth": 0.4,
    })


def style_spines(ax: Axes, color: str = "#526875") -> None:
    for spine in ax.spines.values():
        spine.set_color(color)
        spine.set_linewidth(.6)


def draw_layer_background(ax: Axes, data: Dataset, lo: float, hi: float, cfg: PlotConfig,
                          vertical: bool = False) -> None:
    """K层土色背景（井旁原生σh,min 18–30 MPa映射）；地质资料以外画斜线。vertical=True沿x铺色。"""
    earth = LinearSegmentedColormap.from_list("geological_earth", cfg.earth_colors)
    norm = Normalize(*cfg.stress_color_limits_MPa)
    span, line = (ax.axvspan, ax.axvline) if vertical else (ax.axhspan, ax.axhline)
    for layer in data.layers:
        if layer.bottom_MD_m < lo or layer.top_MD_m > hi:
            continue
        span(layer.top_MD_m, layer.bottom_MD_m, facecolor=earth(norm(layer.stress_MPa)),
             edgecolor="none", zorder=0)
        line(layer.top_MD_m, color="#7d929b", alpha=.4, lw=.2, zorder=.5)
    native = (data.layers[0].top_MD_m, data.layers[-1].bottom_MD_m)
    for low, high in ((lo, native[0]), (native[1], hi)):
        if high > low:
            span(low, high, facecolor="#f6f7f8", edgecolor="#c4cbd0", hatch="////", lw=0, zorder=0)


def draw_strata_lines(ax: Axes, data: Dataset, lo: float, hi: float, cfg: PlotConfig,
                      vertical: bool = False) -> None:
    line = ax.axvline if vertical else ax.axhline
    bounds = sorted({s.top_MD_m for s in data.strata} | {s.bottom_MD_m for s in data.strata})
    for value in bounds:
        if lo < value < hi:
            line(value, color=cfg.strata_line_color, lw=.7, ls=(0, (4, 2)), alpha=.85, zorder=1.2,
                 gid="strata_line")


def break_lines_under_text(fig: Figure, ax: Axes, pad_pt: float = 2.0) -> list[dict]:
    """(b)中水平地层小层界线在文字处断开（同等值线标注做法），文字无白框时仍清楚可读。

    断口取文字框左右各加 pad_pt，坐标换成轴分数，与出图dpi无关。返回每条断开线的MD与所让文字。
    """
    fig.canvas.draw()  # 坐标轴标签等位置在绘制时才确定
    renderer = fig.canvas.get_renderer()
    pad = pad_pt * fig.dpi / 72
    frame = ax.get_window_extent(renderer)
    to_axes = ax.transAxes.inverted()
    texts = [(t, Text.get_window_extent(t, renderer)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    breaks = []
    for line in ax.get_lines():
        if line.get_gid() != "strata_line":
            continue
        y_MD = float(line.get_ydata()[0])
        y = ax.transData.transform((0, y_MD))[1]
        gaps = sorted((max(0.0, to_axes.transform((b.x0 - pad, y))[0]),
                       min(1.0, to_axes.transform((b.x1 + pad, y))[0]), t.get_text())
                      for t, b in texts
                      if b.y0 - pad < y < b.y1 + pad and b.x1 > frame.x0 and b.x0 < frame.x1)
        if not gaps:
            continue
        xs, cursor = [], 0.0
        for start, end, _ in gaps:
            if start > cursor:
                xs += [cursor, start, np.nan]
            cursor = max(cursor, end)
        if cursor < 1.0:
            xs += [cursor, 1.0]
        line.set_data(xs, [y_MD if np.isfinite(x) else np.nan for x in xs])
        breaks.append({"MD_m": y_MD, "texts": [g[2] for g in gaps],
                       "gaps_axes_fraction": [[float(g[0]), float(g[1])] for g in gaps]})
    return breaks


def draw_strata_column(ax: Axes, data: Dataset, lo: float, hi: float, cfg: PlotConfig) -> None:
    """地层小层柱：小层标签＋所含原生K层；细线为K层界，颜色只区分小层。"""
    points_per_m = cfg.main_in * 72 / (hi - lo)
    for stratum in data.strata:
        top, bottom = max(stratum.top_MD_m, lo), min(stratum.bottom_MD_m, hi)
        if bottom <= top:
            continue
        ax.add_patch(Rectangle((0, top), 1, bottom - top, facecolor=STRATA_FILL[stratum.name],
                               edgecolor="none", zorder=0))
        middle, height_pt = (top + bottom) / 2, (bottom - top) * points_per_m
        if height_pt >= 26:
            ax.text(.5, middle - 5 / points_per_m, tex(stratum.name), ha="center", va="center",
                    fontsize=fs(8.5, cfg), color=cfg.ink, zorder=3)
            ax.text(.5, middle + 7 / points_per_m, f"K{stratum.k_first}–{stratum.k_last}",
                    ha="center", va="center", fontsize=fs(6.5, cfg), color=cfg.muted, zorder=3)
        elif height_pt >= 8:
            ax.text(.5, middle, tex(stratum.name), ha="center", va="center",
                    fontsize=fs(7.5, cfg), color=cfg.ink, zorder=3)
    for layer in data.layers:
        if lo < layer.top_MD_m < hi:
            ax.axhline(layer.top_MD_m, color="#8a9aa3", lw=.2, alpha=.55, zorder=1)
    native_bottom = data.layers[-1].bottom_MD_m
    if native_bottom < hi:
        ax.axhspan(native_bottom, hi, facecolor="#f6f7f8", edgecolor="#c4cbd0", hatch="////",
                   lw=0, zorder=0)
    draw_strata_lines(ax, data, lo, hi, cfg)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_ylim(hi, lo)
    ax.set_ylabel("近似测深 MD / m", fontsize=fs(8.5, cfg), labelpad=4, color=cfg.ink)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_minor_locator(MultipleLocator(10))
    ax.tick_params(axis="y", pad=2)
    ax.text(.5, 1.03, "地层\n小层", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=fs(7.5, cfg), color=cfg.ink, linespacing=1.1)
    style_spines(ax)


def layer_steps(data: Dataset, key: str, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for layer in data.layers:
        if layer.bottom_MD_m < lo or layer.top_MD_m > hi:
            continue
        value = getattr(layer, key)
        xs += [value, value]
        ys += [layer.top_MD_m, layer.bottom_MD_m]
    return np.array(xs), np.array(ys)


def draw_geomechanics_track(ax: Axes, data: Dataset, lo: float, hi: float,
                            cfg: PlotConfig) -> Axes:
    """σh,min（下轴）与静态E（上轴）合并道；数值为x=0原生K层阶梯值。"""
    draw_layer_background(ax, data, lo, hi, cfg)
    draw_strata_lines(ax, data, lo, hi, cfg)
    young_ax = ax.twiny()
    x, y = layer_steps(data, "stress_MPa", lo, hi)
    ax.plot(x, y, color=cfg.stress_color, lw=1.0, zorder=3)
    x, y = layer_steps(data, "young_GPa", lo, hi)
    young_ax.plot(x, y, color=cfg.young_color, lw=.85, zorder=3)
    ax.set_xlim(*cfg.stress_axis_MPa)
    ax.set_xticks([20, 24, 28])
    young_ax.set_xlim(*cfg.young_axis_GPa)
    young_ax.set_xticks([15, 30, 45])
    for axis, color, label, side in (
            (ax, cfg.stress_color, "最小水平主应力\nσ$_\\mathrm{h,min}$ / MPa", "bottom"),
            (young_ax, cfg.young_color, "静态杨氏模量\nE / GPa", "top")):
        axis.tick_params(axis="x", colors=color, pad=2)
        axis.set_xlabel(label, color=color, fontsize=fs(8, cfg), labelpad=3.5, linespacing=1.15)
        axis.xaxis.set_label_position(side)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.grid(axis="x", color="#637480", lw=.4, alpha=.25)
    style_spines(ax)
    style_spines(young_ax)
    ax.spines["bottom"].set_color(cfg.stress_color)
    young_ax.spines["top"].set_color(cfg.young_color)
    return young_ax


def violin_outline(center: float, rows: list[Row], scale: float,
                   quantity: str = "length") -> list[np.ndarray]:
    """沿行边界走右缘向下、左缘向上的阶梯闭合轮廓；纵向不相邻的行段各成一个轮廓。"""
    groups, current = [], [rows[0]]
    for row in rows[1:]:
        if abs(row.top_MD_m - current[-1].bottom_MD_m) > 1e-6:
            groups.append(current)
            current = []
        current.append(row)
    groups.append(current)
    outlines = []
    for group in groups:
        right = [(center + r.value(quantity) * scale / 2, y)
                 for r in group for y in (r.top_MD_m, r.bottom_MD_m)]
        left = [(2 * center - x, y) for x, y in reversed(right)]
        outlines.append(np.array(right + left))
    return outlines


def truncated_cmap(name: str, value_range: tuple[float, float]) -> LinearSegmentedColormap:
    """取基础色谱 name 的 value_range 区间（如 viridis 0.10–0.88）。"""
    lo, hi = value_range
    base = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(f"{name}_trunc", base(np.linspace(lo, hi, 256)))


@dataclass(frozen=True)
class ViolinSpec:
    """(b)小提琴所表达量的色谱、量程与图面文字。"""
    quantity: str
    cmap: LinearSegmentedColormap
    limits: tuple[float, float]
    tick_step: float
    unit: str
    title: str
    colorbar_label: str
    legend_label: str
    aperture_word: str        # 图例里w的称呼：长度版沿用“开度”，宽度版统一为“宽度”
    shares_inset_scale: bool  # True：贴图与小提琴共用右侧色标，不再画贴图自己的小色标
    lobe_label: str           # 品红圈（工字型）图例文字


def violin_spec(cfg: PlotConfig) -> ViolinSpec:
    if cfg.violin_quantity == "length":
        return ViolinSpec("length", truncated_cmap(cfg.length_cmap, cfg.length_cmap_range),
                          cfg.length_limits_m, 20, "m",
                          "(b) 134个射孔深度的逐深度横向占据长度 L(z)、裂缝缝高与几何形态",
                          "深度行横向占据长度 L(z) / m", "L(z)：深度行裂缝占据网格数×1 m",
                          "开度", False, "工字型：注入列两个开度峰")
    if cfg.violin_quantity == "width":
        # 右侧色标同时给小提琴（行最大值w(z)）和贴图（逐格w）上色，标签只写物理量。
        return ViolinSpec("width", truncated_cmap(cfg.width_cmap, cfg.width_cmap_range),
                          cfg.width_limits_mm, 0.5, "mm",
                          "(b) 134个射孔深度的逐深度最大裂缝宽度 w(z)、裂缝缝高与几何形态",
                          "裂缝宽度 w / mm", "w(z)：深度行最大裂缝宽度", "宽度", True,
                          "工字型：注入列宽度双峰")
    raise ValueError(f"violin_quantity 只能是 length 或 width，收到 {cfg.violin_quantity!r}。")


class GradientHandler(HandlerBase):
    """图例色块画成由浅到深的渐变，示意K层背景颜色随σh,min升高而加深。"""

    def __init__(self, cmap, steps: int = 12) -> None:
        super().__init__()
        self.cmap, self.steps = cmap, steps

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        step = width / self.steps
        artists = [Rectangle((-xdescent + i * step, -ydescent), step, height, transform=trans,
                             facecolor=self.cmap(i / (self.steps - 1)), edgecolor="none")
                   for i in range(self.steps)]
        artists.append(Rectangle((-xdescent, -ydescent), width, height, transform=trans,
                                 facecolor="none", edgecolor="#7d929b", lw=.3))
        return artists


def draw_violins(ax: Axes, data: Dataset, scale: float, cfg: PlotConfig) -> list[dict]:
    spec = violin_spec(cfg)
    cmap, norm, q = spec.cmap, Normalize(*spec.limits), spec.quantity
    quads, colors, rendered = [], [], []
    for case in data.cases:
        rows, c = data.rows[case.case_id], case.injection_MD_m
        for row in rows:
            half = row.value(q) * scale / 2
            quads.append([(c - half, row.top_MD_m), (c + half, row.top_MD_m),
                          (c + half, row.bottom_MD_m), (c - half, row.bottom_MD_m)])
            colors.append(cmap(norm(row.value(q))))
        outlines = violin_outline(c, rows, scale, q)
        for outline in outlines:
            ax.add_patch(Polygon(outline, closed=True, facecolor="none", edgecolor="#1b252b",
                                 lw=.3, joinstyle="miter", zorder=3.2))
        widths = [np.ptp(outline[:, 0]) for outline in outlines]
        rendered.append({
            "case_id": case.case_id, "center_MD_m": c, "rows": len(rows),
            "outline_parts": len(outlines), "top_MD_m": rows[0].top_MD_m,
            "bottom_MD_m": rows[-1].bottom_MD_m, "max_width_MD_m": float(max(widths)),
            "max_width_as_value": float(max(widths) / scale),
        })
    ax.add_collection(PolyCollection(quads, facecolors=colors, edgecolors=colors,
                                     linewidths=.1, zorder=3))
    return rendered


def draw_main(ax: Axes, data: Dataset, lo: float, hi: float, xlim: tuple[float, float],
              scale: float, cfg: PlotConfig) -> list[dict]:
    draw_layer_background(ax, data, lo, hi, cfg)
    draw_strata_lines(ax, data, lo, hi, cfg)
    rendered = draw_violins(ax, data, scale, cfg)
    ax.plot(xlim, xlim, color="#2f3b42", lw=.7, ls=(0, (5, 3)), alpha=.85, zorder=4)
    ax.scatter([c.injection_MD_m for c in data.cases], [c.body_MD_m for c in data.cases], s=5,
               color="black", edgecolor="white", linewidth=.3, zorder=6)
    lobe_x = [c.injection_MD_m for c in data.cases for _ in c.lobe_peaks_MD_m]
    lobe_y = [y for c in data.cases for y in c.lobe_peaks_MD_m]
    ax.scatter(lobe_x, lobe_y, s=24, facecolor="none", edgecolor=cfg.lobe_color, linewidth=1.0,
               zorder=7, path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
    ax.set_xlim(*xlim)
    ax.tick_params(axis="x", labelbottom=False)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_title(violin_spec(cfg).title, loc="left", fontsize=fs(9, cfg), color=cfg.ink, pad=4)
    style_spines(ax)
    return rendered


def draw_legend(ax: Axes, cfg: PlotConfig) -> None:
    """(b)与背景的图例，放在(a)下方、(c)左侧的空白区，不遮挡数据。"""
    ax.set_axis_off()
    earth = LinearSegmentedColormap.from_list("geological_earth", cfg.earth_colors)
    stress_handle = Patch(label="K层背景：颜色越深，σ$_\\mathrm{h,min}$越高")
    spec = violin_spec(cfg)
    handles = [
        Patch(facecolor=spec.cmap(.62), edgecolor="#1b252b", lw=.4, label=spec.legend_label),
        Line2D([], [], color="#2f3b42", lw=.7, ls=(0, (5, 3)), label="射孔深度（1:1）"),
        Line2D([], [], marker="o", ls="none", markersize=3, markerfacecolor="black",
               markeredgecolor="white", markeredgewidth=.3, label=f"最大裂缝{spec.aperture_word}所在深度"),
        Line2D([], [], marker="o", ls="none", markersize=5.5, markerfacecolor="none",
               markeredgecolor=cfg.lobe_color, markeredgewidth=1.0,
               label=spec.lobe_label),
        Line2D([], [], color=cfg.strata_line_color, lw=.7, ls=(0, (4, 2)), label="地层小层界线"),
        stress_handle,
        Patch(facecolor="#f6f7f8", edgecolor="#c4cbd0", hatch="////", lw=.3, label="地质资料未覆盖"),
    ]
    legend = ax.legend(handles=handles, handler_map={stress_handle: GradientHandler(earth)},
                       loc="upper left", bbox_to_anchor=(0, 1),
                       borderaxespad=0, fontsize=fs(7, cfg), frameon=True, framealpha=1,
                       edgecolor="#b8c2c8", handlelength=1.8, handleheight=.9, borderpad=.5,
                       labelspacing=.42)
    legend.get_frame().set_linewidth(.5)


def draw_length_height(ax: Axes, data: Dataset, xlim: tuple[float, float],
                       cfg: PlotConfig) -> dict[str, list[float]]:
    """(c)：L_max、H_max，以及L_max所在深度行的左、右半长；返回实际绘制的各曲线y值供核验。"""
    draw_layer_background(ax, data, *xlim, cfg, vertical=True)
    draw_strata_lines(ax, data, *xlim, cfg, vertical=True)
    x = [case.injection_MD_m for case in data.cases]
    series = {
        "L_max_m": ax.plot(x, [c.L_max_m for c in data.cases], color=cfg.length_color, lw=1.3,
                           zorder=4, label="最大缝长 L$_\\mathrm{max}$（逐深度行扫描）")[0],
        "H_max_m": ax.plot(x, [c.H_max_m for c in data.cases], color=cfg.height_color, lw=1.3,
                           ls=(0, (4.5, 1.8)), zorder=4,
                           label="最大缝高 H$_\\mathrm{max}$（逐列扫描）")[0],
        "L_left_half_m": ax.plot(x, [c.L_left_half_m for c in data.cases], color=cfg.left_half_color,
                                 lw=1.0, ls=(0, (5, 1.5, 1, 1.5)), zorder=4,
                                 label="左半长（L$_\\mathrm{max}$所在深度行）")[0],
        "L_right_half_m": ax.plot(x, [c.L_right_half_m for c in data.cases],
                                  color=cfg.right_half_color, lw=1.0, ls=(0, (1.2, 1.2)), zorder=4,
                                  label="右半长（L$_\\mathrm{max}$所在深度行）")[0],
    }
    top = cfg.length_axis_m[1]
    for stratum in data.strata:
        left, right = max(stratum.top_MD_m, xlim[0]), min(stratum.bottom_MD_m, xlim[1])
        if right - left >= 8:
            ax.text((left + right) / 2, top - 3, tex(stratum.name), ha="center", va="top",
                    fontsize=fs(7.5, cfg), color=cfg.ink, zorder=5,
                    path_effects=[pe.withStroke(linewidth=2, foreground="white", alpha=.8)])
    ax.set_xlim(*xlim)
    ax.set_ylim(*cfg.length_axis_m)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(MultipleLocator(40))
    ax.yaxis.set_minor_locator(MultipleLocator(20))
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.tick_params(axis="both", pad=2)
    ax.grid(axis="y", which="both", color="#637480", lw=.4, alpha=.3, zorder=1)
    ax.set_xlabel("射孔深度（近似测深 MD）/ m", fontsize=fs(8.5, cfg), labelpad=2, color=cfg.ink)
    ax.set_ylabel("长度 / m", fontsize=fs(8.5, cfg), labelpad=3, color=cfg.ink)
    ax.set_title("(c) 最大缝长与最大缝高随射孔深度变化", loc="left", fontsize=fs(9, cfg),
                 color=cfg.ink, pad=4)
    legend = ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=fs(7.5, cfg),
                       frameon=False, ncol=2, columnspacing=1.2, handlelength=2.4,
                       borderaxespad=.15, borderpad=.2)
    legend.set_zorder(8)
    style_spines(ax)
    return {name: [float(v) for v in line.get_ydata()] for name, line in series.items()}


def build_figure(data: Dataset, cfg: PlotConfig) -> tuple[Figure, dict]:
    configure_style(cfg)
    W = cfg.width_in
    H = cfg.bottom_margin_in + cfg.bottom_panel_in + cfg.row_gap_in + cfg.main_in + cfg.top_in
    rect = lambda x, y, w, h: [x / W, y / H, w / W, h / H]  # noqa: E731
    lo = min(c.front_top_MD_m for c in data.cases) - cfg.depth_padding_m
    hi = max(c.front_bottom_MD_m for c in data.cases) + cfg.depth_padding_m
    xlim = (data.cases[0].injection_MD_m - cfg.perforation_padding_m,
            data.cases[-1].injection_MD_m + cfg.perforation_padding_m)
    spacing = float(np.median(np.diff([c.injection_MD_m for c in data.cases])))
    spec = violin_spec(cfg)
    scale = cfg.violin_fill_of_spacing * spacing / spec.limits[1]
    largest = max(row.value(spec.quantity) for rows in data.rows.values() for row in rows)
    if largest > spec.limits[1]:
        raise ValueError(f"小提琴最大值 {largest} {spec.unit} 超过色标上限 {spec.limits[1]}，"
                         "色标会饱和、相邻小提琴会重叠；请调大 PlotConfig 中对应的 *_limits。")

    y_bottom = cfg.bottom_margin_in
    y_main = y_bottom + cfg.bottom_panel_in + cfg.row_gap_in
    x_track = cfg.left_in + cfg.strata_in
    x_main = x_track + cfg.track_in
    main_w = W - x_main - cfg.right_in
    fig = plt.figure(figsize=(W, H))
    ax_strata = fig.add_axes(rect(cfg.left_in, y_main, cfg.strata_in, cfg.main_in))
    ax_track = fig.add_axes(rect(x_track, y_main, cfg.track_in, cfg.main_in), sharey=ax_strata)
    ax_main = fig.add_axes(rect(x_main, y_main, main_w, cfg.main_in), sharey=ax_strata)
    ax_lh = fig.add_axes(rect(x_main, y_bottom, main_w, cfg.bottom_panel_in), sharex=ax_main)
    # 图例区：(a)地质力学道x轴标签下方、(c)左侧；上缘让出约0.06 in避开σh,min轴标签。
    ax_legend = fig.add_axes(rect(.06, .06, x_main - .16, y_main - .59 - .06))
    cax = fig.add_axes(rect(x_main + main_w + cfg.colorbar_gap_in, y_main, cfg.colorbar_in,
                            cfg.main_in))

    draw_strata_column(ax_strata, data, lo, hi, cfg)
    young_ax = draw_geomechanics_track(ax_track, data, lo, hi, cfg)
    rendered = draw_main(ax_main, data, lo, hi, xlim, scale, cfg)
    panel_c = draw_length_height(ax_lh, data, xlim, cfg)
    draw_legend(ax_legend, cfg)
    ax_strata.set_ylim(hi, lo)
    shared = (spec.cmap, Normalize(*spec.limits)) if spec.shares_inset_scale else None
    insets, inset_collisions = draw_insets(fig, ax_main, data, scale, cfg, shared)
    fig.text(.04 / W, 1 - .06 / H, "(a) 地层与井旁地质力学参数", fontsize=fs(9, cfg),
             color=cfg.ink, va="top")
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*spec.limits), cmap=spec.cmap), cax=cax)
    cbar.set_ticks(np.arange(spec.limits[0], spec.limits[1] + spec.tick_step / 2, spec.tick_step))
    cbar.ax.tick_params(pad=2, length=2.5)
    cbar.set_label(spec.colorbar_label, fontsize=fs(8.5, cfg), labelpad=4)
    cbar.outline.set_linewidth(.5)
    strata_breaks = break_lines_under_text(fig, ax_main)
    gaps = [ax_track.get_position().x0 - ax_strata.get_position().x1,
            ax_main.get_position().x0 - ax_track.get_position().x1]
    if max(abs(g) for g in gaps) > 1e-12:
        raise RuntimeError("地层柱、地质力学道与主图之间存在空隙。")
    metadata = {
        "case_count": len(data.cases), "row_count": sum(map(len, data.rows.values())),
        "lobe_cases": [c.case_id for c in data.cases if c.lobe_peaks_MD_m],
        "strata": [asdict(s) for s in data.strata], "figure_inches": [W, H],
        "figure_cm": [W * 2.54, H * 2.54], "y_MD_range_m": [lo, hi], "x_MD_range_m": list(xlim),
        "violin_quantity": spec.quantity, "violin_unit": spec.unit, "violin_limits": list(spec.limits),
        "inset_colour_scale": "shared_with_violins" if shared else "own_colorbar",
        "case_spacing_MD_m": spacing, "violin_scale_MD_m_per_unit": scale,
        "violin_spacing_print_mm": spacing / (xlim[1] - xlim[0]) * main_w * 25.4,
        "track_gaps_figure_fraction": gaps,
        "young_axis_ticks": [float(v) for v in young_ax.get_xticks()], "config": asdict(cfg),
        "input_SHA256": data.input_sha256, "rendered_cases": rendered, "insets": insets,
        "inset_collisions": inset_collisions, "strata_line_breaks": strata_breaks,
        "panel_c_series": panel_c,
        "numpy_version": np.__version__, "matplotlib_version": matplotlib.__version__,
        "script_SHA256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inset_layout_SHA256": hashlib.sha256((BASE_DIR / "inset_layout.py").read_bytes()).hexdigest(),
    }
    return fig, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "data", help="输入CSV目录")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs", help="结果目录")
    parser.add_argument("--dpi", type=int, default=CONFIG.dpi, help="PNG分辨率，默认600")
    parser.add_argument("--font-scale", type=float, default=CONFIG.font_scale, help="字号倍率")
    parser.add_argument("--cmap", default=CONFIG.length_cmap,
                        help="L(z)基础色谱，默认viridis，按 length_cmap_range 截取")
    parser.add_argument("--quantity", choices=("length", "width", "both"), default="both",
                        help="(b)小提琴表达长度L(z)、宽度w(z)或两张都出，默认both")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.dpi <= 0 or not np.isfinite(args.font_scale) or args.font_scale <= 0:
        parser.error("dpi和字号倍率必须为正数。")
    data = load_data(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"length": ("fig_length_height", "render_metadata.json"),
               "width": ("fig_width_height", "render_metadata_width.json")}
    for quantity in (("length", "width") if args.quantity == "both" else (args.quantity,)):
        cfg = replace(CONFIG, dpi=args.dpi, font_scale=args.font_scale, length_cmap=args.cmap,
                      violin_quantity=quantity)
        stem, meta_name = outputs[quantity]
        fig, metadata = build_figure(data, cfg)
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(args.output_dir / f"{stem}.{suffix}", dpi=cfg.dpi)
        plt.close(fig)
        (args.output_dir / meta_name).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("已绘制%d个射孔深度（%s）：%s", len(data.cases), quantity,
                    (args.output_dir / f"{stem}.png").resolve())


if __name__ == "__main__":
    main()
