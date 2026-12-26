"""(b) 中典型裂缝面贴图的绘制与对角稀疏矩阵式自动排布，供 plot_length_height.py 调用。

只画按前缘裁剪的90 s开度场与前缘轮廓（透明底、无坐标）；layout_insets 把同侧贴图
等间距放在平行于1:1射孔线的直线上，并检查不压小提琴、标记、色标与彼此，箭头不穿过贴图、不交叉。
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.transforms import Bbox

if TYPE_CHECKING:  # 仅用于类型标注，避免与 plot_length_height 循环导入
    from plot_length_height import Dataset, PlotConfig

logger = logging.getLogger(__name__)


def fs(size: float, cfg: PlotConfig) -> float:
    """字号乘以全局倍率（与 plot_length_height.fs 相同）。"""
    return size * cfg.font_scale


def front_path(front: np.ndarray) -> MplPath:
    """前缘段首尾相连成闭合路径，不平滑、不取凸包（同 profiles_134/code/plot_profiles.py:42）。"""
    segments = np.asarray(front, dtype=float).reshape(-1, 2, 2)
    if not len(segments) or not np.isfinite(segments).all():
        raise ValueError("前缘段必须非空且有限。")
    tol = max(float(np.ptp(segments[..., 0])), float(np.ptp(segments[..., 1])), 1.0) * 1e-8
    remaining = set(range(len(segments)))
    vertices, codes = [], []
    while remaining:
        first = min(remaining)
        remaining.remove(first)
        start, end = segments[first].copy()
        component = [start, end]
        while not np.allclose(end, start, atol=tol, rtol=0):
            nxt = next((i for i in sorted(remaining)
                        if np.linalg.norm(segments[i, 0] - end) <= tol
                        or np.linalg.norm(segments[i, 1] - end) <= tol), None)
            if nxt is None:
                raise ValueError("前缘段不闭合，无法按前缘裁剪开度场。")
            remaining.remove(nxt)
            edge = segments[nxt]
            end = (edge[1] if np.linalg.norm(edge[0] - end) <= tol else edge[0]).copy()
            component.append(end)
        vertices.extend(component)
        codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(component) - 2) + [MplPath.CLOSEPOLY])
    return MplPath(np.asarray(vertices), np.asarray(codes))


def violin_row_bounds(data: Dataset, scale: float, quantity: str) -> tuple[np.ndarray, ...]:
    """所有小提琴深度行的(左x, 右x, 上缘MD, 下缘MD)，单位 MD m；quantity 同 PlotConfig.violin_quantity。"""
    xl, xr, top, bottom = [], [], [], []
    for case in data.cases:
        for row in data.rows[case.case_id]:
            half = row.value(quantity) * scale / 2
            xl.append(case.injection_MD_m - half)
            xr.append(case.injection_MD_m + half)
            top.append(row.top_MD_m)
            bottom.append(row.bottom_MD_m)
    return np.array(xl), np.array(xr), np.array(top), np.array(bottom)


def marker_points(data: Dataset) -> np.ndarray:
    """(b)中主体深度黑点与工字型开度峰圆圈的MD坐标(x, y)。"""
    body = [(c.injection_MD_m, c.body_MD_m) for c in data.cases]
    lobes = [(c.injection_MD_m, y) for c in data.cases for y in c.lobe_peaks_MD_m]
    return np.array(body + lobes)


def segment_hits_rect(p, q, rect) -> bool:
    """线段pq是否穿过矩形(x0, x1, y0, y1)内部（Liang–Barsky裁剪；仅擦边不算）。"""
    x0, x1, y0, y1 = rect
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pk, qk in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pk == 0:
            if qk <= 0:
                return False
            continue
        t = qk / pk
        if pk < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 >= t1:
            return False
    return True


def segments_cross(p1, p2, p3, p4) -> bool:
    """两条线段是否真正相交（端点相接不算）。"""
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (orient(p3, p4, p1) * orient(p3, p4, p2) < 0
            and orient(p1, p2, p3) * orient(p1, p2, p4) < 0)


@dataclass(frozen=True)
class PanelGeometry:
    """(b)坐标框：MD坐标与框内英寸坐标（框左下角为原点、y向上）的换算。"""
    origin_in: tuple[float, float]
    size_in: tuple[float, float]
    xlim: tuple[float, float]
    ylim: tuple[float, float]  # (框底MD, 框顶MD)；深度向下，框底MD更大

    @classmethod
    def of(cls, fig: Figure, ax: Axes) -> "PanelGeometry":
        W, H = fig.get_size_inches()
        pos = ax.get_position()
        return cls((pos.x0 * W, pos.y0 * H), (pos.width * W, pos.height * H),
                   tuple(ax.get_xlim()), tuple(ax.get_ylim()))

    def rel(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        X = (np.asarray(x, float) - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.size_in[0]
        Y = (np.asarray(y, float) - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.size_in[1]
        return X, Y

    def rel_box(self, bbox: Bbox, dpi: float) -> tuple[float, float, float, float]:
        ox, oy = self.origin_in
        return bbox.x0 / dpi - ox, bbox.x1 / dpi - ox, bbox.y0 / dpi - oy, bbox.y1 / dpi - oy


class Occupancy:
    """(b)框内已被小提琴、射孔线、标记和色标占据的区域：英寸栅格＋积分图，矩形查询O(1)。"""

    def __init__(self, geom: PanelGeometry, resolution_in: float, margin_in: float) -> None:
        self.geom, self.res, self.margin = geom, resolution_in, margin_in
        w, h = geom.size_in
        self.grid = np.zeros((int(np.ceil(h / self.res)), int(np.ceil(w / self.res))), bool)
        self.table: np.ndarray | None = None

    def _cells(self, value, size: int, up: bool) -> np.ndarray:
        rounded = np.ceil(np.asarray(value) / self.res) if up else np.floor(np.asarray(value) / self.res)
        return np.clip(rounded.astype(int), 0, size)

    def mark(self, x0, x1, y0, y1) -> None:
        """标记障碍物，外扩 margin 作为最小间距。"""
        ny, nx = self.grid.shape
        m = self.margin
        for a, b, c, d in zip(*(np.atleast_1d(v) for v in (x0, x1, y0, y1))):
            i0, i1 = self._cells(min(a, b) - m, nx, False), self._cells(max(a, b) + m, nx, True)
            j0, j1 = self._cells(min(c, d) - m, ny, False), self._cells(max(c, d) + m, ny, True)
            self.grid[j0:j1, i0:i1] = True
        self.table = None

    def free(self, x0, x1, y0, y1) -> np.ndarray:
        """矩形完全在框内（留 margin）且不碰任何障碍物。"""
        if self.table is None:
            self.table = np.zeros((self.grid.shape[0] + 1, self.grid.shape[1] + 1), np.int64)
            self.table[1:, 1:] = self.grid.cumsum(0).cumsum(1)
        ny, nx = self.grid.shape
        (w, h), m = self.geom.size_in, self.margin
        inside = (x0 >= m) & (x1 <= w - m) & (y0 >= m) & (y1 <= h - m)
        i0, i1 = self._cells(x0, nx, False), self._cells(x1, nx, True)
        j0, j1 = self._cells(y0, ny, False), self._cells(y1, ny, True)
        t = self.table
        return inside & (t[j1, i1] - t[j0, i1] - t[j1, i0] + t[j0, i0] == 0)


@dataclass(frozen=True)
class InsetUnit:
    """一张贴图及其标签的版面尺寸（英寸）。side="below"在1:1线左下、标签在上；"above"相反。"""
    case_id: str
    name: str
    side: str
    target_MD_m: float
    card_w: float
    card_h: float
    label_w: float
    label_h: float

    def rects(self, X, Y, gap: float) -> tuple[tuple, tuple, tuple]:
        """以卡片中心(X, Y)为基准返回(卡片, 标签, 整体)外框(x0, x1, y0, y1)，标签朝1:1线一侧。"""
        card = (X - self.card_w / 2, X + self.card_w / 2, Y - self.card_h / 2, Y + self.card_h / 2)
        low = Y + self.card_h / 2 + gap if self.side == "below" else Y - self.card_h / 2 - gap - self.label_h
        label = (X - self.label_w / 2, X + self.label_w / 2, low, low + self.label_h)
        unit = (np.minimum(card[0], label[0]), np.maximum(card[1], label[1]),
                np.minimum(card[2], label[2]), np.maximum(card[3], label[3]))
        return card, label, unit


def inset_label(shape_name: str, target_MD: float) -> str:
    """贴图标签：形态名＋射孔测深；图面不写案例编号。"""
    return f"{shape_name}\n射孔测深 {target_MD:.1f} m"


def label_style(cfg: PlotConfig) -> dict:
    return dict(fontsize=fs(6.8, cfg), linespacing=1.15, multialignment="center", ha="center")


def measure_label(fig: Figure, text: str, cfg: PlotConfig) -> tuple[float, float]:
    probe = fig.text(0, 0, text, **label_style(cfg))
    box = probe.get_window_extent(fig.canvas.get_renderer())
    probe.remove()
    return box.width / fig.dpi, box.height / fig.dpi


def build_occupancy(data: Dataset, scale: float, geom: PanelGeometry, colorbar_box: tuple | None,
                    cfg: PlotConfig) -> Occupancy:
    occ = Occupancy(geom, 0.01, cfg.inset_clearance_in)
    xl, xr, top, bottom = violin_row_bounds(data, scale, cfg.violin_quantity)
    X0, Y0 = geom.rel(xl, bottom)
    X1, Y1 = geom.rel(xr, top)
    occ.mark(X0, X1, Y0, Y1)
    X, Y = geom.rel(*marker_points(data).T)
    occ.mark(X - .045, X + .045, Y - .045, Y + .045)
    xs = np.linspace(*geom.xlim, 1500)
    X, Y = geom.rel(xs, xs)
    keep = (Y >= 0) & (Y <= geom.size_in[1])
    occ.mark(X[keep] - .004, X[keep] + .004, Y[keep] - .004, Y[keep] + .004)
    if colorbar_box is not None:
        occ.mark(*colorbar_box)
    return occ


def arrows_clear(members: list[InsetUnit], centers: list[tuple[float, float]], geom: PanelGeometry,
                 extra_boxes: list[tuple], gap: float) -> bool:
    """箭头（标签中心→射孔点）不穿过其他贴图单元、本卡片与色标，且同侧箭头互不交叉。"""
    rects, arrows = [], []
    for unit, (x, y) in zip(members, centers):
        X, Y = geom.rel(x, y)
        card, label, whole = unit.rects(float(X), float(Y), gap)
        rects.append((card, whole))
        start = ((label[0] + label[1]) / 2, (label[2] + label[3]) / 2)
        arrows.append((start, tuple(float(v) for v in geom.rel(unit.target_MD_m, unit.target_MD_m))))
    for i, (p, q) in enumerate(arrows):
        if any(segment_hits_rect(p, q, card if j == i else whole) for j, (card, whole) in enumerate(rects)):
            return False
        if any(segment_hits_rect(p, q, box) for box in extra_boxes):
            return False
    return not any(segments_cross(*arrows[i], *arrows[j])
                   for i in range(len(arrows)) for j in range(i + 1, len(arrows)))


def best_on_line(members: list[InsetUnit], occ: Occupancy, geom: PanelGeometry, offset: float,
                 extra_boxes: list[tuple], cfg: PlotConfig) -> dict | None:
    """贴图中心等间距落在直线 y = x + offset（MD）上时，箭头总长最短且无遮挡的位置；无解返回None。"""
    step, gap = cfg.inset_search_step_MD, cfg.inset_label_gap_in
    widths = [max(u.card_w, u.label_w) for u in members]
    in_per_MD = geom.size_in[0] / (geom.xlim[1] - geom.xlim[0])
    if len(members) > 1:
        least = max(((a + b) / 2 + cfg.inset_gap_in) / in_per_MD for a, b in zip(widths, widths[1:]))
        spacings = least + np.arange(0, cfg.inset_max_extra_spacing_MD + step / 2, step)
    else:
        spacings = np.zeros(1)
    spacing, start = np.meshgrid(spacings, np.arange(geom.xlim[0], geom.xlim[1], step), indexing="ij")
    ok = np.ones(spacing.shape, bool)
    cost = np.zeros(spacing.shape)
    for m, unit in enumerate(members):
        x = start + m * spacing
        _, label, whole = unit.rects(*geom.rel(x, x + offset), gap)
        ok &= occ.free(*whole)
        tx, ty = geom.rel(unit.target_MD_m, unit.target_MD_m)
        cost += np.hypot((label[0] + label[1]) / 2 - tx, (label[2] + label[3]) / 2 - ty)
    feasible = np.flatnonzero(ok)
    for i in feasible[np.argsort(cost.ravel()[feasible], kind="stable")][:cfg.inset_candidates_checked]:
        d, s = float(spacing.ravel()[i]), float(start.ravel()[i])
        centers = [(s + m * d, s + m * d + offset) for m in range(len(members))]
        if arrows_clear(members, centers, geom, extra_boxes, gap):
            return {"offset_MD_m": offset, "spacing_MD_m": d, "arrow_cost_in": float(cost.ravel()[i]),
                    "centers_MD": centers}
    return None


def layout_insets(units: list[InsetUnit], occ: Occupancy, geom: PanelGeometry,
                  extra_boxes: list[tuple], cfg: PlotConfig) -> dict[str, dict]:
    """对角稀疏矩阵式排布：同侧贴图等间距落在同一条平行于1:1射孔线的直线上。

    逐个尝试与1:1线的距离k（MD m），在每个k上求箭头总长最短的无遮挡位置；
    对称模式取两侧都可行、箭头总长最短的共同k。
    """
    sides: dict[str, list[InsetUnit]] = defaultdict(list)
    for unit in units:
        sides[unit.side].append(unit)
    for members in sides.values():
        members.sort(key=lambda u: u.target_MD_m)
    sign = {"below": 1.0, "above": -1.0}
    found: dict[str, dict[float, dict]] = {side: {} for side in sides}
    for side, members in sides.items():
        for k in np.arange(0, abs(geom.ylim[0] - geom.ylim[1]), cfg.inset_search_step_MD):
            best = best_on_line(members, occ, geom, sign[side] * float(k), extra_boxes, cfg)
            if best:
                found[side][float(k)] = best
    if cfg.inset_symmetric_offset:
        common = set.intersection(*(set(v) for v in found.values()))
        if not common:
            raise ValueError("贴图两侧找不到与1:1线等距的可行位置；可设 inset_symmetric_offset=False "
                             "或减小 inset_scale_in_per_m。")
        k = min(common, key=lambda v: (sum(found[s][v]["arrow_cost_in"] for s in sides), v))
        chosen = {side: found[side][k] for side in sides}
    else:
        missing = [side for side, v in found.items() if not v]
        if missing:
            raise ValueError(f"贴图{missing}侧没有可行位置；请减小 inset_scale_in_per_m。")
        chosen = {side: min(v.values(), key=lambda c: (c["arrow_cost_in"], abs(c["offset_MD_m"])))
                  for side, v in found.items()}
    return {unit.case_id: {"center_MD": center, **{k: chosen[side][k] for k in ("offset_MD_m", "spacing_MD_m")}}
            for side, members in sides.items()
            for unit, center in zip(members, chosen[side]["centers_MD"])}


def find_inset_collisions(ax: Axes, data: Dataset, scale: float, boxes: dict[str, Bbox],
                          arrows: dict[str, tuple], quantity: str) -> list[str]:
    """出图后的独立复查（显示坐标，仅相切不算）：贴图/标签/色标与小提琴、1:1线、标记及彼此，
    以及箭头穿过其他元素或箭头交叉。"""
    xl, xr, top, bottom = violin_row_bounds(data, scale, quantity)
    a = ax.transData.transform(np.c_[xl, top])
    b = ax.transData.transform(np.c_[xr, bottom])
    vx0, vy0 = np.minimum(a, b).T
    vx1, vy1 = np.maximum(a, b).T
    xs = np.linspace(*ax.get_xlim(), 3000)
    points = {"射孔深度1:1线": ax.transData.transform(np.c_[xs, xs]),
              "主体深度/工字型标记": ax.transData.transform(marker_points(data))}
    hits = []
    for name, box in boxes.items():
        n = int(np.count_nonzero((vx0 < box.x1) & (vx1 > box.x0) & (vy0 < box.y1) & (vy1 > box.y0)))
        if n:
            hits.append(f"{name}压住{n}个小提琴深度行")
        for what, pts in points.items():
            if np.any((pts[:, 0] > box.x0) & (pts[:, 0] < box.x1) & (pts[:, 1] > box.y0) & (pts[:, 1] < box.y1)):
                hits.append(f"{name}压住{what}")
    names = list(boxes)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            p, q = boxes[first], boxes[second]
            if min(p.x1, q.x1) > max(p.x0, q.x0) and min(p.y1, q.y1) > max(p.y0, q.y0):
                hits.append(f"{first}与{second}重叠")
    for name, (p, q, own) in arrows.items():
        for other, box in boxes.items():
            if other != own and segment_hits_rect(p, q, (box.x0, box.x1, box.y0, box.y1)):
                hits.append(f"{name}箭头穿过{other}")
    keys = list(arrows)
    for i, first in enumerate(keys):
        for second in keys[i + 1:]:
            if segments_cross(*arrows[first][:2], *arrows[second][:2]):
                hits.append(f"{first}与{second}的箭头交叉")
    return hits


def draw_inset_colorbar(fig: Figure, ax: Axes, cmap, norm: Normalize, halo: list,
                        cfg: PlotConfig) -> Axes:
    """裂缝开度的水平短色标，位于(b)上方空白处；无白底，文字用背景色描边。"""
    H = fig.get_size_inches()[1]
    to_fig = fig.transFigure.inverted()
    cx0, cx1, cy = cfg.inset_colorbar_MD
    (bx0, by), (bx1, _) = (to_fig.transform(ax.transData.transform(p)) for p in ((cx0, cy), (cx1, cy)))
    cax = fig.add_axes([bx0, by - .055 / H, bx1 - bx0, .055 / H])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    bar.set_ticks(np.arange(cfg.inset_aperture_limits_mm[0], cfg.inset_aperture_limits_mm[1] + .01, 1))
    cax.tick_params(labelsize=fs(6.5, cfg), length=2, pad=1.2, width=.5)
    bar.set_label("裂缝开度 w / mm", fontsize=fs(7, cfg), labelpad=1.5, color=cfg.ink)
    cax.xaxis.set_label_position("top")
    bar.outline.set_linewidth(.4)
    for text in [*cax.get_xticklabels(), cax.xaxis.label]:
        text.set_path_effects(halo)
    return cax


def draw_insets(fig: Figure, ax: Axes, data: Dataset, scale: float, cfg: PlotConfig,
                shared_scale: tuple | None = None) -> tuple[list[dict], list[str]]:
    """在(b)上贴典型裂缝面：只画按前缘裁剪的开度场与前缘轮廓，透明底、无坐标、无边框。

    所有贴图同一比例尺、真实纵横比；按对角稀疏矩阵式排布在1:1射孔线两侧（layout_insets），
    标签写形态与射孔测深（不写案例编号），箭头指向(b)中该射孔点(MD, MD)。返回绘制记录与出图后的遮挡复查结果。
    shared_scale＝(cmap, norm) 时贴图与小提琴共用右侧色标，不画贴图自己的小色标。
    """
    renderer = fig.canvas.get_renderer()
    cases = {c.case_id: c for c in data.cases}
    W, H = fig.get_size_inches()
    geom = PanelGeometry.of(fig, ax)
    halo = [pe.withStroke(linewidth=1.6, foreground=cfg.earth_colors[0])]
    boxes: dict[str, Bbox] = {}
    if shared_scale is None:
        cmap, norm = plt.get_cmap(cfg.inset_cmap), Normalize(*cfg.inset_aperture_limits_mm)
        cax = draw_inset_colorbar(fig, ax, cmap, norm, halo, cfg)
        colorbar_box = geom.rel_box(cax.get_tightbbox(renderer), fig.dpi)
        boxes["裂缝开度色标"] = cax.get_tightbbox(renderer)
    else:
        (cmap, norm), colorbar_box = shared_scale, None

    pad, gap = cfg.inset_pad_m, cfg.inset_label_gap_in
    units, bounds = [], {}
    for cid, name, side in cfg.insets:
        front = data.faces[cid].front
        bounds[cid] = (front[:, [0, 2]].min(), front[:, [0, 2]].max(),
                       front[:, [1, 3]].min(), front[:, [1, 3]].max())
        x0, x1, u0, u1 = bounds[cid]
        target = cases[cid].injection_MD_m
        units.append(InsetUnit(cid, name, side, target,
                               (x1 - x0 + 2 * pad) * cfg.inset_scale_in_per_m,
                               (u1 - u0 + 2 * pad) * cfg.inset_scale_in_per_m,
                               *measure_label(fig, inset_label(name, target), cfg)))
    occupancy = build_occupancy(data, scale, geom, colorbar_box, cfg)
    placement = layout_insets(units, occupancy, geom, [colorbar_box] if colorbar_box else [], cfg)

    arrows: dict[str, tuple] = {}
    placed = []
    for unit in units:
        face, spot = data.faces[unit.case_id], placement[unit.case_id]
        x0, x1, u0, u1 = bounds[unit.case_id]
        X, Y = (float(v) for v in geom.rel(*spot["center_MD"]))
        card, label, _ = unit.rects(X, Y, gap)
        ox, oy = geom.origin_in
        iax = fig.add_axes([(ox + card[0]) / W, (oy + card[2]) / H, unit.card_w / W, unit.card_h / H])
        iax.set_xlim(x0 - pad, x1 + pad)
        iax.set_ylim(u1 + pad, u0 - pad)  # 深度向下
        iax.set_axis_off()                # 无坐标、无边框、透明底，(b)的地质背景直接透出
        iax.patch.set_facecolor("none")
        mesh = iax.pcolormesh(face.x_edges, face.u_edges, face.aperture_mm, cmap=cmap, norm=norm,
                              shading="flat", rasterized=True)
        outline = PathPatch(front_path(face.front), facecolor="none", edgecolor="#1b252b",
                            lw=.45, zorder=3, clip_on=False)
        iax.add_patch(outline)
        mesh.set_clip_path(outline)

        below = unit.side == "below"
        ann = ax.annotate(
            inset_label(unit.name, unit.target_MD_m),
            xy=(unit.target_MD_m, unit.target_MD_m), xycoords="data",
            xytext=((ox + X) / W, (oy + (label[2] if below else label[3])) / H),
            textcoords="figure fraction", va="bottom" if below else "top", color=cfg.ink,
            zorder=9, annotation_clip=False, path_effects=halo, **label_style(cfg),
            arrowprops=dict(arrowstyle="-|>", lw=.7, color=cfg.ink, mutation_scale=6,
                            shrinkA=1.0, shrinkB=1.2))
        ann.arrow_patch.set_path_effects([pe.withStroke(linewidth=1.8, foreground="white")])
        ann.update_positions(renderer)  # 绘制前先定位，否则文字框落在默认原点
        text_box = Text.get_window_extent(ann, renderer)  # 只取文字框，不含箭头
        boxes[f"{unit.case_id}贴图"] = iax.get_window_extent(renderer)
        boxes[f"{unit.case_id}标签"] = text_box
        target = ax.transData.transform((unit.target_MD_m, unit.target_MD_m))
        start = ((text_box.x0 + text_box.x1) / 2, (text_box.y0 + text_box.y1) / 2)
        arrows[unit.case_id] = (start, tuple(target), f"{unit.case_id}标签")
        placed.append({
            "case_id": unit.case_id, "shape": unit.name, "side": unit.side,
            "target_MD_m": unit.target_MD_m,
            "center_MD": [float(v) for v in spot["center_MD"]],
            "line_offset_MD_m": float(spot["offset_MD_m"]), "spacing_MD_m": float(spot["spacing_MD_m"]),
            "arrow_length_in": float(np.hypot(*(np.subtract(target, start))) / fig.dpi),
            "card_figure_fraction": [float(v) for v in iax.get_position().bounds],
            "card_inches": [float(unit.card_w), float(unit.card_h)],
            "display_in_per_m_x": float(unit.card_w / (x1 - x0 + 2 * pad)),
            "display_in_per_m_y": float(unit.card_h / (u1 - u0 + 2 * pad)),
            "front_bounds_m": [float(x0), float(x1), float(u0), float(u1)],
            "active_cells": int(face.aperture_mm.count()),
            "clip_components": int(np.count_nonzero(outline.get_path().codes == MplPath.MOVETO)),
        })
    collisions = find_inset_collisions(ax, data, scale, boxes, arrows, cfg.violin_quantity)
    for message in collisions:
        logger.warning("贴图布局：%s；请调整 PlotConfig 中的贴图参数。", message)
    return placed, collisions
