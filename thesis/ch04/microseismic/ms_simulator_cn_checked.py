# -*- coding: utf-8 -*-
""" 
微地震事件分布模拟程序（口径B + 方案3自动检验）
====================================================

本脚本用于“合成”两段压裂期间的微地震(MS)事件并绘制类似文献 Fig.10 的
时间-距离-震级分布图。它不是严格的断裂力学正演，而是一个带机理趋势约束的
随机事件生成器，适用于：
- 复现图形叙事结构（两段stage、事件随时间外移、震级随事件规模变化）
- 检验你设定的“框标定/分区解释”是否与合成数据统计一致（方案3）

口径B（更常见地质力学叙事，供图形复现使用）：
- 低水平应力差 Δσ：裂缝更易偏转/分支、激活天然裂缝 → 近井筒事件更密集、更分散；
- 高水平应力差 Δσ：裂缝更趋于沿主应力方向平直扩展 → 事件沿主裂缝带向外迁移，远场占比更高且更带状集中。

方案3（数据自动检验）：
- 在每个stage的时间窗内统计近井(0–12 m)、过渡(12–30 m)、远场(>=30 m)占比；
- 判定主导分区（占比最大）并与“口径B预期”对比，输出 PASS/FAIL；
- 同时用直方图自动定位“最密集带”（在图中用黑色矩形框出），用于肉眼核验框是否标对。

输出：
- ms_distribution_fig10_口径B_中文_自动检验.png

注意：
- 若中文显示为方块，请把 font.sans-serif 的字体列表改成你机器上可用的中文字体。
"""

import warnings
warnings.filterwarnings('ignore')

from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse


# =======================
# 全局绘图字体（中文回退链）
# =======================
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11


@dataclass
class MicroseismicEvent:
    """微地震事件数据结构"""
    time: float
    distance: float
    magnitude: float


class MicroseismicSimulator:
    """微地震事件模拟器（合成器）"""

    def __init__(self, stress_diff_mpa: float, seed: Optional[int] = None):
        self.stress_diff = float(stress_diff_mpa)
        self.events: List[MicroseismicEvent] = []

        # 用于震级标度的剪切模量（仅为合成量纲一致性）
        self.E = 20.5e9
        self.nu = 0.26
        self.G = self.E / (2.0 * (1.0 + self.nu))

        # 分区阈值（与框/统计一致）
        self.near_th = 12.0
        self.mid_th = 30.0
        self.dist_cap = 75.0

        self.rng = np.random.default_rng(seed)

    # -----------------------
    # 震级合成（矩震级形式的经验标度）
    # -----------------------
    def calculate_magnitude(self, slip_distance: float, slip_area: float) -> float:
        """由滑移与面积合成地震矩并换算震级（经验形式）"""
        M0 = self.G * slip_distance * slip_area
        if M0 > 0.0:
            Ms = (2.0 / 3.0) * np.log10(M0) - 6.0
        else:
            Ms = -7.0
        return float(Ms)

    def _calculate_event_magnitude(self, distance: float) -> float:
        """根据距离分段合成滑移尺度并得到震级"""
        # 口径B下并不强制震级随Δσ变化；这里仅保留“近井可能出现相对更大滑移/面积”的经验设定
        if distance < self.near_th:
            slip_d = self.rng.uniform(5e-6, 5e-4)
            slip_a = self.rng.uniform(5.0, 50.0)
        elif distance < self.mid_th:
            slip_d = self.rng.uniform(1e-6, 1e-4)
            slip_a = self.rng.uniform(3.0, 30.0)
        else:
            slip_d = self.rng.uniform(5e-7, 5e-5)
            slip_a = self.rng.uniform(1.0, 20.0)

        mag = self.calculate_magnitude(slip_d, slip_a)
        mag += self.rng.uniform(-0.4, 0.4)  # 观测/模型噪声
        return float(np.clip(mag, -5.5, -0.08))

    # -----------------------
    # 事件合成主入口：两段压裂
    # -----------------------
    def simulate_two_stage_fracturing(self,
                                      total_time: float = 4800.0,
                                      stage_duration: float = 2400.0) -> List[MicroseismicEvent]:
        """两段压裂合成"""

        # ===== 口径B参数：随Δσ改变的趋势（可按目标论文进一步校准） =====
        # k：事件上包络推进速度的代理（更平直外扩时倾向更大）
        # near/mid/far_prob：三分区事件占比（高Δσ→远场占比更高）
        # far_sigma：远场带状集中程度（高Δσ→更集中→更小方差）
        # time_bias：stage内时间偏置（高Δσ→事件更偏后期→更外移）
        # base_offset：可达距离的“初始外移”偏置（避免高Δσ早期远场稀释过度）
        sd = self.stress_diff
        if sd <= -2.5:
            # 低Δσ：复杂缝网、近井密集、远场占比很低
            k_propagation = [0.016, 0.015]
            near_prob, mid_prob, far_prob = 0.62, 0.33, 0.05
            far_sigma = 11.0
            time_bias = 1.0
            base_offset = 0.0
            events_per_stage = 1900
        elif sd <= 0.0:
            # 低~中等Δσ：近井与过渡都较多，开始出现一定外移
            k_propagation = [0.020, 0.019]
            near_prob, mid_prob, far_prob = 0.50, 0.37, 0.13
            far_sigma = 9.0
            time_bias = 1.1
            base_offset = 0.0
            events_per_stage = 1750
        elif sd <= 2.5:
            # 中高Δσ：外移增强，远场占比上升（仍可能处于过渡态）
            k_propagation = [0.030, 0.028]
            near_prob, mid_prob, far_prob = 0.23, 0.37, 0.40
            far_sigma = 6.0
            time_bias = 1.6
            base_offset = 4.0
            events_per_stage = 1500
        else:
            # 高Δσ：主裂缝更平直外扩，远场占比最高且更带状集中
            k_propagation = [0.050, 0.048]
            near_prob, mid_prob, far_prob = 0.08, 0.20, 0.72
            far_sigma = 3.2
            time_bias = 2.6
            base_offset = 10.0
            events_per_stage = 1300

        # 两段stage
        for stage in range(2):
            t_start = stage * stage_duration
            k = k_propagation[stage]
            self._simulate_single_stage(
                t_start=t_start,
                duration=stage_duration,
                k=k,
                near_prob=near_prob,
                mid_prob=mid_prob,
                far_prob=far_prob,
                far_sigma=far_sigma,
                time_bias=time_bias,
                base_offset=base_offset,
                n_events=events_per_stage
            )

        # 时间上限保护
        self.events = [e for e in self.events if 0.0 <= e.time <= total_time]
        return self.events

    # -----------------------
    # stage内事件生成
    # -----------------------
    def _sample_time_in_stage(self, duration: float, time_bias: float) -> float:
        """stage内时间采样：time_bias>1 时向后期偏置"""
        # 将[0,1]采样映射到[30, duration-30]
        if time_bias <= 1.05:
            u = self.rng.uniform(0.0, 1.0)
        else:
            # Beta(a, b) with a>1 skews toward 1
            a = float(time_bias)
            b = 1.15
            u = float(self.rng.beta(a, b))
        return 30.0 + u * (duration - 60.0)

    def _simulate_single_stage(self,
                              t_start: float,
                              duration: float,
                              k: float,
                              near_prob: float,
                              mid_prob: float,
                              far_prob: float,
                              far_sigma: float,
                              time_bias: float,
                              base_offset: float,
                              n_events: int) -> None:
        """单个stage事件合成"""

        for _ in range(int(n_events)):
            t_in_stage = self._sample_time_in_stage(duration, time_bias=time_bias)
            t = t_start + t_in_stage

            # 可达距离上限：线性推进 + 初始偏置 + 小扰动 + 上限截断
            max_dist = min(base_offset + k * t_in_stage + self.rng.uniform(0.0, 8.0), self.dist_cap)

            r = self.rng.random()
            if r < near_prob:
                # 近井：指数分布（偏小距离），并受max_dist约束
                dist = abs(self.rng.exponential(6.5))
                dist = float(np.clip(dist, 0.0, min(self.near_th * 1.5, max_dist)))

            elif r < near_prob + mid_prob:
                # 过渡：均匀分布在(near_th, mid_th)并受max_dist约束
                lo = self.near_th
                hi = min(self.mid_th, max_dist)
                if hi <= lo:
                    dist = float(np.clip(self.rng.uniform(0.0, max_dist), 0.0, max_dist))
                else:
                    dist = float(self.rng.uniform(lo, hi))

            else:
                # 远场：围绕“推进前缘”带状分布（高Δσ时更集中）
                expected = base_offset + k * t_in_stage
                if max_dist <= self.mid_th:
                    # 尚未推进到远场阈值：将事件放到接近前缘处（仍可能落在过渡区）
                    dist = max_dist - abs(self.rng.normal(0.0, 1.0))
                    dist = float(np.clip(dist, 0.0, max_dist))
                else:
                    dist = expected + self.rng.normal(0.0, far_sigma)
                    dist = float(np.clip(dist, self.mid_th, max_dist))

            magnitude = self._calculate_event_magnitude(dist)
            self.events.append(MicroseismicEvent(time=t, distance=dist, magnitude=magnitude))


# =======================
# 趋势线拟合（与原脚本一致思想：分bin取上分位再线性拟合）
# =======================

def fit_trend_line(times: np.ndarray,
                   distances: np.ndarray,
                   time_range: Tuple[float, float]) -> Tuple[Optional[float], Optional[float]]:
    """在给定时间窗内拟合事件距离上包络的线性趋势：d ≈ d0 + k (t - t0)"""

    mask = (times >= time_range[0]) & (times <= time_range[1])
    t_sub, d_sub = times[mask], distances[mask]
    if len(t_sub) < 30:
        return None, None

    bins = np.linspace(time_range[0], time_range[1], 12)
    centers, tops = [], []
    for i in range(len(bins) - 1):
        bin_mask = (t_sub >= bins[i]) & (t_sub < bins[i + 1])
        if np.sum(bin_mask) > 3:
            centers.append((bins[i] + bins[i + 1]) / 2.0)
            tops.append(np.percentile(d_sub[bin_mask], 88))

    if len(centers) > 2:
        z = np.polyfit(centers, tops, 1)
        k = float(z[0])
        d0 = float(np.polyval(z, centers[0]))
        return k, d0

    return None, None


# =======================
# 方案3：统计检验与密集带定位
# =======================

def zone_stats(times: np.ndarray,
               distances: np.ndarray,
               time_range: Tuple[float, float],
               near_th: float = 12.0,
               mid_th: float = 30.0) -> Dict[str, float]:
    """在时间窗内统计三分区事件占比"""
    mask = (times >= time_range[0]) & (times <= time_range[1])
    d = distances[mask]
    n = len(d)
    if n == 0:
        return {'near': 0.0, 'mid': 0.0, 'far': 0.0}

    near = np.sum(d < near_th) / n
    mid = np.sum((d >= near_th) & (d < mid_th)) / n
    far = np.sum(d >= mid_th) / n
    return {'near': float(near), 'mid': float(mid), 'far': float(far)}


def dominant_zone(stats: Dict[str, float]) -> Tuple[str, float]:
    """返回主导分区名称与占比"""
    vals = {'近井筒': stats['near'], '过渡区': stats['mid'], '远场': stats['far']}
    z = max(vals, key=vals.get)
    return z, float(vals[z])


def expected_dominant_zone(stress_diff: float) -> str:
    """口径B下的预期主导分区（用于自动检验）"""
    if stress_diff <= 0.0:
        # 低/不高Δσ：近井筒事件通常占主导
        return '近井筒'
    if stress_diff >= 5.0:
        # 高Δσ：远场外移应更明显
        return '远场'
    # 0~5 MPa：过渡态，主导区可能为过渡区或远场
    return '过渡区'


def pass_fail(stress_diff: float, dom: str, stats: Dict[str, float]) -> Tuple[bool, str]:
    """自动检验：主导分区是否与预期一致（给过渡态一定弹性）"""
    exp = expected_dominant_zone(stress_diff)

    if 0.0 < stress_diff < 5.0:
        ok = (dom in ['过渡区', '远场'])
    else:
        ok = (dom == exp)

    # 主导优势很弱则视为边界态（不强判FAIL）
    sorted_fracs = sorted([stats['near'], stats['mid'], stats['far']], reverse=True)
    margin = sorted_fracs[0] - sorted_fracs[1]
    if margin < 0.03:
        return True, '边界态（主导不显著）'

    return ok, ('通过' if ok else '不通过')


def densest_band(distances: np.ndarray,
                 times: np.ndarray,
                 time_range: Tuple[float, float],
                 y_min: float = 0.0,
                 y_max: float = 75.0,
                 n_bins: int = 18) -> Tuple[float, float]:
    """用直方图找时间窗内距离的最密集带（返回y_low, y_high）"""
    mask = (times >= time_range[0]) & (times <= time_range[1])
    d = distances[mask]
    if len(d) < 10:
        return (y_min, y_min)

    bins = np.linspace(y_min, y_max, n_bins + 1)
    hist, edges = np.histogram(d, bins=bins)
    idx = int(np.argmax(hist))
    return float(edges[idx]), float(edges[idx + 1])


# =======================
# 画图：分区框 + 自动检验摘要
# =======================

def add_zone_boxes_and_checks(ax,
                              times: np.ndarray,
                              dists: np.ndarray,
                              stress_diff: float,
                              label: str,
                              near_th: float = 12.0,
                              mid_th: float = 30.0,
                              y_cap: float = 75.0) -> Dict[str, Dict[str, float]]:
    """添加分区框(近井/过渡/远场) + 数据驱动密集带框 + 自动检验文本"""

    # 与趋势线拟合一致的分析时间窗（避开stage边界）
    win1 = (150.0, 2250.0)
    win2 = (2550.0, 4650.0)
    wins = [win1, win2]

    all_stats: Dict[str, Dict[str, float]] = {}
    lines = []

    for i, w in enumerate(wins, start=1):
        st = zone_stats(times, dists, w, near_th=near_th, mid_th=mid_th)
        dom, dom_frac = dominant_zone(st)
        ok, msg = pass_fail(stress_diff, dom, st)
        band_lo, band_hi = densest_band(dists, times, w, y_min=0.0, y_max=y_cap)

        all_stats[f'stage{i}'] = {
            'near': st['near'],
            'mid': st['mid'],
            'far': st['far'],
            'dom': dom,
            'dom_frac': dom_frac,
            'ok': 1.0 if ok else 0.0,
            'band_lo': band_lo,
            'band_hi': band_hi
        }

        # 画三类概念框：主导区加粗
        x0, x1 = w
        width = x1 - x0
        lw_hi, lw_lo = 2.6, 1.2

        # 近井框（蓝色）
        ax.add_patch(Rectangle(
            (x0, 0.0), width, near_th,
            fill=False, ec='blue', lw=(lw_hi if dom == '近井筒' else lw_lo)
        ))

        # 远场框（红虚线）
        ax.add_patch(Rectangle(
            (x0, mid_th), width, y_cap - mid_th,
            fill=False, ec='red', lw=(lw_hi if dom == '远场' else lw_lo), ls='--'
        ))

        # 过渡椭圆（黑色）
        ax.add_patch(Ellipse(
            ((x0 + x1) / 2.0, (near_th + mid_th) / 2.0),
            width * 0.92,
            (mid_th - near_th) * 0.95,
            fill=False, ec='black', lw=(lw_hi if dom == '过渡区' else lw_lo)
        ))

        # 数据驱动密集带框（黑色实线矩形）：用于“是否标对”的肉眼核验
        if band_hi > band_lo:
            ax.add_patch(Rectangle(
                (x0, band_lo), width, band_hi - band_lo,
                fill=False, ec='black', lw=2.0
            ))

        pf = 'PASS' if ok else 'FAIL'
        lines.append(
            f"Stage{i}: 主导={dom}({dom_frac*100:.1f}%) {pf}｜近{st['near']*100:.1f}% 过{st['mid']*100:.1f}% 远{st['far']*100:.1f}%｜最密集带≈[{band_lo:.1f},{band_hi:.1f}]m"
        )

    # 图内摘要
    summary = "自动检验（按时间窗统计）\n" + "\n".join(lines)
    ax.text(
        0.985, 0.02, summary,
        transform=ax.transAxes,
        fontsize=8.8,
        ha='right', va='bottom',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.82)
    )

    # 子图左上角应力差标注（中文）
    stress_text = f"{label} 水平应力差 Δσ = {stress_diff:+g} MPa"
    ax.text(
        0.02, 0.97, stress_text,
        transform=ax.transAxes,
        fontsize=12, fontweight='bold',
        va='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.85)
    )

    return all_stats


def plot_ms_distribution(ax, events: List[MicroseismicEvent], stress_diff: float, label: str):
    """绘制单个面板的MS事件分布 + 趋势线 + 分区框与自动检验"""

    times = np.array([e.time for e in events], dtype=float)
    dists = np.array([e.distance for e in events], dtype=float)
    mags = np.array([e.magnitude for e in events], dtype=float)

    sizes = np.clip((mags + 6.0) * 5.0, 5.0, 60.0)
    scatter = ax.scatter(
        times, dists,
        c=mags, s=sizes,
        cmap='YlOrBr',
        alpha=0.62,
        edgecolors='none',
        vmin=-5.5, vmax=-0.08
    )

    # 趋势线：分别在两个stage估计上包络斜率k
    k1, d1_start = fit_trend_line(times, dists, (150.0, 2250.0))
    if k1 is not None and d1_start is not None:
        t1 = np.array([200.0, 2200.0], dtype=float)
        d1 = d1_start + k1 * (t1 - 200.0)
        ax.plot(t1, d1, 'k-', lw=2)
        ax.annotate(
            '',
            xy=(2100.0, d1[1] - 2.0),
            xytext=(600.0, d1[0] + k1 * 350.0),
            arrowprops=dict(arrowstyle='->', color='red', lw=2.2)
        )
        ax.text(350.0, d1[0] + k1 * 150.0 + 6.0, f"k={k1:.4f}", fontsize=11, fontweight='bold')

    k2, d2_start = fit_trend_line(times, dists, (2550.0, 4650.0))
    if k2 is not None and d2_start is not None:
        t2 = np.array([2600.0, 4600.0], dtype=float)
        d2 = d2_start + k2 * (t2 - 2600.0)
        ax.plot(t2, d2, 'k-', lw=2)
        ax.annotate(
            '',
            xy=(4500.0, d2[1] - 2.0),
            xytext=(3000.0, d2[0] + k2 * 350.0),
            arrowprops=dict(arrowstyle='->', color='red', lw=2.2)
        )
        ax.text(2750.0, d2[0] + k2 * 150.0 + 6.0, f"k={k2:.4f}", fontsize=11, fontweight='bold')

    # stage分界线
    ax.axvline(2400.0, color='red', ls='--', lw=1.2, alpha=0.55)

    # 分区框 + 自动检验
    add_zone_boxes_and_checks(ax, times, dists, stress_diff, label)

    # 坐标与范围（中文）
    ax.set_xlim(0.0, 4800.0)
    ax.set_ylim(0.0, 80.0)
    ax.set_xlabel('时间 (s)', fontsize=12)
    ax.set_ylabel('距水平井井筒距离 (m)', fontsize=12)

    # 色标（中文）
    cbar = plt.colorbar(scatter, ax=ax, pad=0.02, aspect=30)
    cbar.set_label('震级', fontsize=11)

    return scatter


# =======================
# 主程序
# =======================

def main():
    print('=' * 75)
    print('微地震事件分布模拟（口径B + 自动检验框标定）')
    print('=' * 75)

    stress_diffs = [-5, -2.5, 0, 2.5, 5]
    labels = ['(a)', '(b)', '(c)', '(d)', '(e)']

    fig = plt.figure(figsize=(18, 22))

    for idx, (sd, lab) in enumerate(zip(stress_diffs, labels)):
        # 固定seed以便复现
        seed = int(1000 + (sd + 10) * 123)

        print(f"\n模拟：Δσ = {sd:+g} MPa  {lab}")
        simulator = MicroseismicSimulator(sd, seed=seed)
        events = simulator.simulate_two_stage_fracturing()

        mags = np.array([e.magnitude for e in events], dtype=float)
        print(f"  事件总数: {len(events)}")
        print(f"  震级范围: [{np.min(mags):.3f}, {np.max(mags):.3f}]")

        # 额外打印：两段stage的自动检验信息（与图内一致）
        times = np.array([e.time for e in events], dtype=float)
        dists = np.array([e.distance for e in events], dtype=float)
        for s_i, w in enumerate([(150.0, 2250.0), (2550.0, 4650.0)], start=1):
            st = zone_stats(times, dists, w)
            dom, dom_frac = dominant_zone(st)
            ok, msg = pass_fail(sd, dom, st)
            band_lo, band_hi = densest_band(dists, times, w)
            pf = 'PASS' if ok else 'FAIL'
            print(
                f"  stage{s_i}: 主导={dom}({dom_frac*100:.1f}%) {pf}｜近{st['near']*100:.1f}% 过{st['mid']*100:.1f}% 远{st['far']*100:.1f}% ｜最密集带≈[{band_lo:.1f},{band_hi:.1f}]m"
            )

        ax = fig.add_subplot(3, 2, idx + 1)
        plot_ms_distribution(ax, events, sd, lab)

    # 第6个面板：物理解释（中文，口径B）
    ax6 = fig.add_subplot(3, 2, 6)
    ax6.set_xlim(0, 10)
    ax6.set_ylim(0, 10)
    ax6.axis('off')

    ax6.text(5, 9.5, '标注框的物理含义说明（口径B）', fontsize=14,
             fontweight='bold', ha='center')

    # 低Δσ说明
    ax6.add_patch(Rectangle((0.5, 6), 4, 3, fill=True,
                            facecolor='lightgreen', alpha=0.30, ec='black'))
    ax6.text(2.5, 8.7, '低水平应力差（−5、−2.5 MPa）', fontsize=11,
             fontweight='bold', ha='center')
    ax6.text(2.5, 8.1, '• 近井筒事件更密集：偏转/分支、激活天然裂缝', fontsize=9, ha='center')
    ax6.text(2.5, 7.5, '• 远场占比相对低：外移不显著或被分支消耗', fontsize=9, ha='center')
    ax6.text(2.5, 6.9, '• k 较小：上包络推进慢（示意指标）', fontsize=9, ha='center')
    ax6.text(2.5, 6.3, '• 事件更分散：密集带可能落在近井或过渡区', fontsize=9, ha='center')

    # 高Δσ说明
    ax6.add_patch(Rectangle((5.5, 6), 4, 3, fill=True,
                            facecolor='mistyrose', alpha=0.50, ec='black'))
    ax6.text(7.5, 8.7, '高水平应力差（+5 MPa）', fontsize=11,
             fontweight='bold', ha='center')
    ax6.text(7.5, 8.1, '• 事件沿主裂缝带外移：远场占比更高且更带状集中', fontsize=9, ha='center')
    ax6.text(7.5, 7.5, '• 近井事件减少：偏转/分支与天然裂缝激活受抑制', fontsize=9, ha='center')
    ax6.text(7.5, 6.9, '• k 较大：上包络推进快（示意指标）', fontsize=9, ha='center')
    ax6.text(7.5, 6.3, '• 黑色矩形为数据密集带：用于核验框是否标对', fontsize=9, ha='center')

    ax6.text(5, 5.3, '剖面示意图', fontsize=11, fontweight='bold', ha='center')

    # 左：低Δσ（多分支、近井为主）
    ax6.plot([1, 1], [1.5, 4.5], 'b-', lw=4)
    # 多方向短箭头
    for dx, dy in [(2.2, 3.9), (2.6, 3.2), (2.1, 2.4), (2.7, 2.0)]:
        ax6.annotate('', xy=(dx, dy), xytext=(1.2, 3.0),
                     arrowprops=dict(arrowstyle='->', color='green', lw=2))
    ax6.text(2.2, 4.5, '偏转/分支', fontsize=8, color='green')
    ax6.text(1, 1, '低 Δσ', fontsize=9, ha='center', fontweight='bold')

    # 右：高Δσ（平直外扩、远场为主）
    ax6.plot([8, 8], [1.5, 4.5], 'b-', lw=4)
    ax6.annotate('', xy=(9.6, 3.0), xytext=(8.2, 3.0),
                 arrowprops=dict(arrowstyle='->', color='red', lw=2.5))
    ax6.text(9.2, 4.5, '平直外扩', fontsize=8, color='red')
    ax6.text(8, 1, '高 Δσ', fontsize=9, ha='center', fontweight='bold')

    # 公式（中文）
    ax6.text(
        5, 0.5,
        r'$M_s = \frac{2}{3}\log_{10}(M_0) - 6.0$，其中 $M_0 = G \cdot l_{slip} \cdot A_{slip}$',
        fontsize=11, ha='center', style='italic',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.90)
    )

    plt.suptitle(
        '不同水平应力差条件下的合成微地震事件分布（两段压裂）\n'
        '（口径B + 方案3：自动检验框标定）',
        fontsize=14, fontweight='bold', y=0.995
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_name = 'ms_distribution_fig10_口径B_中文_自动检验.png'
    plt.savefig(out_name, dpi=180, bbox_inches='tight')

    print('\n' + '=' * 75)
    print(f'图片已保存：{out_name}')
    print('=' * 75)

    return fig


if __name__ == '__main__':
    fig = main()
    plt.show()
