"""时间推进：全隐式向后欧拉 + Picard（系数滞后，系数相对变化 < tol 即收敛）。

步长从 dt0 起按 dt_growth 增长、上限 dt_max，并精确落在报告时刻；Picard 不收敛则步长减半重算。
质量守恒：每步 Σ_free S·V·ΔD = Δt·q_half（离散格式恒等），全程闭合误差写入结果。
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from config import DAY, Schedule
from system import System

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Result:
    t: np.ndarray                # (nstep,) s
    dt: np.ndarray
    q_half: np.ndarray           # 半域地下流量 m³/s（步末）
    V_half: np.ndarray           # 半域累计地下产量 m³
    iters: np.ndarray
    coeff_err: np.ndarray
    lin_res: np.ndarray
    cuts: np.ndarray
    D: np.ndarray                # 终了压降（完整节点向量）
    snaps: dict                  # 报告时刻（天）→ 缝面 D（nf,）
    Qfm: np.ndarray              # (nf,) 全程累计缝—基质交换 m³（半域）
    mass_err: float              # |Σ S V D + 射孔格储集 − V_half| / V_half
    fm_err: float                # |Σ Qfm − 基质亏空| / 基质亏空
    runtime_s: float


def _step(sys_: System, D_old: np.ndarray, guess: np.ndarray, dt: float, tol: float, nmax: int):
    """Picard：在 guess 处取系数解线性系统，直到相邻两次系数相对变化 < tol。"""
    D_eval = guess
    for it in range(1, nmax + 1):
        T = sys_.trans(*sys_.coeffs(D_eval))
        D_new, res = sys_.solve_linear(T, D_old, dt)
        err = sys_.coeff_change(D_eval, D_new)
        if err < tol:
            return D_new, T, it, err, res
        D_eval = D_new
    return None, None, nmax, err, res


def simulate(sys_: System, sch: Schedule) -> Result:
    t0 = time.perf_counter()
    t_end = sch.days * DAY
    targets = sorted({d * DAY for d in sch.report_days if 0 < d < sch.days} | {t_end})
    N = sys_.Nm + sys_.nf
    D = np.zeros(N)
    D[sys_.fixed] = sys_.dp
    D_prev, dt_prev = None, None
    t, dt_nom, V = 0.0, sch.dt0_s, 0.0
    Qfm = np.zeros(sys_.nf)
    rec, snaps = [], {}
    for target in targets:
        while t < target * (1 - 1e-12):
            dt = min(dt_nom, target - t)
            for cut in range(sch.max_cuts + 1):
                guess = D.copy() if D_prev is None else np.clip(D + (D - D_prev) * (dt / dt_prev), 0.0, sys_.dp)
                guess[sys_.fixed] = sys_.dp
                D_new, T, it, err, res = _step(sys_, D, guess, dt, sch.picard_tol, sch.picard_max)
                if D_new is not None:
                    break
                dt *= 0.5
            else:
                raise RuntimeError(f"t = {t / DAY:.4f} d：步长减半 {sch.max_cuts} 次后 Picard 仍不收敛（{err:.2e}）")
            lo, hi = float(D_new.min()), float(D_new.max())
            if lo < -1e-6 * sys_.dp or hi > sys_.dp * (1 + 1e-6):
                raise FloatingPointError(f"压降越界 [{lo:.3e}, {hi:.3e}]，违反极值原理")
            q = sys_.q_half(T, D_new)
            V += q * dt
            Qfm += sys_.q_fm(T, D_new) * dt
            D_prev, dt_prev, D = D, dt, D_new
            t += dt
            rec.append((t, dt, q, V, it, err, res, cut))
            if cut:
                dt_nom = dt
            elif dt >= dt_nom * (1 - 1e-12) and it <= 3:
                dt_nom = min(dt_nom * sch.dt_growth, sch.dt_max_s)
        snaps[round(target / DAY, 6)] = D[sys_.Nm:].copy()
        logger.info("  t = %6.2f d  q_half = %.4e m³/s  V_half = %.4e m³  步数 %d", t / DAY, rec[-1][2], V, len(rec))
    # 产量只计流入射孔格的通量；射孔格自身缝内储集在 t=0 瞬时释放（量级 1e-6 m³），不计入产量
    mass_err = abs(float(np.sum(sys_.store[sys_.free] * D[sys_.free])) - V) / max(V, 1e-300)
    depl_m = float(np.sum(sys_.store[:sys_.Nm] * D[:sys_.Nm]))   # 基质只与基质、缝面交换
    fm_err = abs(Qfm.sum() - depl_m) / max(depl_m, 1e-300)
    r = np.array(rec, dtype=float)
    return Result(r[:, 0], r[:, 1], r[:, 2], r[:, 3], r[:, 4].astype(int), r[:, 5], r[:, 6],
                  r[:, 7].astype(int), D, snaps, Qfm, mass_err, fm_err, time.perf_counter() - t0)
