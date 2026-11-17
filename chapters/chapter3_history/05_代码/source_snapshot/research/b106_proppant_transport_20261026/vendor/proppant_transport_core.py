# -*- coding: utf-8 -*-
"""
缝内支撑剂运移模块（彩色版）
============================================================
在已收敛的裂缝几何（冻结缝宽 w、裂缝掩膜 frac）上求解支撑剂运移。

两步法：
  Step 1  冻结缝宽上的润滑方程 -> 缝内压力场与浆体通量 q_s
  Step 2  支撑剂浓度显式有限体积推进（重力沉降 / 浮力上浮 + 桥堵 + 堆积封顶）

控制方程（Dontsov & Peirce, Int. J. Solids Struct. 63:206-218, 2015）
    d w /dt + div q_s + g_L = 0
    d (w phi_bar)/dt + div q_p = 0
    q_s = -(w^3 / 12 mu_f) * Qs_hat * grad p
    q_p = B * Qp_hat * q_s  -  B * (a^2 w / 12 mu_f) (rho_p - rho_f) g e_z * Gp_hat

其中 phi_bar = <phi>/phi_m 为归一化支撑剂浓度，phi_m = 0.585。
B(w/a) 为桥堵函数（原文式 3，N = 3）。

闭合关系说明（重要）：
    原文的 Qs_hat / Qp_hat / Gp_hat 由 Boyer et al.(2011) 本构的渠道流解数值给出，
    无解析式。本模块采用等价渐近行为的解析代理式：
      Qs_hat -> Maron-Pierce 浆体流度 (1-phi_bar)^2
      Qp_hat -> phi_bar * 滑移修正 * 壁面修正（稀相退化为纯对流）
      Gp_hat -> (8/3) phi_bar * Richardson-Zaki 受阻因子 * 壁面修正
    Gp_hat 的系数 8/3 由稀相极限反解得到，可严格退化到 Stokes 沉降：
      v_set = (rho_p - rho_f) g d_p^2 / (18 mu_f)
    该退化在 self_test() 中做数值校验。
"""

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

PHI_M = 0.585      # 最大堆积浓度
N_BRIDGE = 3.0     # 桥堵门限：w/(2a) < N 时完全桥堵
N_RZ = 5.0         # Richardson-Zaki 受阻沉降指数
N_SLIP = 0.5       # 对流滑移指数
G_ACC = 9.81


# ------------------------------------------------------------------
#  支撑剂规格
# ------------------------------------------------------------------
@dataclass(frozen=True)
class ProppantSpec:
    """支撑剂 / 上浮剂规格。rho_p < rho_f 时自动转为上浮行为。"""
    name: str
    d_p: float                     # 颗粒直径 (m)
    rho_p: float                   # 颗粒表观密度 (kg/m3)
    rho_f: float = 1000.0          # 携砂液密度 (kg/m3)
    phi_inj: float = 0.18          # 注入体积浓度（实际，非归一化）
    pad_fraction: float = 0.25     # 前置液占注入时长比例
    # --- 尾追与顶替（默认关闭，保持与既有结果逐点一致）---
    tail_fraction: float = 0.0     # 尾追段占注入时长比例
    tail_multiplier: float = 1.0   # 尾追浓度 / 设计浓度
    flush_fraction: float = 0.0    # 顶替（降砂至 0）占注入时长比例
    color: str = 'tab:blue'
    cmap: str = 'YlOrBr'
    tag: str = ''

    def __post_init__(self):
        """校验分段比例与浓度上限。"""
        seg = self.pad_fraction + self.tail_fraction + self.flush_fraction
        if seg >= 1.0:
            raise ValueError(
                f'{self.name}: pad+tail+flush={seg:.3f} 必须 <1，'
                '否则主升砂段被挤掉')
        phi_max = self.phi_inj * max(self.tail_multiplier, 1.0)
        if phi_max >= PHI_M:
            raise ValueError(
                f'{self.name}: 尾追浓度 {phi_max:.3f} 已达最大堆积 '
                f'PHI_M={PHI_M}，物理上不可注入')

    @property
    def a(self) -> float:
        return 0.5 * self.d_p

    @property
    def sg_eff(self) -> float:
        return self.rho_p / self.rho_f

    @property
    def is_buoyant(self) -> bool:
        return self.rho_p < self.rho_f

    def stokes_velocity(self, mu_f: float) -> float:
        """Stokes 单颗粒沉降速度 (m/s)，正为沉降、负为上浮。"""
        return (self.rho_p - self.rho_f) * G_ACC * self.d_p ** 2 / (18.0 * mu_f)

    def hindered_velocity(self, mu_f: float, phi: float = 0.15) -> float:
        """受阻沉降速度 (m/s)。"""
        return self.stokes_velocity(mu_f) * (1.0 - phi) ** N_RZ

    def bridging_width(self, n: float = N_BRIDGE) -> float:
        """桥堵临界缝宽 w_B = d_p (N+1) (m)。"""
        return self.d_p * (n + 1.0)


# ------------------------------------------------------------------
#  闭合关系
# ------------------------------------------------------------------
def blocking_function(w: np.ndarray, a: float, n: float = N_BRIDGE) -> np.ndarray:
    """桥堵函数 B(w/a)，Dontsov & Peirce (2015) 式 (3)。"""
    r = w / (2.0 * a)
    r_b = n + 1.0
    B = np.zeros_like(w, dtype=float)
    mid = (r >= n) & (r < r_b)
    B[mid] = 0.5 * (1.0 + np.cos(np.pi * (r_b - r[mid])))
    B[r >= r_b] = 1.0
    return B


def qs_hat(phib: np.ndarray) -> np.ndarray:
    """浆体流度（有效黏度倒数），Maron-Pierce 形式，稀相 -> 1。"""
    return np.clip(1.0 - phib, 0.0, 1.0) ** 2


def wall_factor(w: np.ndarray, a: float) -> np.ndarray:
    """壁面阻滞因子，w -> 2a 时趋 0。"""
    return np.clip(1.0 - 2.0 * a / np.maximum(w, 1e-9), 0.0, 1.0)


def qp_hat(phib: np.ndarray, w: np.ndarray, a: float) -> np.ndarray:
    """归一化支撑剂对流通量因子，稀相 -> phi_bar（纯对流）。"""
    return phib * np.clip(1.0 - phib, 0.0, 1.0) ** N_SLIP * wall_factor(w, a)


def gp_hat(phib: np.ndarray, w: np.ndarray, a: float) -> np.ndarray:
    """归一化重力通量因子，稀相极限严格退化到 Stokes 沉降。"""
    phi = np.clip(phib * PHI_M, 0.0, PHI_M)
    return (8.0 / 3.0) * phib * (1.0 - phi) ** N_RZ * wall_factor(w, a) ** 2


# ------------------------------------------------------------------
#  Step 1: 冻结缝宽上的润滑压力场
# ------------------------------------------------------------------
def active_mask(w, frac, j_inj, w_min=1e-5):
    """可流动单元：缝内 + 缝宽达门限 + 与射孔柱连通。

    缝宽门限会把极薄的尖端单元切断，产生孤立岛（无边界条件 -> 奇异矩阵），
    故只保留含射孔柱的连通域。
    """
    from scipy import ndimage
    a = np.asarray(frac, bool) & (np.asarray(w, float) > w_min)
    if not a.any():
        return a
    st = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    lab, n = ndimage.label(a, structure=st)
    ids = np.unique(lab[:, j_inj][a[:, j_inj]]) if a[:, j_inj].any() else []
    if len(ids) == 0:                       # 射孔柱不在缝内时退回最大域
        cnt = np.bincount(lab.ravel())
        cnt[0] = 0
        ids = [int(cnt.argmax())]
    return np.isin(lab, ids)


def solve_lubrication(w, frac, dx, dz, mu_f, Q0, j_inj, w_min=1e-5,
                      v_cap_mult=3.0):
    """在冻结缝宽上解 div( w^3/(12 mu) grad p ) = sink - source。

    汇项按缝宽加权分布（代表滤失 + 缝内储集），总量与注入量平衡，
    保证内部存在物理合理的压力梯度与流场。

    返回 (p, us, uz)：压力场 (Pa) 与浆体速度分量 (m/s)。
    """
    nz, nx = w.shape
    act = active_mask(w, frac, j_inj, w_min)
    if act.sum() < 10:
        z = np.zeros_like(w)
        return z, z.copy(), z.copy(), act

    idx = -np.ones((nz, nx), dtype=np.int64)
    ii, jj = np.nonzero(act)
    idx[ii, jj] = np.arange(ii.size)
    n = ii.size

    T = w ** 3 / (12.0 * mu_f)                      # 传导系数
    Tx = np.zeros((nz, nx)); Tz = np.zeros((nz, nx))
    Tx[:, :-1] = 0.5 * (T[:, :-1] + T[:, 1:])       # j 与 j+1 之间的面
    Tz[:-1, :] = 0.5 * (T[:-1, :] + T[1:, :])       # i 与 i+1 之间的面
    Tx[:, :-1] *= (act[:, :-1] & act[:, 1:])
    Tz[:-1, :] *= (act[:-1, :] & act[1:, :])

    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    for (Tf, di, dj, h) in ((Tx, 0, 1, dx), (Tz, 1, 0, dz)):
        fi, fj = np.nonzero(Tf > 0)
        if fi.size == 0:
            continue
        k1 = idx[fi, fj]; k2 = idx[fi + di, fj + dj]
        c = Tf[fi, fj] / h ** 2
        rows.extend([k1, k2]); cols.extend([k2, k1]); vals.extend([-c, -c])
        np.add.at(diag, k1, c); np.add.at(diag, k2, c)
    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag)

    A = sp.coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()

    cell_v = dx * dz
    b = np.zeros(n)
    src_col = act[:, j_inj]
    if src_col.any():                                # 射孔柱注入
        kin = idx[np.nonzero(src_col)[0], j_inj]
        b[kin] += Q0 / kin.size / cell_v
    wa = w[ii, jj]
    b -= Q0 * wa / wa.sum() / cell_v                 # 缝宽加权汇

    kp = int(np.argmax(w[ii, jj]))                   # 固定参考压力
    A = A.tolil(); A[kp, :] = 0.0; A[kp, kp] = 1.0; A = A.tocsr()
    b[kp] = 0.0

    pv = spla.spsolve(A, b)
    p = np.zeros((nz, nx)); p[ii, jj] = pv

    # 面通量重构（与压力方程同一套面传导系数，保证离散一致）。
    # 不能用中心差分算 grad p：非活动单元的 p=0 只是占位值而非物理压力，
    # 跨界面差分会放出巨大的假梯度。
    qxf = np.zeros((nz, nx)); qzf = np.zeros((nz, nx))
    qxf[:, :-1] = -Tx[:, :-1] * (p[:, 1:] - p[:, :-1]) / dx
    qzf[:-1, :] = -Tz[:-1, :] * (p[1:, :] - p[:-1, :]) / dz

    # 面通量 -> 单元中心（只对存在的面取平均，缺面处退化为单侧）
    hx = (Tx > 0).astype(float); hz = (Tz > 0).astype(float)
    sx = np.zeros((nz, nx)); cx = np.zeros((nz, nx))
    sx[:, 1:] += qxf[:, :-1]; cx[:, 1:] += hx[:, :-1]
    sx[:, :-1] += qxf[:, :-1]; cx[:, :-1] += hx[:, :-1]
    sz = np.zeros((nz, nx)); cz = np.zeros((nz, nx))
    sz[1:, :] += qzf[:-1, :]; cz[1:, :] += hz[:-1, :]
    sz[:-1, :] += qzf[:-1, :]; cz[:-1, :] += hz[:-1, :]

    us = np.zeros((nz, nx)); uz = np.zeros((nz, nx))
    ww = np.maximum(w, w_min)
    m = act & (cx > 0)
    us[m] = sx[m] / cx[m] / ww[m]
    m = act & (cz > 0)
    uz[m] = sz[m] / cz[m] / ww[m]

    # 残余正则化：w -> w_min 的极薄单元处 q_s/w 仍可能偏大，
    # 以射孔断面特征速度的 v_cap_mult 倍等方向封顶（保留流线方向）。
    hcol = max(act[:, j_inj].sum() * dz, dz)
    wcol = w[act[:, j_inj], j_inj].mean() if act[:, j_inj].any() else max(w[act].mean(), w_min)
    v_ref = Q0 / max(hcol * wcol, 1e-12)
    v_cap = max(v_cap_mult * v_ref, 1e-9)
    vmag = np.hypot(us, uz)
    hot = vmag > v_cap
    if hot.any():
        sc = v_cap / vmag[hot]
        us[hot] *= sc
        uz[hot] *= sc
    return p, us, uz, act


def settling_velocity(phib, w, a, d_rho, mu_f):
    """受阻沉降速度场 (m/s)。正为 +z（本网格 z 向下 = 沉降），负为上浮。

    稀相、无壁面时严格退化为 Stokes: v = d_rho g d_p^2 / (18 mu_f)。
    """
    phi = np.clip(phib * PHI_M, 0.0, PHI_M)
    v_st = d_rho * G_ACC * (2.0 * a) ** 2 / (18.0 * mu_f)
    return v_st * (1.0 - phi) ** N_RZ * wall_factor(w, a) ** 2


# ------------------------------------------------------------------
#  Step 2: 支撑剂浓度显式有限体积推进
# ------------------------------------------------------------------
class ProppantTransport:
    """冻结缝宽上的支撑剂运移求解器。

    用法:
        pt = ProppantTransport(solver, results, spec)
        out = pt.run(t_end=3600.0)
    """

    def __init__(self, solver, results, spec: ProppantSpec, cfl=0.35,
                 v_cap_mult=3.0, n_inject_cols=1):
        """n_inject_cols: 支撑剂源项摊开的列数（奇数，射孔柱居中）。

        默认 1 = 全部倒进射孔柱那一列，与既有结果完全一致。取 >1 时按各列
        缝宽体积加权分配，总注入量不变；脱砂判据同步改为"全部注入列均达
        最大堆积"。单列注入会在射孔柱造出人为的填砂条带，并因脱砂判据正好
        取该列而提前触发脱砂——详见 v2 notebook 的注入源项分布敏感性一节。
        液相源项（solve_lubrication）不受此参数影响，仍取单列。
        """
        self.s = solver
        self.spec = spec
        self.cfl = cfl
        self.n_inject_cols = max(int(n_inject_cols), 1)
        self.w = np.asarray(results['width'], dtype=float)
        self.frac = np.asarray(results['fracture'], dtype=bool)
        self.dx = float(solver.x[1] - solver.x[0])
        self.dz = float(solver.z[1] - solver.z[0])
        self.mu_f = float(solver.mu)
        self.Q0 = float(solver.Q0)
        self.j_inj = int(solver.injection_x_idx)
        self.w_min = 1e-5
        self.p, self.us, self.uz, self.act = solve_lubrication(
            self.w, self.frac, self.dx, self.dz, self.mu_f, self.Q0,
            self.j_inj, self.w_min, v_cap_mult)
        self.B = blocking_function(self.w, spec.a)
        self.d_rho = spec.rho_p - spec.rho_f
        self._v_reject = 0.0

        # 裁剪到活动包围盒（缝只占全网格约 1/6，显式推进只需在此范围内做）
        ii, jj = np.nonzero(self.act)
        if ii.size:
            self.i0, self.i1 = int(ii.min()), int(ii.max()) + 1
            self.j0, self.j1 = int(jj.min()), int(jj.max()) + 1
        else:
            self.i0, self.i1, self.j0, self.j1 = 0, 1, 0, 1
        sl = (slice(self.i0, self.i1), slice(self.j0, self.j1))
        self.cw = self.w[sl]
        self.cact = self.act[sl]
        self.cus = self.us[sl]
        self.cuz = self.uz[sl]
        self.cB = self.B[sl]
        self.cj_inj = self.j_inj - self.j0
        self.inj_cols = self._resolve_inject_cols()

    def _resolve_inject_cols(self):
        """注入列清单（裁剪坐标系），以射孔柱居中，越界与空列剔除。"""
        h = self.n_inject_cols // 2
        jc = self.cj_inj
        js = [j for j in range(jc - h, jc + h + 1)
              if 0 <= j < self.cw.shape[1] and self.cact[:, j].any()]
        return js or [jc]

    # -------- 注入调度 --------
    def _phi_inj(self, t, t_end):
        """注入浓度调度（四段）：前置液 -> 升砂 -> 尾追 -> 顶替。

        分段按注入时长比例给出：
          [0, pad)                     前置液，φ=0
          [pad, 1-tail-flush)          线性升砂，0.15φ 起、半程到设计浓度 φ
          [1-tail-flush, 1-flush)      尾追，φ × tail_multiplier
          [1-flush, 1]                 顶替，φ=0（近井会被冲出无砂区）

        tail_fraction = flush_fraction = 0 时退化为原两段调度（前置液 +
        升砂），与既有结果逐点一致。
        """
        sp = self.spec
        f = t / max(t_end, 1e-9)
        pad, tail, flush = sp.pad_fraction, sp.tail_fraction, sp.flush_fraction

        if f <= pad:
            return 0.0                          # 前置液
        if flush > 0.0 and f >= 1.0 - flush:
            return 0.0                          # 顶替（降砂）
        if tail > 0.0 and f >= 1.0 - tail - flush:
            return sp.phi_inj * sp.tail_multiplier   # 尾追

        # 主升砂段：在 [pad, 1-tail-flush) 内归一化，半程达设计浓度
        span = max(1.0 - tail - flush - pad, 1e-9)
        r = (f - pad) / span
        return sp.phi_inj * (0.15 + 0.85 * min(r / 0.5, 1.0))

    def _dt_stable(self):
        vmax = abs(settling_velocity(np.zeros(1), np.array([self.w.max()]),
                                     self.spec.a, self.d_rho, self.mu_f)[0])
        ux = np.abs(self.cus[self.cact]); uzz = np.abs(self.cuz[self.cact])
        sx = ux.max() if ux.size else 0.0
        sz = (uzz.max() if uzz.size else 0.0) + vmax
        denom = sx / self.dx + sz / self.dz
        return self.cfl / denom if denom > 0 else 1.0

    # -------- 单步推进 --------
    def _step(self, phib, dt, phi_in):
        """在裁剪后的包围盒上推进一步。phib 为裁剪后数组。"""
        w, a, act = self.cw, self.spec.a, self.cact
        Fx = np.zeros_like(w); Fz = np.zeros_like(w)

        # 水平面 (j -> j+1)：纯对流
        fa = act[:, :-1] & act[:, 1:]
        if fa.any():
            uf = 0.5 * (self.cus[:, :-1] + self.cus[:, 1:])
            wf = 0.5 * (w[:, :-1] + w[:, 1:])
            up = np.where(uf >= 0, phib[:, :-1], phib[:, 1:])
            Bf = np.where(uf >= 0, self.cB[:, :-1], self.cB[:, 1:])
            f = Bf * qp_hat(up, wf, a) * wf * uf
            Fx[:, :-1] = np.where(fa, f, 0.0)

        # 垂直面 (i -> i+1)：对流 + 重力（z 向下，沉降为 +）
        fb = act[:-1, :] & act[1:, :]
        if fb.any():
            ua = 0.5 * (self.cuz[:-1, :] + self.cuz[1:, :])
            wf = 0.5 * (w[:-1, :] + w[1:, :])
            up0 = np.where(ua >= 0, phib[:-1, :], phib[1:, :])
            vs = settling_velocity(up0, wf, a, self.d_rho, self.mu_f)
            ut = ua + vs
            up = np.where(ut >= 0, phib[:-1, :], phib[1:, :])
            Bf = np.where(ut >= 0, self.cB[:-1, :], self.cB[1:, :])
            f = Bf * qp_hat(up, wf, a) * wf * ut
            Fz[:-1, :] = np.where(fb, f, 0.0)

        # 堆积封顶：禁止流入已达最大堆积的单元
        full = phib >= 0.999
        blk = np.zeros_like(w, dtype=bool)
        blk[:, :-1] |= (Fx[:, :-1] > 0) & full[:, 1:]
        blk[:, :-1] |= (Fx[:, :-1] < 0) & full[:, :-1]
        Fx[blk] = 0.0
        blk[:] = False
        blk[:-1, :] |= (Fz[:-1, :] > 0) & full[1:, :]
        blk[:-1, :] |= (Fz[:-1, :] < 0) & full[:-1, :]
        Fz[blk] = 0.0

        # 只在活动单元对之间的内部面上累加，缝壁与缝尖自动为零通量：
        # 滤失只带走液体，颗粒留在缝内（故支撑剂严格守恒）。
        div = np.zeros_like(w)
        div[:, :-1] -= Fx[:, :-1] / self.dx      # 流出 j
        div[:, 1:] += Fx[:, :-1] / self.dx       # 流入 j+1
        div[:-1, :] -= Fz[:-1, :] / self.dz      # 流出 i
        div[1:, :] += Fz[:-1, :] / self.dz       # 流入 i+1

        new = phib.copy()
        ww = np.maximum(w, self.w_min)
        new[act] += dt * div[act] / ww[act]

        # 射孔柱注入源（n_inject_cols>1 时按缝宽体积加权摊到相邻列）
        if phi_in > 0:
            js = self.inj_cols
            wtot = sum(float(w[act[:, j], j].sum()) for j in js)
            if wtot > 0:
                qin = self.Q0 * phi_in / PHI_M
                for j in js:
                    ic = np.nonzero(act[:, j])[0]
                    wc = w[ic, j]
                    new[ic, j] += dt * qin * (wc.sum() / wtot) * (
                        wc / wc.sum()) / (wc * self.dx * self.dz)

        # 超出最大堆积的部分记为弃量（脱砂信号），不静默丢弃
        over = np.maximum(new - 1.0, 0.0)
        return self._relax_packing(new, act, ww)

    # -------- 堆积再分配 --------
    def _relax_packing(self, phib, act, ww):
        """把超过最大堆积的部分沿逆沉降方向堆高，而不是直接丢弃。

        砂床填满底部单元后应继续向上长高（上浮剂则向下加厚）。
        原先的 np.clip 会把这部分静默抹掉，使砂的留存率虚低。

        实现为"沿堆积方向的单向贪心充填"：余量只能向堆积方向流动，
        可穿过已满单元继续上堆（逐行搬运会在满行处死锁）。

        设沿堆积方向的累计余量 A(k)、累计空间 R(k)，G(k) = A(k) - R(k)，
        则通过第 k 格后的累计沉积量为
            D(k) = R(k) + min(0, G(0), ..., G(k)),
        本格接收量 dep(k) = D(k) - D(k-1)。
        该式保证 0 <= dep(k) <= 空间(k)（因 min 累积单调不增），因此
        末尾的 clip 不再抹掉任何质量。

        注意：不能写成 D(k) = min(A(k), R(k))。当余量出现在"已满"单元、
        而空间位于其逆堆积方向一侧时，该式会把沉积量记到没有空间的格子上，
        随后被 clip 静默丢弃（见 test_relax_packing.py 的失效用例）。
        """
        over = np.where(act, np.maximum(phib - 1.0, 0.0), 0.0)
        if not over.any():
            return phib

        base = np.minimum(phib, 1.0)
        exc = over * ww                                   # 余量体积
        room = np.where(act, 1.0 - base, 0.0) * ww        # 可容空间

        # 堆积方向：沉降(d_rho>=0) -> 向上堆(i 减小)，故沿 i 反序累积
        flip = self.d_rho >= 0
        sl = slice(None, None, -1) if flip else slice(None)
        e, rm = exc[sl], room[sl]

        A = np.cumsum(e, axis=0)                          # 累计余量（含本格）
        R = np.cumsum(rm, axis=0)                         # 累计空间（含本格）
        G = A - R
        M = np.minimum.accumulate(np.minimum(G, 0.0), axis=0)   # 含 G(-1)=0
        D = R + M                                         # 通过本格的累计沉积
        dep = np.diff(np.concatenate(
            (np.zeros((1,) + D.shape[1:]), D), axis=0), axis=0)

        phib = base + np.divide(dep[sl], ww, out=np.zeros_like(ww),
                                where=ww > 0)
        # 顶端仍溢出的部分：无处可堆
        left = G[-1] - M[-1]
        self._v_reject += float(left.sum() * self.dx * self.dz * PHI_M)
        return np.clip(phib, 0.0, 1.0)

    # -------- 主循环 --------
    def run(self, t_end=3600.0, n_snap=0, verbose=True):
        phib = np.zeros_like(self.cw)
        dt = self._dt_stable()
        nstep = max(int(np.ceil(t_end / dt)), 1)
        dt = t_end / nstep
        v_inj = 0.0
        self._v_reject = 0.0
        t_so = np.nan                 # 井底脱砂时刻
        snaps = []
        snap_at = set(np.linspace(0, nstep, n_snap + 1).astype(int)[1:]) if n_snap else set()
        ncol_of = {j: max(int(self.cact[:, j].sum()), 1)
                   for j in self.inj_cols}
        if verbose:
            print(f'  [{self.spec.name}] dt={dt:.3f}s  步数={nstep}  '
                  f'v_set={self.spec.hindered_velocity(self.mu_f)*100:+.3f} cm/s')
        for k in range(nstep):
            t = k * dt
            # 射孔柱达最大堆积 = 井底脱砂，停止注入；此后继续推进，
            # 让重力沉降 / 浮力上浮重新分配已入缝的支撑剂。
            if np.isnan(t_so) and all(
                    (phib[:, j] >= 0.999).sum() >= ncol_of[j]
                    for j in self.inj_cols):
                t_so = t
                if verbose:
                    print(f'     井底脱砂 @ t={t:.0f}s，停注并继续运移推进')
            pin = 0.0 if not np.isnan(t_so) else self._phi_inj(t, t_end)
            v_inj += self.Q0 * pin * dt
            phib = self._step(phib, dt, pin)
            if (k + 1) in snap_at:
                snaps.append((t + dt, self._expand(phib)))
        out = self._diagnose(self._expand(phib), v_inj, dt, nstep, snaps)
        out['t_screenout'] = t_so
        out['v_reject'] = self._v_reject
        return out

    def _expand(self, cropped):
        """裁剪数组还原到全网格。"""
        full = np.zeros_like(self.w)
        full[self.i0:self.i1, self.j0:self.j1] = cropped
        return full

    # -------- 诊断 --------
    def _diagnose(self, phib, v_inj, dt, nstep, snaps):
        s, w, act = self.s, self.w, self.act
        cell = self.dx * self.dz
        v_in_frac = float((phib * w * PHI_M)[act].sum() * cell)
        conc = phib * PHI_M
        packed = (phib >= 0.90) & act
        zr = s.z_real_grid

        # 有效支撑高度：按列统计被支撑单元的深度跨度
        propped = (phib >= 0.05) & act
        h_col = np.zeros(s.nx)
        for j in range(s.nx):
            c = propped[:, j]
            if c.any():
                h_col[j] = zr[c][-1] - zr[c][0]
        j0 = self.j_inj
        # 射孔中心深度由求解器给出（原先硬编码 1914.0 只对场景 C 成立，
        # 换井后会把上返比算错）。两套求解器都提供 frac_center_z。
        z_perf = float(s._relative_to_real_z(s.frac_center_z))
        m_up = propped & (zr[:, None] < z_perf)
        m_lo = propped & (zr[:, None] >= z_perf)
        vol_up = float((phib * w)[m_up].sum() * cell * PHI_M)
        vol_lo = float((phib * w)[m_lo].sum() * cell * PHI_M)
        wsum = float((phib * w)[act].sum())
        z_cent = (float((phib * w * zr[:, None])[act].sum()) / wsum
                  if wsum > 0 else np.nan)
        frac_area = float(act.sum() * cell)
        prop_area = float(propped.sum() * cell)
        return {
            'z_perf': z_perf,
            'spec': self.spec, 'phib': phib, 'conc': conc, 'packed': packed,
            'pressure': self.p, 'us': self.us, 'uz': self.uz, 'B': self.B,
            'propped': propped, 'h_col': h_col, 'snaps': snaps,
            'dt': dt, 'nstep': nstep,
            'v_inj': v_inj, 'v_in_frac': v_in_frac,
            'retention': v_in_frac / v_inj if v_inj > 0 else np.nan,
            'propped_height_max': float(h_col.max()) if h_col.size else 0.0,
            'propped_height_well': float(h_col[j0]),
            'propped_half_length': float(self.dx * (h_col > 0).sum() / 2.0),
            'vol_above_perf': vol_up, 'vol_below_perf': vol_lo,
            'upward_ratio': vol_up / (vol_up + vol_lo) if (vol_up + vol_lo) > 0 else np.nan,
            'z_centroid': z_cent,
            'coverage': prop_area / frac_area if frac_area > 0 else np.nan,
            'conc_max': float(conc[act].max()) if act.any() else 0.0,
            'packed_area_ratio': float(packed.sum() / act.sum()) if act.any() else 0.0,
        }


# ------------------------------------------------------------------
#  标准支撑剂 / 上浮剂库
# ------------------------------------------------------------------
def default_specs(rho_f=1000.0, phi_inj=0.06):
    """三类对照：常规砂（沉降）、超低密度（近中性）、上浮剂（负密度差）。

    phi_inj 默认 6%（对应铺砂浓度约 3 kg/m2，占本例缝容量 28%）。
    18% 会在 t~1900s 井底脱砂，重力分异来不及发育，不适合做对照。
    """
    return [
        ProppantSpec('石英砂 40/70', 0.30e-3, 2650.0, rho_f, phi_inj,
                     color='#B8860B', cmap='YlOrBr', tag='常规砂 SG2.65（重力沉降）'),
        ProppantSpec('超低密度 ULW', 0.40e-3, 1066.0, rho_f, phi_inj,
                     color='#2E8B57', cmap='YlGn', tag='ULW ASG1.066（近中性浮力）'),
        ProppantSpec('上浮剂（核桃壳）', 0.60e-3, 1250.0, 1350.0, phi_inj,
                     color='#4169E1', cmap='PuBu', tag='上浮剂 SG1.25 / 加重液 SG1.35'),
    ]


def self_test():
    """校验 Stokes 极限退化与桥堵门限。"""
    ok = True
    mu = 4.5e-3
    for sp_ in default_specs():
        wbig = np.array([1.0e4])                  # w/a -> inf，壁面因子 -> 1
        v_num = settling_velocity(np.zeros(1), wbig, sp_.a,
                                  sp_.rho_p - sp_.rho_f, mu)[0]
        v_ana = sp_.stokes_velocity(mu)
        rel = abs(v_num - v_ana) / max(abs(v_ana), 1e-30)
        ok &= rel < 1e-6
        print(f'  {sp_.name:18s} Stokes 校验 rel.err={rel:.2e}  '
              f'v={v_ana*100:+.4f} cm/s  w_B={sp_.bridging_width()*1e3:.2f} mm')
    b = blocking_function(np.array([1.0e-3, 2.0e-3, 5.0e-3]), 0.3e-3)
    print(f'  桥堵函数 B(w=1,2,5mm | a=0.3mm) = {np.round(b, 3)}')
    ok &= (b[0] == 0.0) and (b[-1] == 1.0)
    print(f'  自检结果: {"通过" if ok else "失败"}')
    return ok


if __name__ == '__main__':
    self_test()
