"""局部注入源的支撑剂运移：只把盘54-28包的源项位置从“整列”改为“射孔周围半径 R 内的格”。

vendor/proppant_transport_core.py 原样不动。本模块复制其中与源项相关的三处代码，只改源项位置：
  - solve_lubrication     液相源 b[kin] 由“注入列全部活动格”改为“源区格”，v_ref 按源区周长取；
  - ProppantTransport._step  支撑剂源项改为对“源区格组”逐组注入（组内公式与包逐字相同）；
  - ProppantTransport.run    脱砂判据改为“源区全部格达到最大堆积”。
其余（对流、受阻沉降、桥堵、壁面因子、堆积再分配、诊断）直接继承包的实现。

source="column" 时源区退化为包的整列源（液相1列、支撑剂 n_inject_cols 列），结果须与 vendor 逐位一致，
见 test_local_source.py；source="radius" 为本研究采用的局部源。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import ndimage

from proppant_transport_core import (PHI_M, ProppantSpec, ProppantTransport, blocking_function,
                                     qp_hat, settling_velocity)

_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def active_mask_src(w, frac, seed, w_min=1e-5):
    """可流动单元：缝内＋缝宽达门限＋与源区连通（包的 active_mask 以注入列为种子，这里以源区为种子）。"""
    a = np.asarray(frac, bool) & (np.asarray(w, float) > w_min)
    if not a.any():
        return a
    lab, _ = ndimage.label(a, structure=_CROSS)
    ids = np.unique(lab[seed & a])
    if ids.size == 0:                       # 源区不在缝内时退回最大域（同包）
        cnt = np.bincount(lab.ravel())
        cnt[0] = 0
        ids = [int(cnt.argmax())]
    return np.isin(lab, ids)


def solve_lubrication_src(w, frac, dx, dz, mu_f, Q0, seed, j_inj, w_min=1e-5,
                          v_cap_mult=3.0, v_ref_rule="column"):
    """包 solve_lubrication 的复制，只改源项：液相注入源区每格均匀分配（包：注入列每格均匀）。

    v_ref_rule：
      "column"  包原式 v_ref = Q0 / (h_col · w̄_col)，h_col 为注入列活动高度；
      "radius"  同一约定换到圆形源区：v_ref = Q0 / (π R_eff · w̄_S)，R_eff = sqrt(A_S/π)。
                （列源两侧出流面积 2·h·w̄，包取 Q0/(h·w̄)＝2倍平均出流速度；圆源出流周长 2πR_eff，同取2倍。）
    返回 (p, us, uz, act, src)。
    """
    nz, nx = w.shape
    act = active_mask_src(w, frac, seed, w_min)
    src = seed & act
    if act.sum() < 10:
        z = np.zeros_like(w)
        return z, z.copy(), z.copy(), act, src

    idx = -np.ones((nz, nx), dtype=np.int64)
    ii, jj = np.nonzero(act)
    idx[ii, jj] = np.arange(ii.size)
    n = ii.size

    T = w ** 3 / (12.0 * mu_f)
    Tx = np.zeros((nz, nx)); Tz = np.zeros((nz, nx))
    Tx[:, :-1] = 0.5 * (T[:, :-1] + T[:, 1:])
    Tz[:-1, :] = 0.5 * (T[:-1, :] + T[1:, :])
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
    if src.any():                                    # ← 唯一改动：源区格（包：注入列格）
        si, sj = np.nonzero(src)
        kin = idx[si, sj]
        b[kin] += Q0 / kin.size / cell_v
    wa = w[ii, jj]
    b -= Q0 * wa / wa.sum() / cell_v                 # 缝宽加权汇（同包）

    kp = int(np.argmax(w[ii, jj]))
    A = A.tolil(); A[kp, :] = 0.0; A[kp, kp] = 1.0; A = A.tocsr()
    b[kp] = 0.0

    pv = spla.spsolve(A, b)
    p = np.zeros((nz, nx)); p[ii, jj] = pv

    qxf = np.zeros((nz, nx)); qzf = np.zeros((nz, nx))
    qxf[:, :-1] = -Tx[:, :-1] * (p[:, 1:] - p[:, :-1]) / dx
    qzf[:-1, :] = -Tz[:-1, :] * (p[1:, :] - p[:-1, :]) / dz

    hx = (Tx > 0).astype(float); hz = (Tz > 0).astype(float)
    sx = np.zeros((nz, nx)); cx = np.zeros((nz, nx))
    sx[:, 1:] += qxf[:, :-1]; cx[:, 1:] += hx[:, :-1]
    sx[:, :-1] += qxf[:, :-1]; cx[:, :-1] += hx[:, :-1]
    szz = np.zeros((nz, nx)); cz = np.zeros((nz, nx))
    szz[1:, :] += qzf[:-1, :]; cz[1:, :] += hz[:-1, :]
    szz[:-1, :] += qzf[:-1, :]; cz[:-1, :] += hz[:-1, :]

    us = np.zeros((nz, nx)); uz = np.zeros((nz, nx))
    ww = np.maximum(w, w_min)
    m = act & (cx > 0)
    us[m] = sx[m] / cx[m] / ww[m]
    m = act & (cz > 0)
    uz[m] = szz[m] / cz[m] / ww[m]

    if v_ref_rule == "column":                       # 包原式
        hcol = max(act[:, j_inj].sum() * dz, dz)
        wcol = w[act[:, j_inj], j_inj].mean() if act[:, j_inj].any() else max(w[act].mean(), w_min)
        v_ref = Q0 / max(hcol * wcol, 1e-12)
    elif v_ref_rule == "radius":
        r_eff = np.sqrt(src.sum() * cell_v / np.pi)
        v_ref = Q0 / max(np.pi * r_eff * w[src].mean(), 1e-12)
    else:
        raise ValueError(f"未知 v_ref_rule：{v_ref_rule!r}")
    v_cap = max(v_cap_mult * v_ref, 1e-9)
    vmag = np.hypot(us, uz)
    hot = vmag > v_cap
    if hot.any():
        sc = v_cap / vmag[hot]
        us[hot] *= sc
        uz[hot] *= sc
    return p, us, uz, act, src


class LocalSourceTransport(ProppantTransport):
    """包 ProppantTransport 的源项改为局部源；流动、沉降、桥堵、堆积与诊断全部继承。

    source="radius"：液相与支撑剂共用源区＝射孔点(source_x, frac_center_z)周围半径 radius_m 内的活动格。
    source="column"：复现包的整列源（液相取注入列，支撑剂取 n_inject_cols 列），用于回归测试。
    """

    def __init__(self, solver, results, spec: ProppantSpec, source="radius", radius_m=2.0,
                 cfl=0.35, v_cap_mult=3.0, n_inject_cols=1):
        self.s = solver
        self.spec = spec
        self.cfl = cfl
        self.n_inject_cols = max(int(n_inject_cols), 1)
        self.source = source
        self.radius_m = float(radius_m)
        self.w = np.asarray(results['width'], dtype=float)
        self.frac = np.asarray(results['fracture'], dtype=bool)
        self.dx = float(solver.x[1] - solver.x[0])
        self.dz = float(solver.z[1] - solver.z[0])
        self.mu_f = float(solver.mu)
        self.Q0 = float(solver.Q0)
        self.j_inj = int(solver.injection_x_idx)
        self.w_min = 1e-5

        nz, nx = self.w.shape
        if source == "column":
            seed = np.zeros((nz, nx), dtype=bool)
            seed[:, self.j_inj] = True
            rule = "column"
        elif source == "radius":
            x0 = float(getattr(solver, "source_x", solver.x[self.j_inj]))
            z0 = float(solver.frac_center_z)
            seed = ((np.asarray(solver.x)[None, :] - x0) ** 2
                    + (np.asarray(solver.z)[:, None] - z0) ** 2) <= self.radius_m ** 2 + 1e-9
            rule = "radius"
        else:
            raise ValueError(f"source 只能是 'radius' 或 'column'，收到 {source!r}。")
        self.p, self.us, self.uz, self.act, src = solve_lubrication_src(
            self.w, self.frac, self.dx, self.dz, self.mu_f, self.Q0, seed, self.j_inj,
            self.w_min, v_cap_mult, rule)
        self.B = blocking_function(self.w, spec.a)
        self.d_rho = spec.rho_p - spec.rho_f
        self._v_reject = 0.0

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

        # 支撑剂源区格组 [(行号数组, 列号)]（裁剪坐标）
        if source == "column":
            self.inj_cols = self._resolve_inject_cols()
            self.src_groups = [(np.nonzero(self.cact[:, j])[0], j) for j in self.inj_cols]
        else:
            csrc = src[sl]
            self.inj_cols = [int(j) for j in np.unique(np.nonzero(csrc)[1])]
            self.src_groups = [(np.nonzero(csrc[:, j])[0], j) for j in self.inj_cols]
        self.source_mask = np.zeros_like(self.act)
        for ic, j in self.src_groups:
            self.source_mask[ic + self.i0, j + self.j0] = True
        self.liquid_source_mask = src

    # -------- 单步推进：只改源项 --------
    def _step(self, phib, dt, phi_in):
        w, a, act = self.cw, self.spec.a, self.cact
        Fx = np.zeros_like(w); Fz = np.zeros_like(w)

        fa = act[:, :-1] & act[:, 1:]
        if fa.any():
            uf = 0.5 * (self.cus[:, :-1] + self.cus[:, 1:])
            wf = 0.5 * (w[:, :-1] + w[:, 1:])
            up = np.where(uf >= 0, phib[:, :-1], phib[:, 1:])
            Bf = np.where(uf >= 0, self.cB[:, :-1], self.cB[:, 1:])
            f = Bf * qp_hat(up, wf, a) * wf * uf
            Fx[:, :-1] = np.where(fa, f, 0.0)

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

        full = phib >= 0.999
        blk = np.zeros_like(w, dtype=bool)
        blk[:, :-1] |= (Fx[:, :-1] > 0) & full[:, 1:]
        blk[:, :-1] |= (Fx[:, :-1] < 0) & full[:, :-1]
        Fx[blk] = 0.0
        blk[:] = False
        blk[:-1, :] |= (Fz[:-1, :] > 0) & full[1:, :]
        blk[:-1, :] |= (Fz[:-1, :] < 0) & full[:-1, :]
        Fz[blk] = 0.0

        div = np.zeros_like(w)
        div[:, :-1] -= Fx[:, :-1] / self.dx
        div[:, 1:] += Fx[:, :-1] / self.dx
        div[:-1, :] -= Fz[:-1, :] / self.dz
        div[1:, :] += Fz[:-1, :] / self.dz

        new = phib.copy()
        ww = np.maximum(w, self.w_min)
        new[act] += dt * div[act] / ww[act]

        # ← 唯一改动：按源区格组注入；组内公式与包逐字相同（每格 φ_b 增量相同＝按缝宽体积加权）
        if phi_in > 0:
            wtot = sum(float(w[ic, j].sum()) for ic, j in self.src_groups)
            if wtot > 0:
                qin = self.Q0 * phi_in / PHI_M
                for ic, j in self.src_groups:
                    wc = w[ic, j]
                    new[ic, j] += dt * qin * (wc.sum() / wtot) * (
                        wc / wc.sum()) / (wc * self.dx * self.dz)

        return self._relax_packing(new, act, ww)

    # -------- 主循环：只改脱砂判据 --------
    def run(self, t_end=3600.0, n_snap=0, verbose=True):
        phib = np.zeros_like(self.cw)
        dt = self._dt_stable()
        nstep = max(int(np.ceil(t_end / dt)), 1)
        dt = t_end / nstep
        v_inj = 0.0
        self._v_reject = 0.0
        t_so = np.nan
        snaps = []
        snap_at = set(np.linspace(0, nstep, n_snap + 1).astype(int)[1:]) if n_snap else set()
        if verbose:
            print(f'  [{self.spec.name}] dt={dt:.4f}s  步数={nstep}  源区格数={int(self.source_mask.sum())}')
        for k in range(nstep):
            t = k * dt
            # 源区全部格达最大堆积＝射孔处脱砂（包：注入列全部格达最大堆积），停注后继续推进
            if np.isnan(t_so) and all((phib[ic, j] >= 0.999).sum() >= max(ic.size, 1)
                                      for ic, j in self.src_groups):
                t_so = t
                if verbose:
                    print(f'     射孔处脱砂 @ t={t:.1f}s，停注并继续运移推进')
            pin = 0.0 if not np.isnan(t_so) else self._phi_inj(t, t_end)
            v_inj += self.Q0 * pin * dt
            phib = self._step(phib, dt, pin)
            if (k + 1) in snap_at:
                snaps.append((t + dt, self._expand(phib)))
        out = self._diagnose(self._expand(phib), v_inj, dt, nstep, snaps)
        out['t_screenout'] = t_so
        out['v_reject'] = self._v_reject
        out['source_mask'] = self.source_mask
        return out
