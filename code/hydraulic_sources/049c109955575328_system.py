"""TPFA 组装与求解。未知量为压降 D = p_i(z) − p（重力已在 p_i 中抵消）。

节点：基质 (k, j, i) → k·ny·nx + j·nx + i；缝面单元 f → Nm + f。射孔缝面单元为 Dirichlet（D = Δp）。
连接 T = A / μ / (d_a/κ_a + d_b/κ_b)：
  基质 x、y 向 κ = k_h·m(D)，z 向 κ = k_v·m(D)，m = exp(−γξD)；
  缝—缝 κ = C(σ')/2（半域），面积取边长；缝—基质 d_f = 0、κ_m = k_h·m。
线性系统对称正定（M 矩阵），用 pypardiso mtype=2（上三角）求解；不可用时退回 SciPy。
"""
from __future__ import annotations

import logging

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from model import Model

logger = logging.getLogger(__name__)
try:
    import pypardiso
except ImportError:          # pragma: no cover
    pypardiso = None


class System:
    def __init__(self, m: Model, dp: float):
        nz, ny, nx = m.dz.size, m.dy.size, m.dx.size
        self.m, self.dp = m, float(dp)
        self.Nm, self.nf = nz * ny * nx, m.frac_k.size
        N = self.Nm + self.nf
        idx = np.arange(self.Nm).reshape(nz, ny, nx)
        DX = np.broadcast_to(m.dx[None, None, :], (nz, ny, nx))
        DY = np.broadcast_to(m.dy[None, :, None], (nz, ny, nx))
        DZ = np.broadcast_to(m.dz[:, None, None], (nz, ny, nx))
        a, b, A, da, db, vert = [], [], [], [], [], []

        def add(ia, ib, area, la, lb, v):
            a.append(ia.ravel()); b.append(ib.ravel()); A.append(np.ravel(area))
            da.append(np.ravel(la)); db.append(np.ravel(lb)); vert.append(np.full(ia.size, v))

        add(idx[:, :, :-1], idx[:, :, 1:], DY[:, :, :-1] * DZ[:, :, :-1], DX[:, :, :-1] / 2, DX[:, :, 1:] / 2, 0)
        add(idx[:, :-1, :], idx[:, 1:, :], DX[:, :-1, :] * DZ[:, :-1, :], DY[:, :-1, :] / 2, DY[:, 1:, :] / 2, 0)
        add(idx[:-1], idx[1:], DX[:-1] * DY[:-1], DZ[:-1] / 2, DZ[1:] / 2, 1)
        lut = -np.ones((nz, nx), int)
        lut[m.frac_k, m.frac_i] = np.arange(self.nf)
        for (ka, ia), (kb, ib), kind in (((slice(None), slice(None, -1)), (slice(None), slice(1, None)), "x"),
                                         ((slice(None, -1), slice(None)), (slice(1, None), slice(None)), "z")):
            fa, fb = lut[ka, ia], lut[kb, ib]
            ok = (fa >= 0) & (fb >= 0)
            fa, fb = fa[ok], fb[ok]
            if kind == "x":
                area, la, lb = m.dz[m.frac_k[fa]], m.dx[m.frac_i[fa]] / 2, m.dx[m.frac_i[fb]] / 2
            else:
                area, la, lb = m.dx[m.frac_i[fa]], m.dz[m.frac_k[fa]] / 2, m.dz[m.frac_k[fb]] / 2
            add(self.Nm + fa, self.Nm + fb, area, la, lb, 2)
        fm = idx[m.frac_k, 0, m.frac_i]
        self.fm_slice = slice(sum(x.size for x in a), sum(x.size for x in a) + self.nf)
        add(self.Nm + np.arange(self.nf), fm, m.dx[m.frac_i] * m.dz[m.frac_k], np.zeros(self.nf),
            np.full(self.nf, m.dy[0] / 2), 3)
        self.a, self.b = np.concatenate(a), np.concatenate(b)
        self.A, self.da, self.db = np.concatenate(A), np.concatenate(da), np.concatenate(db)
        sizes = {self.a.size, self.b.size, self.A.size, self.da.size, self.db.size}
        if len(sizes) != 1:
            raise AssertionError(f"连接数组长度不一致：{sizes}")
        self.vert = np.concatenate(vert)
        self.fm_node = fm
        self.area_f = m.dx[m.frac_i] * m.dz[m.frac_k]
        self.store = np.concatenate([(m.S[:, None, :] * DX * DY * DZ).ravel(),
                                     self.area_f * m.fmap.w_pore_half * m.c_f])
        self.kh_flat = np.broadcast_to(m.kh[:, None, :], (nz, ny, nx)).ravel()
        self.kv_flat = np.broadcast_to(m.kv[:, None, :], (nz, ny, nx)).ravel()
        self.gxi_flat = np.broadcast_to(m.gxi[:, None, :], (nz, ny, nx)).ravel()

        fixed = np.zeros(N, bool)
        fixed[self.Nm + np.nonzero(m.perf)[0]] = True
        self.fixed, self.free = fixed, np.nonzero(~fixed)[0]
        self.uid = -np.ones(N, int)
        self.uid[self.free] = np.arange(self.free.size)
        fa, fb = fixed[self.a], fixed[self.b]
        self.ff = ~fa & ~fb
        self.fx_free = np.where(fa & ~fb, self.b, np.where(~fa & fb, self.a, -1))
        self.fx = self.fx_free >= 0
        n = self.free.size
        ua, ub = self.uid[self.a[self.ff]], self.uid[self.b[self.ff]]
        r = np.concatenate([np.minimum(ua, ub), np.arange(n)])
        c = np.concatenate([np.maximum(ua, ub), np.arange(n)])
        keys, self.inv = np.unique(r.astype(np.int64) * n + c, return_inverse=True)
        self.n_off = ua.size
        self.rows_u, self.cols_u = (keys // n).astype(np.int32), (keys % n).astype(np.int32)
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(self.rows_u, minlength=n))]).astype(np.int32)
        self.solver = pypardiso.PyPardisoSolver(mtype=2) if pypardiso is not None else None
        if self.solver is None:
            logger.warning("未安装 pypardiso，改用 SciPy 直接法（慢）")

    # ---- 系数 ----
    def coeffs(self, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回基质渗透率倍数 mult（Nm,）与缝面导流能力 C（nf,）。"""
        m = self.m
        if not m.coupling:
            return np.ones(self.Nm), m.fmap.C(m.sig0)
        mult = np.exp(-self.gxi_flat * D[:self.Nm]) if m.matrix_stress_dependence else np.ones(self.Nm)
        cond = m.fmap.C(m.sig0 + D[self.Nm:]) if m.fracture_stress_dependence else m.fmap.C(m.sig0)
        return mult, cond

    def trans(self, mult: np.ndarray, C: np.ndarray) -> np.ndarray:
        kh, kv = self.kh_flat * mult, self.kv_flat * mult
        node_h = np.concatenate([kh, 0.5 * C])
        node_v = np.concatenate([kv, 0.5 * C])
        ka = np.where(self.vert == 1, node_v[self.a], node_h[self.a])
        kb = np.where(self.vert == 1, node_v[self.b], node_h[self.b])
        return self.A / (self.m.mu * (self.da / ka + self.db / kb))

    # ---- 一次线性求解 ----
    def solve_linear(self, T: np.ndarray, D_old: np.ndarray, dt: float) -> tuple[np.ndarray, float]:
        """给定连接系数 T，解 (V·S/dt + L) D = V·S/dt·D_old + Dirichlet 项；返回完整 D 与相对残差。"""
        n = self.free.size
        sdt = self.store[self.free] / dt
        Tff, Tfx = T[self.ff], T[self.fx]
        ufx = self.uid[self.fx_free[self.fx]]
        diag = (sdt + np.bincount(self.uid[self.a[self.ff]], Tff, n) + np.bincount(self.uid[self.b[self.ff]], Tff, n)
                + np.bincount(ufx, Tfx, n))
        rhs = sdt * D_old[self.free] + np.bincount(ufx, Tfx * self.dp, n)
        data = np.bincount(self.inv, weights=np.concatenate([-Tff, diag]), minlength=self.rows_u.size)
        U = sp.csr_matrix((data, self.cols_u, self.indptr), shape=(n, n))
        Ud = U.diagonal()
        matvec = lambda v: U @ v + U.T @ v - Ud * v
        if self.solver is not None:
            self.solver.factorize(U)         # 显式分解：精化步 solve(U, r) 识别为同一矩阵，只做回代
            solve = lambda r: self.solver.solve(U, r)
        else:
            F = spla.factorized((U + U.T - sp.diags(Ud)).tocsc())
            solve = F
        x = solve(rhs)
        scale = max(np.abs(rhs).max(), 1e-300)
        rel = float(np.abs(matvec(x) - rhs).max() / scale)
        for _ in range(3):                   # 迭代精化：高导流缝使条件数变大，重用分解再解残差
            if rel < 1e-12:
                break
            x = x + solve(rhs - matvec(x))
            rel = float(np.abs(matvec(x) - rhs).max() / scale)
        if not np.all(np.isfinite(x)):
            raise FloatingPointError("线性求解得到非有限值")
        D = np.full(self.Nm + self.nf, self.dp)
        D[self.free] = x
        return D, rel

    def q_half(self, T: np.ndarray, D: np.ndarray) -> float:
        """流入射孔（Dirichlet）单元的半域地下流量 m³/s。"""
        return float(np.sum(T[self.fx] * (self.dp - D[self.fx_free[self.fx]])))

    def q_fm(self, T: np.ndarray, D: np.ndarray) -> np.ndarray:
        """各缝面单元从相邻基质得到的流量 m³/s（正值 = 基质→缝）。"""
        return T[self.fm_slice] * (D[self.Nm:] - D[self.fm_node])

    def coeff_change(self, D1: np.ndarray, D2: np.ndarray) -> float:
        """两组 D 下系数的最大 |Δln|（Picard 收敛判据）。"""
        if not self.m.coupling:
            return 0.0
        dm = float(np.max(np.abs(self.gxi_flat * (D2[:self.Nm] - D1[:self.Nm])))) if self.m.matrix_stress_dependence else 0.
        C1, C2 = self.coeffs(D1)[1], self.coeffs(D2)[1]
        return max(dm, float(np.max(np.abs(np.log(C2 / C1)))))

    def close(self) -> None:
        if self.solver is not None:
            self.solver.free_memory(everything=True)
