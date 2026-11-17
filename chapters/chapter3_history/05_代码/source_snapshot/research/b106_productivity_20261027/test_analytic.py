"""解析解验证（构思稿第 6 节）。直接运行：python -I test_analytic.py

V1  一维平板：缝面 Dirichlet（D = Δp），法向用产品默认 y 网格，外端不渗透 → 本征级数精确解。
    V1a 单缝面单元；V1b 21×5 缝面、只射孔中心格、C 很大（检验缝内传导与缝—基质交换）。
    默认时间步检查累产，细时间步检查瞬时产量（区分时间离散误差与空间格式）。
V2  无限长有限导流缝的双线性流：q_half = 2hΔD√(C_h k)/μ·(ηt)^{-1/4}/Γ(3/4)，C_h = C/2；
    在 ℓ_f = √(C_h/k)(ηt)^{1/4} ≫ √(ηt) 且 ℓ_f ≪ x_f 的窗口内比较幅值与 −1/4 斜率。
V3  （无缝射孔井的 Peaceman 井指数）不适用：本模型井只经射孔缝面单元出油，基质不与井直接相连。
V5① 定压一维固结：伪耦合下控制方程就是以 S_m 为储集系数的扩散方程，与 V1 相同；S_m 的数值在
    test_inputs.py 中与参数清单 CSV 逐层核对。
"""
from __future__ import annotations

import site
import sys
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.path.insert(0, str(Path(__file__).resolve().parent))

import math  # noqa: E402

import numpy as np  # noqa: E402

from conductivity import constant_map  # noqa: E402
from config import Grid, Schedule  # noqa: E402
from model import Model, geometric  # noqa: E402
from simulate import simulate  # noqa: E402
from system import System  # noqa: E402

K_SAND, S_SAND, MU = 0.55 * 9.869233e-16, 1.97e-10, 1.35e-3   # 砂质层代表值
DP = 3e6


def slab(k, S, mu, L, A, dp, t):
    """平板 [0, L]，y=0 处 D=dp、y=L 不渗透：返回 (q, V)。"""
    eta = k / (mu * S)
    lam = (np.arange(20000) + 0.5) * np.pi / L          # t ≥ 1 s 时第 20000 项 e^{-λ²ηt} < 1e-30
    e = np.exp(-np.outer(np.atleast_1d(t), lam ** 2) * eta)
    q = 2 * k * A * dp / (mu * L) * e.sum(1)
    V = A * L * S * dp - 2 * k * A * dp / (mu * L * eta) * (e / lam ** 2).sum(1)
    return q, V


def model(dx, dy, dz, k, S, frac_mask, perf_mask, C, mu=MU):
    nz, nx = dz.size, dx.size
    fk, fi = np.nonzero(frac_mask)
    full = lambda v: np.full((nz, nx), v)
    return Model(dx, dy, dz, full(k), full(k), full(S), full(0.0), fk, fi, constant_map(fk.size, C),
                 np.full(fk.size, 1e7), perf_mask[fk, fi], mu, 1.5e-9, coupling=False)


def test_v1() -> dict:
    g = Grid()
    dy = geometric(g.dy1_m, g.ry, 250.0)                # 与产品网格相同：首层 0.05 m、公比 1.6、约 250 m
    L = float(dy.sum())
    out = {}
    for name, nx, nz, C in (("V1a", 1, 1, 1e-10), ("V1b", 21, 5, 1e-8)):
        dx, dz = np.ones(nx), np.full(nz, 0.5)
        frac = np.ones((nz, nx), bool)
        perf = np.zeros((nz, nx), bool)
        perf[nz // 2, nx // 2] = True
        A = float(dx.sum() * dz.sum())
        for sname, sch in (("default", Schedule(days=30)),
                           ("fine", Schedule(days=30, dt0_s=1.0, dt_growth=1.05, dt_max_s=3600.0))):
            s = System(model(dx, dy, dz, K_SAND, S_SAND, frac, perf, C), DP)
            r = simulate(s, sch)
            q_a, V_a = slab(K_SAND, S_SAND, MU, L, A, DP, r.t)
            m = r.t >= 3600
            eV, eq = np.abs(r.V_half / V_a - 1)[m].max(), np.abs(r.q_half / q_a - 1)[m].max()
            out[f"{name}_{sname}"] = {"V_err": float(eV), "q_err": float(eq), "mass_err": r.mass_err,
                                      "steps": int(r.t.size), "V30d_over_Vinf": float(V_a[-1] / (A * L * S_SAND * DP))}
            s.close()
        # 默认步长：累产 < 1.5%、产量 < 2.5%；细步长只剩 y 向几何网格误差：两者 < 1%
        assert out[f"{name}_default"]["V_err"] < 0.015 and out[f"{name}_default"]["q_err"] < 0.025, out
        assert out[f"{name}_fine"]["q_err"] < 0.01 and out[f"{name}_fine"]["V_err"] < 0.01, out
        # 守恒恒等式的舍入下限：高导流缝里 Dirichlet 通量项比储集项大约 1e7 倍，残差 1e-12·|rhs|
        # 累积后约 1e-7（V1b）；V1a 无缝内传导，应到 1e-12 量级
        assert out[f"{name}_default"]["mass_err"] < (1e-10 if name == "V1a" else 1e-6), out
    return out


def test_v2() -> dict:
    k, S, mu, C, h, xf = 1e-17, 1e-9, 1e-3, 1e-13, 1.0, 400
    eta, Ch = k / (mu * S), C / 2
    dx, dz = np.ones(2 * xf + 1), np.array([h])
    dy = geometric(0.005, 1.4, 30.0)
    frac = np.ones((1, dx.size), bool)
    perf = np.zeros_like(frac)
    perf[0, xf] = True
    s = System(model(dx, dy, dz, k, S, frac, perf, C, mu), DP)
    r = simulate(s, Schedule(days=1e6 / 86400, report_days=(1e3 / 86400, 1e4 / 86400, 1e5 / 86400),
                             dt0_s=0.5, dt_growth=1.05, dt_max_s=2e4))
    s.close()
    q_a = 2 * h * DP * math.sqrt(Ch * k) / mu * (eta * r.t) ** -0.25 / math.gamma(0.75)
    m = (r.t >= 3e3) & (r.t <= 1e6)
    err = float(np.abs(r.q_half / q_a - 1)[m].max())
    slope = float(np.polyfit(np.log(r.t[m]), np.log(r.q_half[m]), 1)[0])
    lf = math.sqrt(Ch / k) * (eta * np.array([3e3, 1e6])) ** 0.25
    out = {"q_err": err, "slope": slope, "l_f_m": lf.tolist(), "sqrt_eta_t_m": np.sqrt(eta * np.array([3e3, 1e6])).tolist(),
           "mass_err": r.mass_err}
    assert err < 0.03 and abs(slope + 0.25) < 0.01 and r.mass_err < 1e-6, out
    return out


if __name__ == "__main__":
    import json
    print("V1 一维平板：", json.dumps(test_v1(), indent=1))
    print("V2 双线性流：", json.dumps(test_v2(), indent=1))
    print("解析解验证：通过")
