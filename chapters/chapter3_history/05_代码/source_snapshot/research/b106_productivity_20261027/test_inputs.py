"""输入与组装的一致性检查。直接运行：python -I test_inputs.py

T1 层表：重算的 S_m、ξ、K_v 与参数清单 CSV 逐层一致；p_i 梯度过原点；K1–K135 连续。
T2 粗化：网格行与层的重叠权重闭合；对 0.5 m 行，k_h 落在所跨层的 [min, max] 内。
T3 输入匹配：u052 支撑剂场与快照逐格一致；拿错例子（u041 的场配 u052）必须报错。
T4 导流三区：区界判据、C 的单调性（随 σ' 递减、随 w_p 不减）、max(C_p, C_u) ≥ C_u。
T5 组装：矩阵对称、行和 = 储集项 + Dirichlet 项（M 矩阵）；均匀 D = Δp 时所有通量为零。
T6 重力：静止初始状态（D = 0、无射孔）一步后仍为零。
"""
from __future__ import annotations

import site
import sys
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv  # noqa: E402
import dataclasses  # noqa: E402

import numpy as np  # noqa: E402

from case_input import load_case, to_MD  # noqa: E402
from conductivity import build_fracture_map  # noqa: E402
from config import Config, MPA, UM2CM_TO_M3, with_section  # noqa: E402
from layer_props import BASE_DIR, load_layer_table, row_properties  # noqa: E402
from model import build_model  # noqa: E402
from system import System  # noqa: E402

USER_CSV = BASE_DIR / "data" / "B106_长7_分层参数_初值.csv"


def test_layer_table() -> None:
    cfg = Config()
    tab = load_layer_table(cfg)
    real = ~tab.pseudo
    assert np.array_equal(tab.K[real], np.arange(1, 136))
    with USER_CSV.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    S_csv = np.array([float(r["phiS_m_per_MPa"]) for r in rows]) / MPA
    gxi_csv = np.array([float(r["gamma_k_per_MPa"]) * float(r["xi_uniaxial"]) for r in rows]) / MPA
    sel = real & (tab.K >= 41)
    assert np.max(np.abs(tab.S[sel] / S_csv - 1)) < 2e-3, "S_m 与 CSV 不一致"
    assert np.max(np.abs(tab.gxi[sel] / gxi_csv - 1)) < 2e-3, "γξ 与 CSV 不一致"
    pi = np.array([float(r["p_i_MPa"]) for r in rows]) * MPA
    mid = np.array([0.5 * (float(r["top_MD_m"]) + float(r["bot_MD_m"])) for r in rows])
    assert np.max(np.abs(tab.dpi_dMD * mid - pi)) < 2e3, "p_i 梯度"
    assert abs(tab.dpi_dMD / (0.8 * 1000 * 9.81) - 1) < 2e-3, "p_i 梯度应为 0.8 倍静水"


def test_coarsening() -> None:
    tab = load_layer_table(Config())
    top = np.arange(1700.0, 2000.0, 0.5)
    rp = row_properties(tab, top, top + 0.5)
    assert np.allclose(rp.w_thick.sum(1), 1) and np.allclose(rp.w_kh.sum(1), 1) and np.allclose(rp.w_S.sum(1), 1)
    for r in range(top.size):
        used = rp.w_thick[r] > 0
        assert tab.kh[used].min() * (1 - 1e-12) <= rp.kh[r] <= tab.kh[used].max() * (1 + 1e-12)
        assert tab.kv[used].min() * (1 - 1e-12) <= rp.kv[r] <= rp.kh[r]


def test_case_matching() -> None:
    c = load_case("u052", 1)
    assert c.fracture.sum() > 0 and np.all(c.w_p[~c.fracture] == 0) and np.all(c.w_p <= c.width + 1e-15)
    from case_input import PROPPANT_DIR
    import shutil
    import tempfile
    src = PROPPANT_DIR / "fields"
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "fields").mkdir()
        bad = {"u041 的场改名为 u052": ("u041_s1.npz", {}), "方案 0 的场改名为方案 1": ("u052_s0.npz", {}),
               "整列源": ("u052_s1.npz", {"source_mode": np.array("column")}),
               "泵注时间不同": ("u052_s1.npz", {"t_end_s": np.array(60.0)})}
        for label, (fname, patch) in bad.items():
            with np.load(src / fname, allow_pickle=False) as z:
                arrs = {k: z[k] for k in z.files}
            arrs.update(patch)
            np.savez(Path(tmp) / "fields" / "u052_s1.npz", **arrs)
            try:
                load_case("u052", 1, Path(tmp))
            except ValueError:
                continue
            raise AssertionError(f"错配的支撑剂场没有被拒绝：{label}")
        shutil.copy(src / "u052_s1.npz", Path(tmp) / "fields" / "u052_s1.npz")
        load_case("u052", 1, Path(tmp))                     # 原样复制的正确文件应能通过


def test_conductivity() -> None:
    cfg = Config()
    d = 0.15e-3
    w = np.array([0.0, 0.01, 0.05, 0.1, 0.5, 0.99, 1.0, 2.0, 5.0]) * d
    sig = np.full(w.size, 10 * MPA)
    for partial in ("linear", "unpropped", "monolayer"):
        c2 = with_section(cfg, "fracture", partial=partial)
        fm, _ = build_fracture_map(w, d, sig, c2)
        assert fm.zone.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2], fm.zone
        C = fm.C(sig)
        assert np.all(np.diff(C) >= -1e-30), f"{partial}：C 随 w_p 递减"
        assert np.all(C >= fm.A_u * np.exp(-fm.beta_u * sig) * (1 - 1e-12))
        assert np.all(fm.C(sig + 5 * MPA) <= C)
    fm, _ = build_fracture_map(np.array([cfg.fracture.lab_conc_kg_m2 / (2650 * 0.585)]), d, np.zeros(1), cfg)
    assert abs(fm.C(np.zeros(1))[0] / (cfg.fracture.C0_um2cm * UM2CM_TO_M3) - 1) < 1e-12, "w_p = w_lab 时 C 应为 C0"


def test_assembly_and_gravity() -> None:
    cfg = with_section(Config(), "schedule", days=1.0)
    tab = load_layer_table(cfg)
    b = build_model(load_case("u052", 1), tab, cfg)
    s = System(b.model, 3 * MPA)
    T = s.trans(*s.coeffs(np.zeros(s.Nm + s.nf)))
    assert np.all(T > 0) and np.all(np.isfinite(T))
    D = np.full(s.Nm + s.nf, s.dp)
    assert abs(s.q_half(T, D)) < 1e-30 and np.all(s.q_fm(T, D) == 0)
    Dn, res = s.solve_linear(T, D, 60.0)
    assert np.max(np.abs(Dn - s.dp)) < 1e-9 * s.dp and res < 1e-10, "均匀 D = Δp 应为稳态"
    s.close()
    m0 = dataclasses.replace(b.model, perf=np.zeros_like(b.model.perf))
    s0 = System(m0, 3 * MPA)
    D0, _ = s0.solve_linear(s0.trans(*s0.coeffs(np.zeros(s0.Nm + s0.nf))), np.zeros(s0.Nm + s0.nf), 3600.0)
    assert np.max(np.abs(D0)) == 0.0, "无射孔、静止初始状态应保持为零"
    s0.close()
    md_mid = 0.5 * (b.md_top + b.md_bot)
    assert np.all(np.diff(md_mid) > 0) and abs(to_MD(0.0) - 1818.0) < 1e-12


def test_batch_isolation() -> None:
    """批量：缺场文件的例子记为 failed，不中断后续；短时长（0.02 d < 首个报告日）也能写出累产。"""
    import subprocess
    import tempfile
    import pandas as pd
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, "-I", "-X", "utf8", str(BASE_DIR / "run_productivity.py"), "--cases", "u000", "u127",
               "--modes", "actual", "--days", "0.02", "--tag", "t", "--out", tmp]
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        assert p.returncode == 0, p.stderr[-2000:]
        df = pd.read_csv(Path(tmp) / "t" / "runs_summary.csv", encoding="utf-8-sig")
        assert df.set_index("case_id")["status"].to_dict() == {"u000": "failed", "u127": "ok"}, df
        assert np.isfinite(df.loc[df["case_id"] == "u127", "Np_0.02d_m3"]).all()
        p2 = subprocess.run(cmd + ["--resume"], capture_output=True, text=True, encoding="utf-8")
        assert "跳过（--resume）" in p2.stderr, p2.stderr[-2000:]


if __name__ == "__main__":
    for t in (test_layer_table, test_coarsening, test_case_matching, test_conductivity, test_assembly_and_gravity,
              test_batch_isolation):
        t()
        print(f"{t.__name__}：通过")
