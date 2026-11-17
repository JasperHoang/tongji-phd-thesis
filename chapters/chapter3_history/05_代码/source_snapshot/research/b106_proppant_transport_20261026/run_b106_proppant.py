"""B106 长7 90 s 裂缝面上的支撑剂运移小型模拟。

方法沿用盘54-28包（vendor/proppant_transport_core.py，原样复制，未改动）：
冻结缝宽两步法（Dontsov & Peirce 2015）——冻结 w 上解润滑方程得浆体流场，
再显式有限体积推进支撑剂浓度（对流＋受阻沉降＋桥堵截留＋最大堆积封顶）。
本脚本做几何适配：把 B106 PL3D 90 s 快照（整格平均开度、活动格、注入点）
包装成该求解器需要的 solver 接口，注入条件取自 PL3D 原配置。

注入源：包把液体与支撑剂注入注入列的全部活动格；B106 的注入列贯穿 17–42 m 缝高，
会在缝面中部造出人为高浓度竖条。默认改用 local_source_transport.LocalSourceTransport，
源区为射孔周围半径 R＝2 m（PL3D 初始种子缝半径）内的活动格；--source column 复现包的整列源。

运行：python run_b106_proppant.py                         # 6例 × 3方案，R=2 m 局部源
     python run_b106_proppant.py --radius 3 --out outputs/sensitivity/R3
     python run_b106_proppant.py --source column --out <dir>   # 包原整列源
输出：<out>/summary.csv、summary.json、fields/<case>_s<scheme>.npz
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "vendor"))
from proppant_transport_core import PHI_M, ProppantSpec, blocking_function  # noqa: E402
from local_source_transport import LocalSourceTransport  # noqa: E402

logger = logging.getLogger(__name__)

PROJECT = BASE_DIR.parents[1]
REGISTRY = PROJECT / "research/b106_depth_sweep_134_20261011/sources_registry_134.json"
MD_ORIGIN_M, MD_SCALE = 1818.0, 143.38 / 143.31

# PL3D 注入条件（cases/*/raw/config.json）：排量、黏度、泵注时长与生成该缝形的模拟一致。
Q0_M3_S = 0.02
MU_PA_S = 0.03
T_END_S = 90.0
RHO_F = 1000.0          # 清水基携砂液
N_INJECT_COLS = 3       # 仅 --source column 使用：包文档建议3列（单列造成填砂条带与提前脱砂）
SOURCE_RADIUS_M = 2.0   # 局部源半径：PL3D initial_radius_m（6例 config.json 均为2.0 m）

CASES = (("u020", "倒T型"), ("u041", "正T型"), ("u043", "正工字型"),
         ("u052", "长条形"), ("u062", "倒工字型"), ("u127", "椭圆形"))


def schemes() -> list[ProppantSpec]:
    """窄缝方案。粒径按桥堵门限选：w≥4d 自由通过、w<3d 颗粒不可动。

    70/140（d=0.15 mm）自由通过门限0.6 mm；40/70（d=0.30 mm）为盘54-28包的参照粒径，门限1.2 mm。
    φ_inj：0.03为包默认值，0.06约相当于砂比10%（视密度1.6 g/cm³计）。
    """
    return [
        ProppantSpec("70/140 φ=0.03", 0.15e-3, 2650.0, RHO_F, 0.03, cmap="YlOrBr",
                     tag="石英砂70/140，包默认浓度"),
        ProppantSpec("70/140 φ=0.06", 0.15e-3, 2650.0, RHO_F, 0.06, cmap="YlOrBr",
                     tag="石英砂70/140，浓度加倍"),
        ProppantSpec("40/70 φ=0.03", 0.30e-3, 2650.0, RHO_F, 0.03, cmap="YlOrBr",
                     tag="石英砂40/70，盘54-28参照粒径"),
    ]


def to_MD(u):
    return MD_ORIGIN_M + np.asarray(u, dtype=float) * MD_SCALE


@dataclass
class B106Grid:
    """ProppantTransport 需要的 solver 接口：x、z 等距，z 向下增大（沉降为+z）。"""
    case_id: str
    x: np.ndarray
    z: np.ndarray              # 相对深度 u（m），行号增大即变深
    width: np.ndarray          # 整格平均开度（m），非活动格为0
    fracture: np.ndarray       # 活动格
    front: np.ndarray
    source_x: float
    source_u: float
    snapshot_sha256: str
    mu: float = MU_PA_S
    Q0: float = Q0_M3_S

    @property
    def nx(self) -> int:
        return self.x.size

    @property
    def nz(self) -> int:
        return self.z.size

    @property
    def injection_x_idx(self) -> int:
        return int(np.argmin(np.abs(self.x - self.source_x)))

    @property
    def frac_center_z(self) -> float:
        return self.source_u

    @property
    def z_real_grid(self) -> np.ndarray:
        return to_MD(self.z)

    def _relative_to_real_z(self, u: float) -> float:
        return float(to_MD(u))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_grid(case: dict) -> B106Grid:
    path = Path(case["current_analysis"]["source_snapshot"])
    digest = sha256(path)
    if digest != case["current_analysis"]["source_snapshot_sha256"]:
        raise ValueError(f"{case['case_id']} 快照SHA256与登记不符：{path}")
    with np.load(path, allow_pickle=False) as z:
        nx, ny = int(z["nx"]), int(z["ny"])
        x = z["x_m"].reshape(ny, nx)
        u = z["depth_m"].reshape(ny, nx)
        order = np.argsort(u[:, 0])
        active = z["active"].reshape(ny, nx)[order]
        width = np.where(active, z["aperture_m"].reshape(ny, nx)[order], 0.0)
        grid = B106Grid(case["case_id"], x[0].copy(), u[order, 0].copy(), width, active,
                        z["front_segments_m"].copy(), float(z["source_actual_x_m"]),
                        float(z["source_actual_depth_m"]), digest)
    for name, axis in (("x", grid.x), ("u", grid.z)):
        step = np.diff(axis)
        if not np.allclose(step, step[0]) or step[0] <= 0:
            raise ValueError(f"{case['case_id']} 的{name}轴不是递增等距网格。")
    if not np.allclose(x, grid.x[None, :]) or not np.allclose(u[order], grid.z[:, None]):
        raise ValueError(f"{case['case_id']} 不是正交规则网格。")
    if not grid.fracture[:, grid.injection_x_idx].any():
        raise ValueError(f"{case['case_id']} 注入列没有活动格。")
    return grid


def metrics(grid: B106Grid, spec: ProppantSpec, out: dict, runtime_s: float,
            pt: LocalSourceTransport) -> dict:
    """在包自带诊断之外补充窄缝相关量：桥堵面积、截留比例、可达范围、面密度，以及源区信息。"""
    dx, dz = float(grid.x[1] - grid.x[0]), float(grid.z[1] - grid.z[0])
    cell = dx * dz
    frac = grid.fracture & (grid.width > 1e-5)   # 与求解器 w_min 一致
    phib, w = out["phib"], grid.width
    vol = phib * PHI_M * w * cell                 # 每格固相体积 m³
    B = blocking_function(w, spec.a)
    total = float(vol[frac].sum())
    present = frac & (phib * PHI_M > 1e-4)
    propped = out["propped"]
    xs = grid.x[None, :].repeat(grid.nz, 0)
    reach = float(np.abs(xs[present]).max()) if present.any() else 0.0
    prop_cols = np.nonzero(propped.any(axis=0))[0]
    err = abs(out["v_inj"] - (out["v_in_frac"] + out["v_reject"])) / max(out["v_inj"], 1e-30)
    frac_area = float(frac.sum() * cell)
    prop_area = float(propped.sum() * cell)
    return {
        "case_id": grid.case_id, "scheme": spec.name, "d_p_mm": spec.d_p * 1e3,
        "injection_u_m": grid.source_u, "injection_MD_m": float(to_MD(grid.source_u)),
        "phi_inj": spec.phi_inj, "rho_p": spec.rho_p, "Q0_m3_s": grid.Q0, "mu_Pa_s": grid.mu,
        "t_end_s": T_END_S, "n_inject_cols": N_INJECT_COLS,
        "v_set_cm_s": spec.stokes_velocity(grid.mu) * 100.0,
        "settle_distance_m": spec.stokes_velocity(grid.mu) * T_END_S,
        "w_block_mm": 3 * spec.d_p * 1e3, "w_free_mm": spec.bridging_width() * 1e3,
        "frac_area_m2": frac_area,
        "area_free": float((B[frac] >= 1.0).mean()), "area_blocked": float((B[frac] <= 0.0).mean()),
        "proppant_injected_m3": out["v_inj"], "proppant_injected_kg": out["v_inj"] * spec.rho_p,
        "proppant_in_fracture_m3": out["v_in_frac"], "proppant_rejected_m3": out["v_reject"],
        "mass_balance_rel_err": err, "retention": out["retention"],
        "t_screenout_s": out["t_screenout"],
        "share_in_partly_blocked_cells": float(vol[frac & (B < 1.0)].sum() / total) if total else np.nan,
        "share_in_fully_blocked_cells": float(vol[frac & (B <= 0.0)].sum() / total) if total else np.nan,
        "reach_area_ratio": float(present.sum() / frac.sum()),
        "reach_max_abs_x_m": reach,
        "coverage": out["coverage"], "packed_area_ratio": out["packed_area_ratio"],
        "propped_area_m2": prop_area,
        "propped_length_m": float((prop_cols.max() - prop_cols.min() + 1) * dx) if prop_cols.size else 0.0,
        "propped_height_max_m": out["propped_height_max"],
        "upward_ratio": out["upward_ratio"], "z_centroid_MD_m": out["z_centroid"],
        "conc_max": out["conc_max"],
        "areal_conc_propped_kg_m2": (float(vol[propped].sum() * spec.rho_p / prop_area)
                                     if prop_area else 0.0),
        "dt_s": out["dt"], "nstep": out["nstep"], "runtime_s": runtime_s,
        "source": pt.source, "source_radius_m": pt.radius_m if pt.source == "radius" else np.nan,
        "source_cells": int(pt.source_mask.sum()),
        "source_w_min_mm": float(w[pt.source_mask].min() * 1e3),
        "source_w_max_mm": float(w[pt.source_mask].max() * 1e3),
        "source_cells_immobile": float((w[pt.source_mask] < 3 * spec.d_p).mean()),
        "snapshot_sha256": grid.snapshot_sha256,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="*", default=[c for c, _ in CASES], help="例号；all = 登记表全部 134 例")
    parser.add_argument("--schemes", nargs="*", type=int, default=None, help="方案序号，默认全部")
    parser.add_argument("--out", type=Path, default=BASE_DIR / "outputs")
    parser.add_argument("--source", choices=("radius", "column"), default="radius",
                        help="radius：射孔周围局部源（默认）；column：包原整列源")
    parser.add_argument("--radius", type=float, default=SOURCE_RADIUS_M, help="局部源半径 m，默认2")
    args = parser.parse_args()
    if args.radius <= 0:
        parser.error("--radius 必须为正数。")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    registry = {c["case_id"]: c for c in json.loads(REGISTRY.read_text(encoding="utf-8"))["cases"]}
    names = dict(CASES)
    specs = schemes()
    chosen = [specs[i] for i in args.schemes] if args.schemes is not None else specs
    (args.out / "fields").mkdir(parents=True, exist_ok=True)
    rows = []
    cases = sorted(registry) if args.cases == ["all"] else args.cases
    unknown = [c for c in cases if c not in registry]
    if unknown:
        parser.error(f"登记表中没有：{unknown}")
    for cid in cases:
        grid = load_grid(registry[cid])
        for k, spec in enumerate(chosen):
            t0 = time.perf_counter()
            pt = LocalSourceTransport(grid, {"width": grid.width, "fracture": grid.fracture}, spec,
                                      source=args.source, radius_m=args.radius,
                                      n_inject_cols=N_INJECT_COLS)
            out = pt.run(t_end=T_END_S, verbose=False)
            row = metrics(grid, spec, out, time.perf_counter() - t0, pt)
            row["shape"] = names.get(cid, "")
            if row["mass_balance_rel_err"] >= 1e-9:
                raise AssertionError(f"{cid} {spec.name} 质量不守恒：{row['mass_balance_rel_err']:.2e}")
            tag = specs.index(spec)
            np.savez_compressed(args.out / "fields" / f"{cid}_s{tag}.npz",
                                phib=out["phib"], packed=out["packed"], propped=out["propped"],
                                width_m=grid.width, fracture=grid.fracture, x_m=grid.x, u_m=grid.z,
                                pressure_pa=out["pressure"], us=out["us"], uz=out["uz"],
                                active=pt.act, B=out["B"], front_segments_m=grid.front,
                                source_x_m=grid.source_x, source_u_m=grid.source_u,
                                inject_cols=np.array(pt.inj_cols) + pt.j0,
                                source_mask=pt.source_mask, source_radius_m=args.radius,
                                source_mode=args.source,
                                # 自描述元数据：下游产能模型据此取粒径与方案，不再按行序匹配 summary
                                case_id=cid, scheme_index=tag, scheme_name=spec.name,
                                d_p_m=spec.d_p, phi_inj=spec.phi_inj, rho_p=spec.rho_p,
                                snapshot_sha256=grid.snapshot_sha256, t_end_s=T_END_S)
            rows.append(row)
            logger.info("%s %-8s %-14s 入缝 %.4f m³（%.0f kg）覆盖 %.1f%% 可达 %.1f%% 截留(B<1) %.1f%% "
                        "脱砂 %s  %.1f s", cid, row["shape"], spec.name, row["proppant_in_fracture_m3"],
                        row["proppant_injected_kg"], 100 * row["coverage"], 100 * row["reach_area_ratio"],
                        100 * row["share_in_partly_blocked_cells"],
                        "无" if np.isnan(row["t_screenout_s"]) else f"{row['t_screenout_s']:.0f} s",
                        row["runtime_s"])
    with (args.out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    vendor = BASE_DIR / "vendor/proppant_transport_core.py"
    (args.out / "summary.json").write_text(json.dumps({
        "method": "Pan54-28 frozen-width two-step proppant transport (vendor copy, unmodified); "
                  "source location replaced by local_source_transport.LocalSourceTransport",
        "vendor_sha256": sha256(vendor), "script_sha256": sha256(Path(__file__)),
        "local_source_sha256": sha256(BASE_DIR / "local_source_transport.py"),
        "source": args.source, "source_radius_m": args.radius,
        "Q0_m3_s": Q0_M3_S, "mu_Pa_s": MU_PA_S, "t_end_s": T_END_S, "rho_f": RHO_F,
        "n_inject_cols": N_INJECT_COLS, "rows": rows,
    }, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    logger.info("完成 %d 组：%s", len(rows), args.out.resolve())


if __name__ == "__main__":
    main()
