"""步骤3：地质甜点的产能刻画——标准缝扫描。

在每个深度 u_c 放一条几何、导流都相同的标准矩形缝（缝长 L_ref、缝高 h_ref、足迹内导流 C→∞），
用你的三维产能模型（model.py / system.py / simulate.py，参数与批次相同）算 30 d 累产 N_G(u_c)。
各深度之间只有储层（φ、k、S_o、h、k_v/k_h 及层间窜流）不同，缝形与导流的差异被扣除，
因此 g(u) = N_G/A_ref 就是“单位缝面积的地质供液能力”，作为产能意义上的地质甜点剖面。

用法（在装有 pypardiso 的环境中运行；每个深度约 2–5 min）
  python s3_geo_reference_scan.py --layer-table data/layer_table_G1.csv --tag G1_h2_L30
  python s3_geo_reference_scan.py --layer-table data/layer_table_G1.csv --h-ref 1 --tag G1_h1_L30 --step 4
  python s3_geo_reference_scan.py ... --resume          # 中断后续跑
  python s3_geo_reference_scan.py ... --dry-run         # 只组装模型、不推进时间（检查输入）

输出  <GEO_DIR>/geo_profile.csv（每深度一行）与 <GEO_DIR>/layers/u+020.0.csv（逐层入流）
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

import dss_common as c

sys.path.insert(0, str(c.PROD_CODE))
import diagnostics as dg  # noqa: E402
from case_input import CaseInput  # noqa: E402
from config import Config, MPA, with_section  # noqa: E402
from layer_props import load_layer_table  # noqa: E402
from model import build_model  # noqa: E402
from simulate import simulate  # noqa: E402
from system import System  # noqa: E402

logger = logging.getLogger("geo_scan")
HX, HU = 1.0, 0.5                       # 与 PL3D 网格相同


def stress_sampler():
    """PL3D 输入应力场 σ_h(x, MD)（Pa），只用于导流的闭合应力；infinite 模式下不影响结果。"""
    with np.load(c.HET) as z:
        md, x, S = z["approximate_MD_m"], z["x_m"], z["stress_total_Pa"]
    f = RegularGridInterpolator((md, x), S, bounds_error=False, fill_value=None)
    return lambda MD, X: f(np.column_stack([np.ravel(MD), np.ravel(X)])).reshape(np.shape(MD))


def reference_case(u_c: float, h_ref: float, L_ref: float, sig) -> CaseInput:
    """缝高 h_ref、缝长 L_ref 恰为整数个 PL3D 单元，并以 (0, u_c) 为中心；偶数个单元时网格错开半格。"""
    nu, nx = int(round(h_ref / HU)), int(round(L_ref / HX))
    x = np.arange(-60.0, 60.0 + HX / 4, HX) + (0.5 * HX if nx % 2 == 0 else 0.0)
    u = np.arange(u_c - 20.0, u_c + 20.0 + HU / 4, HU) + (0.5 * HU if nu % 2 == 0 else 0.0)
    X, U = np.meshgrid(x, u)
    frac = (np.abs(X) <= (nx - 1) * HX / 2 + 1e-9) & (np.abs(U - u_c) <= (nu - 1) * HU / 2 + 1e-9)
    width = np.where(frac, 1e-3, 0.0)
    d_p = 1.5e-4
    return CaseInput(case_id=f"ref{u_c:+06.1f}", scheme_index=-1, scheme_name="标准缝（足迹内无限导流）",
                     d_p_m=d_p, phi_inj=0.0, x=x, u=u, width=width, fracture=frac,
                     w_p=np.where(frac, 2 * d_p, 0.0), sigma_h=sig(c.to_MD(U), X), source_x=0.0,
                     source_u=float(u_c), snapshot_sha256="reference",
                     proppant_file="reference", proppant_sha256="reference")


def default_depths(step: int) -> list[float]:
    inner = list(np.arange(0, 134, step, dtype=float))
    outer = list(np.arange(-24, 0, 2 * step, dtype=float)) + list(np.arange(135, 158, 2 * step, dtype=float))
    return sorted(set(inner + outer))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer-table", type=Path, required=True)
    ap.add_argument("--h-ref", type=float, default=2.0)
    ap.add_argument("--L-ref", type=float, default=30.0)
    ap.add_argument("--depths", type=float, nargs="*", default=None, help="u_c 列表（m）；默认 −24…157")
    ap.add_argument("--step", type=int, default=1, help="长7段内的扫描间距（m）")
    ap.add_argument("--days", type=float, default=None)
    ap.add_argument("--mode", default="infinite", choices=["infinite", "actual"])
    ap.add_argument("--tag", default="G1_h2_L30")
    ap.add_argument("--out", type=Path, default=c.PROD_CODE / "outputs")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = dataclasses.replace(Config(), mode=args.mode)
    if args.days:
        cfg = with_section(cfg, "schedule", days=args.days)
    tab = load_layer_table(cfg, args.layer_table)
    out = args.out / f"geo_ref_{args.tag}"
    (out / "layers").mkdir(parents=True, exist_ok=True)
    prof_csv = out / "geo_profile.csv"
    rows = pd.read_csv(prof_csv, encoding="utf-8-sig").to_dict("records") if args.resume and prof_csv.exists() else []
    done = {round(r["u_c_m"], 3) for r in rows if r.get("status") == "ok"}
    sig = stress_sampler()
    A_ref = None
    for u_c in (args.depths or default_depths(args.step)):
        if round(u_c, 3) in done:
            continue
        case = reference_case(u_c, args.h_ref, args.L_ref, sig)
        A_ref = float(case.fracture.sum() * HX * HU)
        try:
            b = build_model(case, tab, cfg)
            if args.dry_run:
                g = b.meta["grid"]
                logger.info("u_c=%.1f：网格 %d×%d×%d，缝面 %d 格（%.0f m²），射孔 %d 格，MD %.2f",
                            u_c, g["nx"], g["ny"], g["nz"], g["n_frac"], A_ref, b.meta["perf"]["cells"],
                            b.meta["perf"]["MD_m"])
                continue
            s = System(b.model, cfg.schedule.dp_MPa * MPA)
            t0 = time.time()
            try:
                res = simulate(s, cfg.schedule)
            finally:
                s.close()
            ts, rep = dg.production(res, cfg)
            lay, by, checks = dg.layers(b, s, res, tab, cfg)
            lay.to_csv(out / "layers" / f"u{u_c:+06.1f}.csv", index=False, encoding="utf-8-sig")
            row = {"u_c_m": u_c, "MD_m": float(c.to_MD(u_c)), "status": "ok", "A_ref_m2": A_ref,
                   **{f"NG_{k}_m3": v["Np_sc_m3"] for k, v in rep.items()},
                   "boundary_D_over_dp": checks["boundary_D_over_dp"], "mass_err": res.mass_err,
                   "runtime_s": time.time() - t0, "warnings": " | ".join(b.warnings)}
            last = list(rep)[-1]                        # 末报告时刻（默认 30d）
            row.update(t_end=last, NG_end_m3=rep[last]["Np_sc_m3"], g_end_m3_per_m2=rep[last]["Np_sc_m3"] / A_ref)
        except Exception as e:                          # 单个深度失败不中断扫描
            logger.exception("u_c=%.1f 失败", u_c)
            row = {"u_c_m": u_c, "MD_m": float(c.to_MD(u_c)), "status": "failed", "error": f"{type(e).__name__}: {e}"}
        rows.append(row)
        pd.DataFrame(rows).sort_values("u_c_m").to_csv(prof_csv, index=False, encoding="utf-8-sig")
        logger.info("u_c=%.1f：%s", u_c, row.get("g_end_m3_per_m2", row.get("error")))
    meta = {"layer_table": str(args.layer_table), "h_ref_m": args.h_ref, "L_ref_m": args.L_ref, "mode": args.mode,
            "A_ref_m2": A_ref, "config": dataclasses.asdict(cfg)}
    (out / "scan_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
