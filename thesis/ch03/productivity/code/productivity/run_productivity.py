"""B106 单缝小型压裂试油产能模拟（三维 TPFA 半域、伪耦合）。

运行（-I 隔离模式；脚本自行加入用户 site-packages 与本目录）：
  python -I run_productivity.py                                   # 6 例 × 方案1 × {actual, infinite}，30 天
  python -I run_productivity.py --cases u052 --modes actual --days 7
  python -I run_productivity.py --set fracture.Cu0_um2cm=0.03 --set schedule.dp_MPa=2 --tag Cu_hi
  python -I run_productivity.py --proppant-dir <支撑剂运移输出目录>   # 批量时指向自己的运移结果
输出：outputs/<tag>/<case>_s<k>_<mode>[_const]/{summary.json, timeseries.csv, layers.csv, by_class.csv,
      fields.npz, run.log}，以及 outputs/<tag>/runs_summary.csv（含 η_C = N_p(actual)/N_p(infinite)）。
"""
from __future__ import annotations

import site
import sys
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import diagnostics as dg  # noqa: E402
from case_input import PROPPANT_DIR, load_case  # noqa: E402
from config import Config, MPA, UM2CM_TO_M3, to_dict, with_section  # noqa: E402
from layer_props import LAYER_TABLE, load_layer_table  # noqa: E402
from model import build_model  # noqa: E402
from simulate import simulate  # noqa: E402
from system import System  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
logger = logging.getLogger("productivity")
DEMO_CASES = ("u020", "u041", "u043", "u052", "u062", "u127")
CODE = ("config.py", "layer_props.py", "case_input.py", "conductivity.py", "model.py", "system.py",
        "simulate.py", "diagnostics.py", "run_productivity.py")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def apply_overrides(cfg: Config, items: list[str]) -> Config:
    """--set section.field=value；类型按原字段推断。"""
    for item in items:
        key, _, val = item.partition("=")
        sec, _, fld = key.partition(".")
        obj = getattr(cfg, sec) if fld else cfg
        name = fld or sec
        if not hasattr(obj, name) or dataclasses.is_dataclass(getattr(obj, name)):
            raise KeyError(f"无法设置 {key}")
        old = getattr(obj, name)
        new = (val.lower() in ("1", "true", "yes") if isinstance(old, bool) else
               tuple(float(v) for v in val.split(",")) if isinstance(old, tuple) else type(old)(val))
        cfg = with_section(cfg, sec, **{fld: new}) if fld else dataclasses.replace(cfg, **{name: new})
    return cfg


def run_one(case_id: str, scheme: int, cfg: Config, out: Path, proppant_dir: Path) -> dict:
    name = run_name(case_id, scheme, cfg)
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(d / "run.log", mode="w", encoding="utf-8")
    logging.getLogger().addHandler(fh)
    try:
        tab = load_layer_table(cfg)
        case = load_case(case_id, scheme, proppant_dir)
        b = build_model(case, tab, cfg)
        g = b.meta["grid"]
        logger.info("%s：%s，网格 %d×%d×%d（基质 %d，缝面 %d），射孔 MD %.2f m",
                    name, case.scheme_name, g["nx"], g["ny"], g["nz"], g["n_matrix"], g["n_frac"], b.meta["perf"]["MD_m"])
        s = System(b.model, cfg.schedule.dp_MPa * MPA)
        try:
            res = simulate(s, cfg.schedule)
        finally:
            s.close()
        ts, rep = dg.production(res, cfg)
        lay, by, checks = dg.layers(b, s, res, tab, cfg)
        warns = list(b.warnings) + dg.warnings_from(checks, res)
        C_end = b.model.fmap.C(b.model.sig0 + res.D[s.Nm:]) if cfg.coupling and cfg.fracture_stress_dependence else b.model.fmap.C(b.model.sig0)
        np.savez_compressed(d / "fields.npz", pl3d_row=b.model.frac_k - g["kz0"], pl3d_col=b.model.frac_i - g["ix0"],
                            zone=b.model.fmap.zone, w_p_m=case.w_p[case.fracture], sig0_Pa=b.model.sig0,
                            C0_um2cm=b.model.fmap.C(b.model.sig0) / UM2CM_TO_M3, C_end_um2cm=C_end / UM2CM_TO_M3,
                            perf=b.model.perf, Qfm_half_m3=res.Qfm,
                            D_frac_Pa=np.array([res.snaps[k] for k in sorted(res.snaps)]),
                            snap_days=np.array(sorted(res.snaps)),
                            D_matrix_y0_Pa=res.D[:s.Nm].reshape(b.model.dz.size, b.model.dy.size, -1)[:, 0, :],
                            dx=b.model.dx, dy=b.model.dy, dz=b.model.dz, md_top=b.md_top, md_bot=b.md_bot)
        ts.to_csv(d / "timeseries.csv", index=False, encoding="utf-8-sig")
        lay.to_csv(d / "layers.csv", index=False, encoding="utf-8-sig")
        by.to_csv(d / "by_class.csv", index=False, encoding="utf-8-sig")
        summ = {"run": name, "case_id": case_id, "scheme_index": scheme, "scheme_name": case.scheme_name,
                "d_p_mm": case.d_p_m * 1e3, "phi_inj": case.phi_inj, "config": to_dict(cfg),
                "inputs": {"snapshot_sha256": case.snapshot_sha256, "proppant_file": case.proppant_file,
                           "proppant_sha256": case.proppant_sha256, "layer_table_sha256": sha256(LAYER_TABLE)},
                "code_sha256": {c: sha256(BASE_DIR / c) for c in CODE}, "model": b.meta, "report": rep,
                "checks": {**checks, "mass_err": res.mass_err, "fm_err": res.fm_err,
                           "max_lin_residual": float(res.lin_res.max()), "max_picard_iters": int(res.iters.max()),
                           "n_steps": int(res.t.size), "n_cuts": int(res.cuts.sum())},
                "runtime_s": res.runtime_s, "warnings": warns}
        (d / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
        for w in warns:
            logger.warning("%s：%s", name, w)
        share = by.groupby("class_base")["inflow_share"].sum()
        row = {"run": name, "status": "ok", "error": "", "case_id": case_id, "scheme": case.scheme_name,
               "mode": cfg.mode, "coupling": cfg.coupling,
               "dp_MPa": cfg.schedule.dp_MPa, "perf_MD_m": b.meta["perf"]["MD_m"],
               "perf_zone": "/".join(map(str, b.meta["perf"]["zone"])), "frac_area_m2": b.meta["fracture_area_m2"],
               "frac_area_connected_m2": b.meta["fracture_area_connected_m2"], "n_islands": b.meta["n_islands"],
               **{f"{z}_m2": float(lay[f"{z}_m2"].sum()) for z in ("有效支撑", "部分单层", "无支撑")},
               **{f"Np_{k}_m3": v["Np_sc_m3"] for k, v in rep.items()},
               "q_end_m3d": float(ts["q_sc_m3d"].iat[-1]), "J_end_m3d_MPa": float(ts["J_m3d_MPa"].iat[-1]),
               "inflow_share_sand": float(share.get("砂质层", 0.0)),
               "inflow_share_mud": float(share.get("泥质层", 0.0)),
               "inflow_share_C73": float(share.get("C73底部", 0.0)),
               "inflow_share_beyond_table": checks["inflow_share_beyond_table"],
               "mass_err": res.mass_err, "boundary_D_over_dp": checks["boundary_D_over_dp"],
               "n_steps": int(res.t.size), "runtime_s": res.runtime_s, "n_warnings": len(warns)}
        logger.info("%s 完成：N_p(%s) = %.3f m³，用时 %.0f s", name, list(rep)[-1], list(rep.values())[-1]["Np_sc_m3"],
                    res.runtime_s)
        return row
    finally:
        logging.getLogger().removeHandler(fh)
        fh.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="*", default=list(DEMO_CASES), help="例号；all = u000–u133")
    ap.add_argument("--scheme", type=int, default=1, help="支撑剂方案序号（场文件 <case>_s<k>.npz），默认 1 = 70/140 φ0.06")
    ap.add_argument("--modes", nargs="*", default=["actual", "infinite"], choices=["actual", "infinite"])
    ap.add_argument("--const", action="store_true", help="同时跑常系数（coupling=False）对照")
    ap.add_argument("--days", type=float, default=None)
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="section.field=value")
    ap.add_argument("--tag", default="demo")
    ap.add_argument("--proppant-dir", type=Path, default=PROPPANT_DIR)
    ap.add_argument("--out", type=Path, default=BASE_DIR / "outputs")
    ap.add_argument("--resume", action="store_true",
                    help="保留 runs_summary.csv 中 status=ok 的运行并跳过它们（同一 --tag、同一参数下续跑）")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    base = apply_overrides(Config(), args.sets)
    if args.days is not None:
        base = with_section(base, "schedule", days=args.days)
    cases = expand_cases(args.cases)
    out = args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)
    summary_csv = out / "runs_summary.csv"
    rows = []
    if args.resume and summary_csv.exists():
        old = pd.read_csv(summary_csv, encoding="utf-8-sig")
        rows = [r for r in old.drop(columns=[c for c in old.columns if c.startswith("etaC_")]).to_dict("records")
                if r.get("status") == "ok"]
    done = {r["run"] for r in rows}
    for cid in cases:
        for mode in args.modes:
            for coup in ([True, False] if args.const else [base.coupling]):
                cfg = dataclasses.replace(base, mode=mode, coupling=coup)
                name = run_name(cid, args.scheme, cfg)
                if name in done:
                    logger.info("%s 已有结果，跳过（--resume）", name)
                    continue
                try:
                    rows.append(run_one(cid, args.scheme, cfg, out, args.proppant_dir))
                except Exception as e:                 # 单例失败不中断批量：记录原因，继续下一例
                    logger.exception("%s 失败", name)
                    rows.append({"run": name, "status": "failed", "error": f"{type(e).__name__}: {e}",
                                 "case_id": cid, "mode": mode, "coupling": coup})
                write_summary(rows, summary_csv)       # 每例写一次，中途停下也有汇总
    n_fail = sum(r["status"] != "ok" for r in rows)
    logger.info("汇总：%s（%d 个运行，失败 %d）", summary_csv, len(rows), n_fail)


def write_summary(rows: list[dict], path: Path) -> None:
    """写 runs_summary.csv；η_C = N_p(actual)/N_p(infinite)，按 (case_id, coupling) 配对，只用成功的运行。"""
    df = pd.DataFrame(rows)
    ok = df[df["status"] == "ok"]
    key = lambda r: (r["case_id"], bool(r["coupling"]))
    inf = {key(r): r for _, r in ok[ok["mode"] == "infinite"].iterrows()}
    act = {key(r): r for _, r in ok[ok["mode"] == "actual"].iterrows()}
    for c in [c for c in df.columns if c.startswith("Np_")]:
        df[c.replace("Np_", "etaC_")] = [
            act[key(r)][c] / inf[key(r)][c] if key(r) in act and key(r) in inf and r["status"] == "ok" else np.nan
            for _, r in df.iterrows()]
    df.to_csv(path, index=False, encoding="utf-8-sig")


def expand_cases(cases: list[str]) -> list[str]:
    """--cases all → u000–u133（登记表 134 例）；其余原样，去重保序。"""
    if cases == ["all"]:
        return [f"u{u:03d}" for u in range(134)]
    if "all" in cases:
        raise SystemExit("--cases all 不能与具体例号混用")
    return list(dict.fromkeys(cases))


def run_name(case_id: str, scheme: int, cfg: Config) -> str:
    return f"{case_id}_s{scheme}_{cfg.mode}{'' if cfg.coupling else '_const'}"


if __name__ == "__main__":
    main()
