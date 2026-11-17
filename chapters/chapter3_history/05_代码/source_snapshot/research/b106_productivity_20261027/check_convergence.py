"""V4 网格与时间步收敛（构思稿第 6 节）：在真实案例上把各离散参数分别加密，累产变化应 < 2%。

运行：python -I check_convergence.py --case u052 --days 7
输出：outputs/convergence/<case>_<days>d.csv（每个变体的 N_p、相对默认的变化、网格规模、用时）。
批量前建议在 2–3 个形态不同的案例上各跑一次。
"""
from __future__ import annotations

import site
import sys
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import logging  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from case_input import load_case  # noqa: E402
from config import Config, DAY, MPA, with_section  # noqa: E402
from layer_props import load_layer_table  # noqa: E402
from model import build_model  # noqa: E402
from simulate import simulate  # noqa: E402
from system import System  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
VARIANTS = {
    "默认": {},
    "y首层0.02、公比1.15": {"grid": {"dy1_m": 0.02, "ry": 1.15}},
    "x、z外延公比1.15": {"grid": {"rx": 1.15, "rz": 1.15}},
    "外延加倍": {"grid": {"ext_factor": 3.0}},
    "时间步增长1.05、上限6h": {"schedule": {"dt_growth": 1.05, "dt_max_s": 21600.0}},
    "Picard容差1e-4": {"schedule": {"picard_tol": 1e-4}},
}


def run(case_id: str, scheme: int, cfg: Config) -> dict:
    tab = load_layer_table(cfg)
    b = build_model(load_case(case_id, scheme), tab, cfg)
    s = System(b.model, cfg.schedule.dp_MPa * MPA)
    r = simulate(s, cfg.schedule)
    store = float(np.sum(s.store[s.free] * r.D[s.free]))
    s.close()
    Np = {f"Np_{d:g}d_m3": 2 * float(r.V_half[np.argmin(np.abs(r.t - d * DAY))]) / cfg.fluid.B_o
          for d in cfg.schedule.report_days if d <= cfg.schedule.days}
    g = b.meta["grid"]
    return {**Np, "n_matrix": g["n_matrix"], "ny": g["ny"], "steps": int(r.t.size), "runtime_s": r.runtime_s,
            "V_half_m3": float(r.V_half[-1]), "store_free_m3": store, "mass_err": r.mass_err}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="u052")
    ap.add_argument("--scheme", type=int, default=1)
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    base = with_section(Config(), "schedule", days=args.days)
    rows = []
    for name in args.variants:
        cfg = base
        for sec, kw in VARIANTS[name].items():
            cfg = with_section(cfg, sec, **kw)
        rows.append({"variant": name, **run(args.case, args.scheme, cfg)})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    for c in [c for c in df.columns if c.startswith("Np_")]:
        df[c.replace("Np_", "rel_")] = df[c] / df.loc[df["variant"] == "默认", c].iat[0] - 1
    out = BASE_DIR / "outputs" / "convergence"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.case}_{args.days:g}d.csv", index=False, encoding="utf-8-sig")
    rel = df[[c for c in df.columns if c.startswith("rel_")]].abs().max().max()
    print(df.to_string())
    print(f"最大相对变化 {100 * rel:.2f}%：{'通过（< 2%）' if rel < 0.02 else '未通过'}")


if __name__ == "__main__":
    main()
