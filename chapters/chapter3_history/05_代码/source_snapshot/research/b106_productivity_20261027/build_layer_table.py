"""生成 data/layer_table_K1_135.csv：K41–135 取用户 CSV，K1–40 按同一规则由 Petrel x=0 剖面补齐。

为什么补 K1–40：134 例中 20 例缝面伸到 1818 m 以上（长6₃），基质外延还要再往上几十米。
规则（用户 CSV 第 2 节与第 6 节）：x=0 剖面逐 K 层取中位数 → 孔隙度 ≥6% 为砂质层，否则泥质层；
kv/kh、S_o、α、γ_k 取同类别默认值（长7 的类别值外推到长6，source 列注明）。
脚本先验证该规则在 K41–135 上逐层复现用户 CSV，再用于 K1–40。

运行：python -I build_layer_table.py
"""
from __future__ import annotations

import site
import sys
from pathlib import Path

site.addsitedir(site.getusersitepackages())      # -I 隔离模式下仍能找到用户目录里的 numpy
sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

from layer_props import K_v_GPa, LAYER_TABLE, phiS_per_MPa, xi_uniaxial  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
PROJECT = BASE_DIR.parents[1]
USER_CSV = BASE_DIR / "data" / "B106_长7_分层参数_初值.csv"
PETREL = PROJECT / "research/petrel_chang7_2d_20261007/B106_2d_shmin_MPa.npz"
NATIVE = PROJECT / "research/b106_length_height_violin_20261022/data/native_layer_intervals.csv"
STRATA = PROJECT / "research/b106_length_height_violin_20261022/data/strata_intervals.csv"
FIELDS = (("POR_raw", "por_model_pct"), ("PERM_raw", "kh_base_mD(=PERM_raw,单位待核)"),
          ("YME_STA_raw", "E_GPa"), ("PR_STA_raw", "nu"), ("SHMIN_PHS_MPa", "sigma_h_MPa"))
C_O, K_S = 1.5e-3, 40.0          # 用户 CSV 第 6 节所用常数，只用于复核 phiS_m 列
SAND_POR_PCT = 6.0


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))


def read_csv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main() -> None:
    user = read_csv(USER_CSV)
    f = lambda k: np.array([float(r[k]) for r in user])
    K_user = np.array([int(r["K"]) for r in user])
    if not np.array_equal(K_user, np.arange(41, 136)):
        raise ValueError("用户 CSV 应为 K41–K135 共 95 层")
    por, E, nu, alpha = f("por_base_frac"), f("E_GPa"), f("nu"), f("biot_alpha")
    mid = 0.5 * (f("top_MD_m") + f("bot_MD_m"))
    grad = float(np.sum(f("p_i_MPa") * mid) / np.sum(mid * mid))
    checks = {"K_v": rel(K_v_GPa(E, nu), f("K_v_GPa")), "xi": rel(xi_uniaxial(alpha, nu), f("xi_uniaxial")),
              "phiS_m": rel(phiS_per_MPa(por, alpha, E, nu, C_O, K_S), f("phiS_m_per_MPa")),
              "p_i_abs_MPa": float(np.max(np.abs(grad * mid - f("p_i_MPa")))),
              "p_i_grad_MPa_per_m": grad}

    g = np.load(PETREL, allow_pickle=False)
    j = int(np.argmin(np.abs(g["x_m"])))
    kcol, ins = g["grid_k"][:, j], g["inside_model"][:, j]
    med = {fld: np.array([np.median(g[fld][:, j][ins & (kcol == K)]) for K in range(1, 136)]) for fld, _ in FIELDS}
    real = np.array([r["class"] != "C73底部" for r in user])
    for fld, col in FIELDS:
        m = real if fld == "POR_raw" else np.ones(real.size, bool)
        checks[f"petrel_{fld}"] = rel(med[fld][40:][m], f(col)[m])

    nat = {int(r["grid_k"]): (float(r["top_MD_m"]), float(r["bottom_MD_m"])) for r in read_csv(NATIVE)}
    checks["md_vs_native_m"] = float(max(max(abs(nat[K][0] - float(r["top_MD_m"])), abs(nat[K][1] - float(r["bot_MD_m"])))
                                         for K, r in zip(K_user, user)))
    strata = [(float(r["top_MD_m"]), float(r["bottom_MD_m"]), r["name"]) for r in read_csv(STRATA)]
    sub_of = lambda md: next((n for t, b, n in strata if t <= md < b), "层表外")

    defaults = {}
    for c in ("砂质层", "泥质层"):
        rows = [r for r in user if r["class"] == c]
        d = {k: {r[k] for r in rows} for k in ("kv_over_kh", "So_base", "biot_alpha", "gamma_k_per_MPa")}
        if any(len(v) != 1 for v in d.values()):
            raise ValueError(f"{c} 的类别默认值不唯一：{d}")
        defaults[c] = {k: float(v.pop()) for k, v in d.items()}
    # 用户 CSV 保留 3–5 位有效数字，2e-3 足以区分"同一规则"与"不同规则"（SH 列不同源，相对差 0.33，不参与）
    bad = {k: v for k, v in checks.items() if k != "p_i_grad_MPa_per_m" and v > 2e-3}
    if bad:
        raise ValueError(f"复核未通过：{bad}")

    out = []
    for K in range(1, 41):
        p = float(med["POR_raw"][K - 1])
        if p <= 0:
            raise ValueError(f"K{K} 孔隙度为 0，规则未定义")
        c = "砂质层" if p >= SAND_POR_PCT else "泥质层"
        top, bot = nat[K]
        out.append(dict(K=K, top_MD_m=top, bot_MD_m=bot, class_=c, sub_member=sub_of(0.5 * (top + bot)),
                        source="Petrel x=0 中位数；类别默认值取长7", por_model_pct=p, por_frac=round(p / 100, 4),
                        kh_mD=float(med["PERM_raw"][K - 1]), E_GPa=float(med["YME_STA_raw"][K - 1]),
                        nu=float(med["PR_STA_raw"][K - 1]), sigma_h_MPa=float(med["SHMIN_PHS_MPa"][K - 1]),
                        p_i_MPa=round(grad * 0.5 * (top + bot), 3), So=defaults[c]["So_base"], **{
                            k: defaults[c][k] for k in ("kv_over_kh", "biot_alpha", "gamma_k_per_MPa")}))
    for r in user:
        top, bot = float(r["top_MD_m"]), float(r["bot_MD_m"])
        out.append(dict(K=int(r["K"]), top_MD_m=top, bot_MD_m=bot, class_=r["class"], sub_member=sub_of(0.5 * (top + bot)),
                        source="用户 CSV", por_model_pct=float(r["por_model_pct"]), por_frac=float(r["por_base_frac"]),
                        kh_mD=float(r["kh_base_mD(=PERM_raw,单位待核)"]), E_GPa=float(r["E_GPa"]), nu=float(r["nu"]),
                        sigma_h_MPa=float(r["sigma_h_MPa"]), p_i_MPa=float(r["p_i_MPa"]), So=float(r["So_base"]),
                        kv_over_kh=float(r["kv_over_kh"]), biot_alpha=float(r["biot_alpha"]),
                        gamma_k_per_MPa=float(r["gamma_k_per_MPa"])))
    cols = ["K", "top_MD_m", "bot_MD_m", "class", "sub_member", "source", "por_model_pct", "por_frac", "kh_mD",
            "kv_over_kh", "E_GPa", "nu", "sigma_h_MPa", "p_i_MPa", "So", "biot_alpha", "gamma_k_per_MPa"]
    with LAYER_TABLE.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in out:
            w.writerow([r["class_"] if c == "class" else r[c] for c in cols])
    meta = {"inputs": {p.name: sha256(p) for p in (USER_CSV, PETREL, NATIVE, STRATA)}, "checks": checks,
            "K1_40_class_counts": {c: sum(r["class_"] == c for r in out[:40]) for c in ("砂质层", "泥质层")},
            "class_defaults": defaults, "output_sha256": sha256(LAYER_TABLE)}
    (BASE_DIR / "data" / "layer_table_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
