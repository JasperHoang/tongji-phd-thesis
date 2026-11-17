"""双甜点（工程甜点 × 地质甜点）分析的公共设置：路径、读取函数、K层映射、作图样式。

所有路径都可用环境变量覆盖，默认值按你的项目目录结构给出：
  B106_PROJECT      项目根目录（含 research/）
  DSS_PROPPANT_DIR  134例支撑剂结果目录（含 fields/ 与 summary.csv）
  DSS_COUPLED_DIR   134例耦合产能批次目录（含 runs_summary.csv 与 <case>_s<k>_<mode>/）
  DSS_GEO_DIR       标准缝地质扫描输出目录（s3_geo_reference_scan.py 写入）
  DSS_SWEETSPOT_CSV 测井地质甜点分类表（B106_layers_sweetspot.csv，含 ss_class、So_log）
  DSS_OUT           本套分析的输出目录（tables/、figs/）
  DSS_SCHEME        支撑剂方案序号，默认 1 = 70/140 φ0.06（与产能批次一致）
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(os.environ.get("B106_PROJECT", ".")).resolve()
PROD_CODE = PROJECT / "research/b106_productivity_20261027"
PROP_CODE = PROJECT / "research/b106_proppant_transport_20261026"
PROPPANT_DIR = Path(os.environ.get("DSS_PROPPANT_DIR", PROP_CODE / "outputs/batch134"))
COUPLED_DIR = Path(os.environ.get("DSS_COUPLED_DIR", PROD_CODE / "outputs/batch134_G1"))
GEO_DIR = Path(os.environ.get("DSS_GEO_DIR", PROD_CODE / "outputs/geo_ref_G1_h2_L30"))
SWEETSPOT_CSV = Path(os.environ.get("DSS_SWEETSPOT_CSV", "data/B106_layers_sweetspot.csv"))
LAYER_TABLE = Path(os.environ.get("DSS_LAYER_TABLE", PROD_CODE / "data/layer_table_K1_135.csv"))
HET = PROJECT / "research/petrel_chang7_heterogeneity_20261008/B106_stress_heterogeneous.npz"
OUT = Path(os.environ.get("DSS_OUT", "dss_out"))
TAB, FIG = OUT / "tables", OUT / "figs"
SCHEME = int(os.environ.get("DSS_SCHEME", "1"))
CASES = [f"u{i:03d}" for i in range(134)]

MD0, MDS = 1818.0, 143.38 / 143.31            # u → 近似测深，与 case_input.to_MD 相同
W_MIN_M = 1e-5                                # 与运移/产能求解器的 w_min 相同
N_D, TRACE = 1.0, 0.1                         # 导流三区判据：w_p ≥ n_d·d_p 有效支撑；≥ 0.1·d_p 部分单层（config.Fracture）
GS_CLASSES = ("Ⅰ", "Ⅱ")


def to_MD(u):
    return MD0 + np.asarray(u, dtype=float) * MDS


def to_u(md):
    return (np.asarray(md, dtype=float) - MD0) / MDS


def ensure_out() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 层表 ---------------
def layers() -> pd.DataFrame:
    """K1–K135 产能层表 + 长7段（K41–K135）的测井甜点类别与 So_log。长7以外 ss_class 记为 '长6'。"""
    lt = pd.read_csv(LAYER_TABLE, encoding="utf-8-sig")
    ss = pd.read_csv(SWEETSPOT_CSV, encoding="utf-8-sig")[["K", "ss_class", "So_log", "phi_pct", "Vsh_pct"]]
    df = lt.merge(ss, on="K", how="left")
    # Match layer_props.load_layer_table: close export-rounding gaps exactly.
    df.loc[df.index[1:], "top_MD_m"] = df.bot_MD_m.values[:-1]
    df["ss_class"] = df["ss_class"].fillna("长6")
    df["So_log"] = df["So_log"].fillna(df["So"])
    df["phi_pct"] = df["phi_pct"].fillna(100 * df["por_frac"])
    df["mid_MD_m"] = 0.5 * (df.top_MD_m + df.bot_MD_m)
    return df


def k_index(md, df: pd.DataFrame) -> np.ndarray:
    """测深 → 层表行号（层表外取端层），用于把缝面单元归到 K 层。"""
    i = np.searchsorted(df.bot_MD_m.values, np.asarray(md, dtype=float), side="right")
    return np.clip(i, 0, len(df) - 1)


# ---------------------------------------------------------------- 读取 ---------------
def load_proppant(case_id: str, scheme: int = SCHEME, root: Path = PROPPANT_DIR) -> dict:
    """支撑剂场：x、u、缝宽、活动格、φ_b、w_p = φ_b·w、粒径、射孔位置。"""
    p = root / "fields" / f"{case_id}_s{scheme}.npz"
    with np.load(p, allow_pickle=False) as z:
        w = z["width_m"]
        frac = z["fracture"] & (w > W_MIN_M)
        d = {"case_id": case_id, "x": z["x_m"], "u": z["u_m"], "w": w, "frac": frac,
             "phib": z["phib"], "d_p": float(z["d_p_m"]), "xs": float(z["source_x_m"]),
             "us": float(z["source_u_m"]), "scheme_name": str(z["scheme_name"])}
        d['front']=z['front_segments_m'].copy()
    d["wp"] = np.where(frac, d["phib"] * w, 0.0)
    d["dA"] = float((d["x"][1] - d["x"][0]) * (d["u"][1] - d["u"][0]))
    return d


def zones(P: dict) -> np.ndarray:
    """与 conductivity.py 一致的导流三区：2 有效支撑、1 部分单层、0 无支撑、-1 缝外。"""
    z = np.full(P["wp"].shape, -1, dtype=int)
    f = P["frac"]
    z[f] = 0
    z[f & (P["wp"] >= TRACE * P["d_p"])] = 1
    z[f & (P["wp"] >= N_D * P["d_p"])] = 2
    return z


def coupled_summary(root: Path = COUPLED_DIR) -> pd.DataFrame:
    """耦合批次 runs_summary.csv → 每例一行：N_p(actual)、N_p(infinite)、η_C。"""
    rs = pd.read_csv(root / "runs_summary.csv", encoding="utf-8-sig")
    rs = rs[(rs.status == "ok") & (rs.coupling.astype(str).str.lower() == "true")]
    a = rs[rs["mode"] == "actual"].set_index("case_id")
    i = rs[rs["mode"] == "infinite"].set_index("case_id")
    out = pd.DataFrame({"Np_actual_m3": a["Np_30d_m3"], "Np_infinite_m3": i["Np_30d_m3"]})
    out["eta_C"] = out.Np_actual_m3 / out.Np_infinite_m3
    return out.reset_index()


def coupled_layers(case_id: str, mode: str = "actual", scheme: int = SCHEME, root: Path = COUPLED_DIR) -> pd.DataFrame:
    return pd.read_csv(root / f"{case_id}_s{scheme}_{mode}" / "layers.csv", encoding="utf-8-sig")


# ---------------------------------------------------------------- 作图 ---------------
C_SAND, C_MUD = "#d6a24e", "#b9c4cc"
SS_COLORS = {"Ⅰ": "#1b7a3e", "Ⅱ": "#58b06f", "Ⅲ": "#b9dfc1", "Ⅳ": "#e9ebee", "长6": "#f4f4f4"}
DSS_COLORS = {"双甜点": "#c0392b", "工程甜点": "#e69f00", "接触地质甜点": "#1b7a3e", "双非": "#9aa1a9"}
ZONE_COLORS = {"有效支撑": "#b2182b", "部分单层": "#f4a582", "无支撑": "#d1d1d1"}


def setup_style(base: float = 8.0) -> None:
    import matplotlib as mpl
    from matplotlib import font_manager
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", r"C:\Windows\Fonts\msyh.ttc"):
        if Path(p).exists():
            try:
                font_manager.fontManager.addfont(p)
            except Exception:
                pass
    mpl.rcParams.update({
        "font.family": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "xtick.labelsize": base - 0.5, "ytick.labelsize": base - 0.5, "legend.fontsize": base - 1,
        "axes.linewidth": 0.7, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.unicode_minus": False, "mathtext.fontset": "dejavusans",
        "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left",
    })


def layer_background(ax, df: pd.DataFrame, by: str = "ss_class", orient: str = "h", alpha: float = 0.55,
                     md_range=None) -> None:
    """在测深轴上铺层的背景色。orient='h'：测深为纵轴；'v'：测深为横轴。"""
    for r in df.itertuples():
        if md_range and (r.bot_MD_m < md_range[0] or r.top_MD_m > md_range[1]):
            continue
        col = SS_COLORS.get(getattr(r, by), "#f4f4f4") if by == "ss_class" else \
            (C_SAND if getattr(r, by) == "砂质层" else C_MUD)
        (ax.axhspan if orient == "h" else ax.axvspan)(r.top_MD_m, r.bot_MD_m, color=col, alpha=alpha, lw=0, zorder=0)


def savefig(fig, name: str) -> Path:
    ensure_out()
    if os.environ.get("DSS_DEMO"):                  # 冒烟测试用的合成数据：图上加水印，防止误用
        fig.text(0.5, 0.5, "示例数据 · 非计算结果", fontsize=28, color="#c0392b", alpha=0.18,
                 ha="center", va="center", rotation=20, transform=fig.transFigure, zorder=100)
    p = FIG / f"{name}.png"
    fig.savefig(p)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.svg")
    return p
