"""逐层性质：读入 K1–K135 层表，按网格行与地质层的重叠厚度做粗化。

储集系数与单轴应变换算系数按参数清单 4.1 节重算（不直接读 CSV 列），
因此改 c_o、K_s 后自动生效；build_layer_table.py 检验了重算值与用户 CSV 一致。
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import Config, MD_TO_M2, MPA

BASE_DIR = Path(__file__).resolve().parent
LAYER_TABLE = BASE_DIR / "data" / "layer_table_K1_135.csv"
PSEUDO_THICK_M = 1e4             # 层表上下各补一个"伪层"，保证任意深度都有性质


def K_v_GPa(E_GPa, nu):
    """侧限模量 K_v = E(1−ν)/[(1+ν)(1−2ν)]。"""
    return E_GPa * (1 - nu) / ((1 + nu) * (1 - 2 * nu))


def xi_uniaxial(alpha, nu):
    """单轴应变下压降→平均有效应力增量的换算系数 ξ = α(1+ν)/[3(1−ν)]。"""
    return alpha * (1 + nu) / (3 * (1 - nu))


def phiS_per_MPa(por, alpha, E_GPa, nu, c_o_per_MPa, K_s_GPa):
    """单轴应变比储集系数 φS_m = φc_o + (α−φ)/K_s + α²/K_v（MPa⁻¹）。"""
    return (por * c_o_per_MPa + (alpha - por) / (K_s_GPa * 1e3)
            + alpha ** 2 / (K_v_GPa(E_GPa, nu) * 1e3))


@dataclass(frozen=True)
class LayerTable:
    K: np.ndarray                # 0 表示伪层
    top: np.ndarray              # 近似测深 m
    bot: np.ndarray
    cls: np.ndarray
    sub: np.ndarray
    kh: np.ndarray               # m²
    kv: np.ndarray
    S: np.ndarray                # Pa⁻¹（比储集，已含 φ）
    gxi: np.ndarray              # γ_k·ξ，Pa⁻¹
    pseudo: np.ndarray           # 是否为层表以外的复制层
    dpi_dMD: float               # p_i 梯度 Pa/m（过原点）


def load_layer_table(cfg: Config, path: Path = LAYER_TABLE) -> LayerTable:
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    num = lambda k: np.array([float(r[k]) for r in rows])
    K = np.array([int(r["K"]) for r in rows])
    top, bot = num("top_MD_m"), num("bot_MD_m")
    if not (np.all(np.diff(K) == 1) and np.allclose(top[1:], bot[:-1], atol=2e-3) and np.all(bot > top)):
        raise ValueError(f"{path.name}：K 层不连续或层厚非正")
    # 用户 CSV 测深保留 3 位小数，K40/K41 交界有约 8e-5 m 的缝隙；把各层顶对齐到上一层底，使层表无缝无叠
    top = np.concatenate([top[:1], bot[:-1]])
    por, alpha, E, nu = num("por_frac"), num("biot_alpha"), num("E_GPa"), num("nu")
    kh = num("kh_mD") * MD_TO_M2
    kv = kh * num("kv_over_kh")
    S = phiS_per_MPa(por, alpha, E, nu, cfg.fluid.c_o_per_MPa, cfg.rock.K_s_GPa) / MPA
    gxi = num("gamma_k_per_MPa") * xi_uniaxial(alpha, nu) / MPA
    pi = num("p_i_MPa") * MPA
    mid = 0.5 * (top + bot)
    grad = float(np.sum(pi * mid) / np.sum(mid * mid))
    if np.max(np.abs(grad * mid - pi)) > 2e3:
        raise ValueError("p_i 不是过原点的线性梯度，需要改写 p_i(z) 的取法")
    seal = 1e-3 if cfg.beyond_table == "seal" else 1.0      # 只作用于 1961.4 m 以下（上方有 Petrel 资料）
    cat = lambda a: np.concatenate([[a[0]], a, [a[-1]]])
    return LayerTable(
        K=np.concatenate([[0], K, [0]]),
        top=np.concatenate([[top[0] - PSEUDO_THICK_M], top, [bot[-1]]]),
        bot=np.concatenate([[top[0]], bot, [bot[-1] + PSEUDO_THICK_M]]),
        cls=cat(np.array([r["class"] for r in rows], dtype=object)),
        sub=cat(np.array([r["sub_member"] for r in rows], dtype=object)),
        kh=np.concatenate([[kh[0]], kh, [kh[-1] * seal]]),
        kv=np.concatenate([[kv[0]], kv, [kv[-1] * seal]]),
        S=cat(S), gxi=cat(gxi),
        pseudo=np.concatenate([[True], np.zeros(K.size, bool), [True]]),
        dpi_dMD=grad)


@dataclass(frozen=True)
class RowProps:
    kh: np.ndarray               # 每个网格行（nz,）
    kv: np.ndarray
    S: np.ndarray
    gxi: np.ndarray
    w_thick: np.ndarray          # (nz, nlayer) 重叠厚度占比
    w_kh: np.ndarray             # (nz, nlayer) k_h·厚度占比（缝—基质交换的分层权重）
    w_S: np.ndarray              # (nz, nlayer) S·厚度占比（储集亏空的分层权重）


def row_properties(tab: LayerTable, md_top: np.ndarray, md_bot: np.ndarray) -> RowProps:
    """网格行 [md_top, md_bot] 与各层的重叠厚度加权：k_h 算术、k_v 调和、S 与 γξ 按厚度（γξ 按 k_h 厚度）。"""
    ov = np.clip(np.minimum(md_bot[:, None], tab.bot[None, :])
                 - np.maximum(md_top[:, None], tab.top[None, :]), 0.0, None)
    h = md_bot - md_top
    if np.any(h <= 0) or not np.allclose(ov.sum(1), h, rtol=1e-9, atol=1e-9):
        raise ValueError("网格行与层表的重叠厚度不闭合")
    f = ov / h[:, None]
    kh = f @ tab.kh
    kv = 1.0 / (f @ (1.0 / tab.kv))
    S = f @ tab.S
    fkh = f * tab.kh[None, :]
    gxi = (fkh @ tab.gxi) / fkh.sum(1)
    w_kh = fkh / fkh.sum(1, keepdims=True)
    fS = f * tab.S[None, :]
    return RowProps(kh, kv, S, gxi, f, w_kh, fS / fS.sum(1, keepdims=True))
