"""步骤2：生成产能模拟所用的“地质版本”层表（不改你的产能代码，只换层表文件）。

G0  原层表 layer_table_K1_135.csv（现有批次口径：k、φ 来自井点，So 不进入单相模型）
G1  G0 + 含油性：k_h、k_v 乘油相相对渗透率 k_ro(S_o,log)（Corey 型），使 So 进入单相油流
    k_ro = clip((S_o − S_or)/(1 − S_wc − S_or), 0, 1)^n_o，下限 KRO_FLOOR 防止矩阵奇异

说明
  - S_wc、S_or、n_o 为占位参数，应以甲方相渗实验或区域经验值替换，并在论文中写明来源；
  - 这是“油相有效渗透率”近似：只算油的流动，不算水的同时产出；S_w 较高的层油相流度被压低；
  - 长7以外（K1–40）沿用层表 So 默认值。

输出  data/layer_table_G0.csv、data/layer_table_G1.csv（与原层表同列，另加 So_used、kro）
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import dss_common as c

S_WC, S_OR, N_O, KRO_FLOOR = 0.30, 0.15, 2.0, 1e-3


def kro(so: np.ndarray) -> np.ndarray:
    s = np.clip((np.asarray(so, float) - S_OR) / (1.0 - S_WC - S_OR), 0.0, 1.0)
    return np.maximum(s ** N_O, KRO_FLOOR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lt = pd.read_csv(c.LAYER_TABLE, encoding="utf-8-sig")
    ss = pd.read_csv(c.SWEETSPOT_CSV, encoding="utf-8-sig")[["K", "So_log"]]
    g0 = lt.copy()
    g0.to_csv(args.out_dir / "layer_table_G0.csv", index=False, encoding="utf-8-sig")
    g1 = lt.merge(ss, on="K", how="left")
    g1["So_used"] = g1["So_log"].fillna(g1["So"])
    g1["kro"] = kro(g1["So_used"])
    g1["kh_mD"] = g1["kh_mD"] * g1["kro"]
    g1 = g1.drop(columns=["So_log"])
    g1.to_csv(args.out_dir / "layer_table_G1.csv", index=False, encoding="utf-8-sig")
    c7 = g1[g1.K >= 41]
    print(f"G1：长7段 k_ro 中位 {c7.kro.median():.3f}，范围 {c7.kro.min():.3g}–{c7.kro.max():.3f}；"
          f"k_ro<0.05 的层 {int((c7.kro < 0.05).sum())}/{len(c7)}")


if __name__ == "__main__":
    main()
