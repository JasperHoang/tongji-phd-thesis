"""读入一个射孔位置的两项输入：PL3D 90 s 快照（缝形、σ_h）与支撑剂场（φ_b、粒径）。

一致性检查（任何一项不符即报错，避免把 A 例的砂铺到 B 例的缝上）：
- 快照 SHA256 与 134 例登记表一致；支撑剂场记录的 snapshot_sha256 与之相同；
- 支撑剂场的 width_m、fracture、x、u 与快照逐格相同；
- 支撑剂场必须带 d_p_m、case_id、scheme_index、source_mode、t_end_s（2026-10-27 起 run_b106_proppant.py 写入），
  且文件内方案序号等于请求的序号、注入源为局部源（radius）、泵注时间等于快照时刻 90 s。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT = BASE_DIR.parents[1]
REGISTRY = PROJECT / "research/b106_depth_sweep_134_20261011/sources_registry_134.json"
PROPPANT_DIR = PROJECT / "research/b106_proppant_transport_20261026/outputs"
MD_ORIGIN_M, MD_SCALE = 1818.0, 143.38 / 143.31     # 与 run_b106_proppant.to_MD 相同
W_MIN_M = 1e-5                                        # 与运移求解器 w_min 相同
PL3D_T_END_S = 90.0                                   # 快照时刻；支撑剂场必须在同一缝形上按同一泵注时间算出


def to_MD(u):
    return MD_ORIGIN_M + np.asarray(u, dtype=float) * MD_SCALE


@dataclass(frozen=True)
class CaseInput:
    case_id: str
    scheme_index: int
    scheme_name: str
    d_p_m: float
    phi_inj: float
    x: np.ndarray                # (nx,) 缝长方向单元中心 m
    u: np.ndarray                # (nu,) 相对深度单元中心 m，向下增大
    width: np.ndarray            # (nu, nx) 停泵缝宽 m
    fracture: np.ndarray         # (nu, nx) 产能模型的缝面单元
    w_p: np.ndarray              # (nu, nx) 闭合支撑缝宽 = φ_b·w
    sigma_h: np.ndarray          # (nu, nx) PL3D 逐格最小水平主应力 Pa
    source_x: float
    source_u: float
    snapshot_sha256: str
    proppant_file: str
    proppant_sha256: str


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as s:
        for chunk in iter(lambda: s.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_case(case_id: str, scheme_index: int, proppant_dir: Path = PROPPANT_DIR,
              source_mode: str = "radius") -> CaseInput:
    reg = {c["case_id"]: c for c in json.loads(REGISTRY.read_text(encoding="utf-8"))["cases"]}
    if case_id not in reg:
        raise KeyError(f"登记表中没有 {case_id}")
    snap = Path(reg[case_id]["current_analysis"]["source_snapshot"])
    digest = _sha256(snap)
    if digest != reg[case_id]["current_analysis"]["source_snapshot_sha256"]:
        raise ValueError(f"{case_id} 快照 SHA256 与登记不符：{snap}")
    pfile = Path(proppant_dir) / "fields" / f"{case_id}_s{scheme_index}.npz"
    with np.load(pfile, allow_pickle=False) as pz:
        for k in ("d_p_m", "case_id", "snapshot_sha256", "scheme_name", "scheme_index", "source_mode", "t_end_s"):
            if k not in pz.files:
                raise KeyError(f"{pfile.name} 缺少 {k}：请用 2026-10-27 之后的 run_b106_proppant.py 重新生成")
        if str(pz["case_id"]) != case_id or str(pz["snapshot_sha256"]) != digest:
            raise ValueError(f"{pfile.name} 与 {case_id} 快照不对应")
        if int(pz["scheme_index"]) != scheme_index:
            raise ValueError(f"{pfile.name} 内记录的方案序号是 {int(pz['scheme_index'])}，不是 {scheme_index}")
        if str(pz["source_mode"]) != source_mode:
            raise ValueError(f"{pfile.name} 的注入源是 {pz['source_mode']}，要求 {source_mode}（整列源会造出人为高浓度竖条）")
        if abs(float(pz["t_end_s"]) - PL3D_T_END_S) > 1e-9:
            raise ValueError(f"{pfile.name} 的泵注时间 {float(pz['t_end_s'])} s 与 PL3D 快照 {PL3D_T_END_S} s 不一致")
        P = {k: pz[k] for k in ("phib", "width_m", "fracture", "x_m", "u_m", "d_p_m", "phi_inj",
                                "scheme_name", "source_x_m", "source_u_m")}
    with np.load(snap, allow_pickle=False) as z:
        nx, ny = int(z["nx"]), int(z["ny"])
        x = z["x_m"].reshape(ny, nx)
        u = z["depth_m"].reshape(ny, nx)
        order = np.argsort(u[:, 0])
        active = z["active"].reshape(ny, nx)[order]
        width = np.where(active, z["aperture_m"].reshape(ny, nx)[order], 0.0)
        sigma = z["stress_pa"].reshape(ny, nx)[order]
        sx, su = float(z["source_actual_x_m"]), float(z["source_actual_depth_m"])
        xs, us = x[0].copy(), u[order, 0].copy()
    if not (np.allclose(x, xs[None, :]) and np.allclose(u[order], us[:, None])):
        raise ValueError(f"{case_id} 快照不是正交规则网格")
    for name, a in (("x", xs), ("u", us)):
        d = np.diff(a)
        if not np.allclose(d, d[0]) or d[0] <= 0:
            raise ValueError(f"{case_id} 的 {name} 轴不是递增等距")
    if not (np.array_equal(P["x_m"], xs) and np.array_equal(P["u_m"], us)
            and np.array_equal(P["width_m"], width) and np.array_equal(P["fracture"], active)):
        raise ValueError(f"{pfile.name} 的网格、缝宽或活动格与快照不一致")
    if abs(float(P["source_x_m"]) - sx) > 1e-9 or abs(float(P["source_u_m"]) - su) > 1e-9:
        raise ValueError(f"{pfile.name} 的射孔位置与快照不一致")
    frac = active & (width > W_MIN_M)
    phib = P["phib"]
    if np.any(phib[~frac] > 0) or np.any(phib < 0) or np.any(phib > 1 + 1e-12):
        raise ValueError(f"{pfile.name}：φ_b 超出 [0,1] 或落在缝外")
    if not np.all(np.isfinite(sigma[frac])):
        raise ValueError(f"{case_id}：缝面单元缺应力")
    return CaseInput(case_id, scheme_index, str(P["scheme_name"]), float(P["d_p_m"]), float(P["phi_inj"]),
                     xs, us, width, frac, np.where(frac, phib * width, 0.0), sigma, sx, su, digest,
                     str(pfile), _sha256(pfile))
