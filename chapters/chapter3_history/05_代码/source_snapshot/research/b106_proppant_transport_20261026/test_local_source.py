"""local_source_transport 的回归测试。

1. source="column" 必须与 vendor ProppantTransport（整列源）逐位相同 → 证明改动只在源项位置。
2. source="radius" 的源项只落在射孔半径 R 内，支撑剂质量守恒，脱砂判据只看源区。

运行：python -m pytest -q test_local_source.py   （或 python test_local_source.py）
"""
from __future__ import annotations

import json

import numpy as np

from run_b106_proppant import N_INJECT_COLS, REGISTRY, T_END_S, load_grid, schemes
from local_source_transport import LocalSourceTransport
from proppant_transport_core import ProppantTransport

CASES = ("u041", "u052")   # 一个正T型（窄、截留多）、一个长条形（宽）
KEYS = ("phib", "conc", "packed", "propped", "pressure", "us", "uz")
SCALARS = ("v_inj", "v_in_frac", "v_reject", "dt", "nstep", "retention", "coverage")


def _grids():
    registry = {c["case_id"]: c for c in json.loads(REGISTRY.read_text(encoding="utf-8"))["cases"]}
    return [load_grid(registry[cid]) for cid in CASES]


def test_column_mode_matches_vendor_bitwise():
    for grid in _grids():
        frozen = {"width": grid.width, "fracture": grid.fracture}
        for spec in schemes():
            ref = ProppantTransport(grid, frozen, spec, n_inject_cols=N_INJECT_COLS).run(T_END_S, verbose=False)
            new = LocalSourceTransport(grid, frozen, spec, source="column",
                                       n_inject_cols=N_INJECT_COLS).run(T_END_S, verbose=False)
            for k in KEYS:
                assert np.array_equal(ref[k], new[k]), f"{grid.case_id} {spec.name}: {k} 不一致"
            for k in SCALARS:
                assert ref[k] == new[k], f"{grid.case_id} {spec.name}: {k} {ref[k]} != {new[k]}"
            same_so = (np.isnan(ref["t_screenout"]) and np.isnan(new["t_screenout"])) \
                or ref["t_screenout"] == new["t_screenout"]
            assert same_so, f"{grid.case_id} {spec.name}: 脱砂时刻不一致"


def test_radius_mode_source_and_mass():
    for grid in _grids():
        frozen = {"width": grid.width, "fracture": grid.fracture}
        r2 = (grid.x[None, :] - grid.source_x) ** 2 + (grid.z[:, None] - grid.source_u) ** 2
        for radius in (1.0, 2.0, 3.0):
            for spec in schemes():
                pt = LocalSourceTransport(grid, frozen, spec, source="radius", radius_m=radius)
                inside = r2 <= radius ** 2 + 1e-9
                assert pt.source_mask.any()
                assert not (pt.source_mask & ~inside).any(), "支撑剂源落在半径以外"
                assert not (pt.liquid_source_mask & ~inside).any(), "液相源落在半径以外"
                assert np.array_equal(pt.source_mask, pt.liquid_source_mask), "液相与支撑剂源区不同"
                out = pt.run(T_END_S, verbose=False)
                err = abs(out["v_inj"] - (out["v_in_frac"] + out["v_reject"])) / out["v_inj"]
                assert err < 1e-9, f"{grid.case_id} R={radius} {spec.name}: 质量不守恒 {err:.2e}"
                # 液相源也是局部的：源区外的散度只有缝宽加权汇（每格 ≤ 0）——用压力最大值在源区内检验
                p = np.where(pt.act, out["pressure"], -np.inf)
                assert pt.source_mask[np.unravel_index(np.argmax(p), p.shape)], "压力峰不在源区"


if __name__ == "__main__":
    test_column_mode_matches_vendor_bitwise()
    print("column 模式与 vendor 逐位一致：通过")
    test_radius_mode_source_and_mass()
    print("radius 模式源区与质量守恒：通过")
