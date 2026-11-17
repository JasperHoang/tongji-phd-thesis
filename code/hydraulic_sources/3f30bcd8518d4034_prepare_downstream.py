"""Freeze the existing downstream physics and independent geological reference."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(r"G:\thesis_code\Fortran转Python_sr311/research")
rows = []


def copy(source, target):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    rows.append({"source": str(source), "target": str(target), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})


copy(PROJECT / "b106_proppant_transport_20261026/vendor/proppant_transport_core.py", ROOT / "code/proppant_closures.py")
for name in ("config.py", "layer_props.py", "case_input.py", "conductivity.py", "model.py", "system.py", "simulate.py", "diagnostics.py", "run_productivity.py"):
    copy(PROJECT / "b106_productivity_20261027" / name, ROOT / "code/productivity" / name)
copy(PROJECT / "b106_productivity_20261027/data/layer_table_K1_135.csv", ROOT / "code/productivity/data/layer_table_K1_135.csv")
package = PROJECT / "b106_ch3_dual_package_20261110/B106_第三章_双甜点匹配研究资料包_20261110"
copy(package / "07_核验与来源/复算结果/geology_layer_gK.csv", ROOT / "inputs/geology_layer_gK.csv")
copy(package / "04_数据/standard_fracture158/geo_profile.csv", ROOT / "inputs/standard_fracture_geo_profile.csv")
(ROOT / "downstream_source_manifest.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), "utf-8")
print(len(rows), "downstream source files frozen")
