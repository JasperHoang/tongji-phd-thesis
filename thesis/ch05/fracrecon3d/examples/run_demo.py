from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import fracture_recon as fr

case = REPO / "data" / "xsite" / "stress_-5MPa" / "wsda_00deg" / "points.xlsx"
df = fr.load_clusters(case)
cfg = fr.ReconConfig(recon_mode="remesh")
results = fr.reconstruct_all(df, cfg)
mesh = fr.to_pyvista(results, cfg)

output_dir = REPO / "outputs"
output_dir.mkdir(exist_ok=True)
output_file = output_dir / "demo_surface.vtk"
mesh.save(output_file)

validation = fr.validate_against_points(results, df, cfg)
print(f"Input: {case}")
print(f"Output: {output_file}")
print(validation)
