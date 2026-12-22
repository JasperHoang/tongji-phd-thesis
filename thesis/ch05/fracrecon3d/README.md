# FracRecon3D

<p align="center">
  <img src="assets/workflow.jpg" alt="FracRecon3D: hydraulic-fracture simulation, reconstruction, parameter extraction, and SEM analysis workflow" width="100%">
</p>

<p align="center">
  <strong>Boundary-aware 3D hydraulic-fracture reconstruction from discrete-lattice point clouds.</strong>
</p>

<p align="center">
  <code>Point cloud</code> -> <code>Surface mesh</code> -> <code>Geometric descriptors</code> -> <code>Mechanistic insight</code>
</p>

---

## A reproducible route from failed nodes to fracture surfaces

**FracRecon3D** converts XSite discrete-lattice hydraulic-fracturing outputs into clean, measurable triangular fracture surfaces. The pipeline makes each modeling decision explicit and reproducible: cluster initialization, local coordinate estimation, concave-boundary recovery, topology-preserving re-meshing, aperture mapping, and point-to-surface validation.

| 24 input cases | 48 mesh outputs | 6 reconstruction stages |
| :---: | :---: | :---: |
| Four stress-difference conditions by six wellbore-stress-direction angles | STL and VTK surfaces ready for ParaView and PyVista | Parameter-driven processing from point cloud to validated geometry |

## What the code does

```text
Discrete-lattice failed nodes
        |
        v
Hydromechanical filtering and cluster labels
        |
        v
Local structure tensor and fracture coordinate frame
        |
        v
Alpha-shape boundary recovery and constrained re-meshing
        |
        v
3D surface lifting and aperture-field mapping
        |
        v
Validated STL / VTK fracture surfaces
```

### Core capabilities

- **Cluster-aware reconstruction**: processes multi-fracture point clouds without manual boundary drawing.
- **Geometry-preserving boundary recovery**: alpha-shape topology guards prevent false bridges across voids and branches.
- **Mesh quality control**: removes poor triangles, remeshes interiors, and keeps physical boundaries fixed during smoothing.
- **Aperture-aware surfaces**: transfers aperture values from discrete nodes to reconstructed mesh vertices.
- **Quantitative validation**: measures reconstructed-surface agreement against the original failed-node cloud.
- **Sensitivity-ready configuration**: every influential parameter is collected in `ReconConfig`.

## Code map

| Component | Purpose |
| --- | --- |
| `src/fracture_recon.py` | Main reconstruction implementation and parameter model |
| `examples/run_demo.py` | Minimal end-to-end reconstruction of one XSite case |
| `data/xsite/` | 24 pre-clustered input point-cloud cases |
| `data/recon_outputs/` | 48 reconstructed surfaces in STL and VTK |
| `docs/DATASET.md` | Dataset layout and filename conventions |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python examples/run_demo.py
```

The demonstration reconstructs the `-5 MPa / 0 deg` condition and writes `outputs/demo_surface.vtk`.

## Dataset at a glance

The release contains 24 XSite point-cloud cases covering the full experimental design:

| Interlayer stress difference (MPa) | Wellbore-stress-direction angle (deg) |
| --- | --- |
| `-5`, `0`, `5`, `10` | `0`, `15`, `30`, `45`, `60`, `75` |

Each input workbook contains a decimated, clustered fracture point cloud. The paired surface release contains one STL and one VTK reconstruction for every condition.

## Reconstruction modes

`ReconConfig` exposes three mesh strategies for different analysis goals:

| Mode | Use case |
| --- | --- |
| `cull` | Fast alpha-shape triangle culling |
| `remesh` | Boundary-preserving, hole-free surface reconstruction |
| `acvd` | Uniform high-quality re-triangulation for mesh-quality studies |

## SEM validation release

`data/sem/` is reserved for SEM images, scale calibration, annotations, and acquisition metadata. The supplied project directory did not contain SEM source files, so they are intentionally not fabricated or substituted here. Add them as a subsequent versioned release when the source files and reuse permissions are ready.

## Reproducibility notes

The main dependencies are NumPy, pandas, SciPy, Shapely, PyVista, trimesh, and openpyxl. See `requirements.txt` for installation details and [docs/DATASET.md](docs/DATASET.md) for data conventions.

## Citation and license

Please add the associated manuscript citation and select an explicit license before requesting reuse by third parties. Until a license is added, the repository is public for inspection but does not grant reuse permission.
