# Dataset guide

## XSite point-cloud cases

Each case is stored at:

```text
data/xsite/stress_<stress>MPa/wsda_<angle>deg/points.xlsx
```

`stress` is the interlayer stress difference in MPa. `angle` is the wellbore-stress-direction angle in degrees. The 24 cases form a four-by-six design: `-5, 0, 5, 10 MPa` by `0, 15, 30, 45, 60, 75 deg`.

The workbook is the decimated and clustered point cloud used by `fracture_recon.load_clusters`. The release script normalizes only the file path and name; the internal columns remain as exported from the simulation workflow.

## Reconstructed surfaces

`data/recon_outputs/` contains 24 cases with both `.stl` and `.vtk` meshes. The filename convention is `s<stress>_w<angle>`; `sm5` denotes `-5 MPa`.

## SEM materials

The `data/sem/` directory is reserved for a future SEM release. Include original images, a metadata table, scale calibration, annotation protocol, and a clear statement of reuse permission when adding those data.
