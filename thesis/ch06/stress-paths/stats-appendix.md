# Statistical and numerical appendix

## A. Estimands and populations

This is a deterministic24-scenario sensitivity study with different supplied fracture geometries/apertures, not a randomized experiment. Facets, clusters and saved times are correlated spatial/temporal samples. No hypothesis-test p-values or sampling confidence intervals are calculated.

Main population: all native fracture facets whose centroids are within z=[−40,−20]m, fixed across time. Additional scopes: whole_all, pay_near_well_3m, pay_cluster1..5. Weights are undeformed native triangle areas. Source and spatially ordered cluster IDs are both retained. No selection on a favorable stress response is used for the main population.

For each scalar x: weighted mean=sum(A*x)/sum(A). Weighted spatial q05/q50/q95 use the inverse cumulative area distribution. Bands are spatial ranges, not uncertainty about a mean. Integral kappa=sum(A*DeltaSeff)/sum(A*Dp); eligible local kappa values require Dp>epsilon_p. `kappa_supported_integral` uses only this eligible subset. `kappa_integral` uses the full fixed cohort if its mean Dp exceeds epsilon_p. These estimands must not be substituted for one another.

Primary epsilon_p=0.05MPa; sensitivity values0.01/0.10MPa. Replicate count is not the facet count. We make no quantitative claim of pure-angle causality because geometry/aperture change with cases.

## B. Actual temporal support

Saved times:0,2,30,90,180,364,365days. Day364 is an accepted native full state from predictor_previous, with timestamp checked. No interpolated daily minima. A line between saved values only guides the eye.

| Interval/day | Mean Dp range/MPa | Eligible local area range/% at0.05MPa | Cases with finite full-cohort ratio |
| --- | --- | --- | --- |
| 0→2 | 9.80004～9.91580 | 100.000～100.000 | 24 |
| 2→30 | 0.07189～0.17141 | 73.143～99.500 | 24 |
| 30→90 | 0.00566～0.01281 | 0.000～0.120 | 0 |
| 90→180 | 0.00187～0.00560 | 0.000～0.000 | 0 |
| 180→364 | 0.00105～0.00320 | 0.000～0.000 | 0 |
| 180→365 | 0.00106～0.00321 | 0.000～0.000 | 0 |
| 364→365 | 0.00000～0.00001 | 0.000～0.000 | 0 |

The recovery amplitude is R=Sn365−min_i Sn(t_i), after requiring both initial excursion D=Sn0−min_i Sn(t_i)>0.01MPa and R>0.01MPa. This is a sampled minimum and may underestimate a true unsaved minimum. The threshold is a declared empirical screen, NOT a95% error bound. Late stress increments and terminal recovery from a minimum are separate quantities.

## C. Native stress and hydraulic fields

Compression positive. Sn is the native interface spring traction, not a tensor eigenvalue. pf is the adjacent matrix-cell mean; Seff=Sn−pf with alpha_f=1. Extracted aperture is checked against saved native aperture using Knh=1e9Pa/m, bmin=0.0005m,bmax=0.05m and source b_input. C=b^3/12. C retention=area-mean(C365)/area-mean(C0), not the cube of mean aperture ratio and not mean individual retention. Current dilation angle=0. No new constitutive laws were introduced.

`pressure_only_*` is a constitutive fixed-Sn replay. It is not mechanically equilibrated. Same-pressure mechanical results come from fresh equilibrium solutions and are separate outputs. Neither gives production-rate changes without a coupled production control.

## D. Conditional mechanical controls

Six prespecified cases:0MPa×0/30/45/75deg and−5/+10MPa×45deg. Two square-column halfwidths90/110m about(150,150)m, full native height; native-cell-centroid membership. The legacy CSV/NPZ field name `radius_m` denotes square halfwidth, NOT a circular radius. Original top traction and bottom vertical support are retained. Three horizontal rigid-body gauges are set to actual-state displacements, with their reactions checked.

The internal stiffness/Biot operators are reassembled from selected native cells, with all native fracture interfaces retained. Cutting-interface equivalent nodal forces are inferred from the actual balanced state. Forces on constrained bottom vertical DOFs are assigned to the support reaction; this convention does not affect free DOFs. Interior residual leakage must be small; it cannot be silently spread as artificial body forces.

A solves using actual equivalent interface force F_Gamma(t). B solves using F_Gamma(0), same internal p(t), same original physical top/bottom conditions and same actual committed friction history at each snapshot, allowing further native Coulomb return mapping. Consequently C_Gamma=SnA−SnB=SeffA−SeffB is a conditional static effect. B is not integrated from day0 as a counterfactual history. Additional slip is recorded; maximum=1.0348942e-05m. Reference-region sensitivity is not mesh/domain convergence.

Promotion/relief area thresholds are ±0.01MPa. Recovery/late-loading subcohorts are diagnostic response-selected subsets, not independent validation samples. They are reported alongside the fixed-cohort controls, never substituted for them.

## E. Reproducibility checks

Verification passed:24cases,203573payfacet records,24VTP exports,84A/Bstate pairs,242source hashes unchanged; six prior independent reservoir summaries matched. Algebra and native aperture/conductivity reproduction checked in the extractor; output-array hashes stored in extraction_manifest.json. NativeA maximum Sn error=4.578722113e-08MPa. B maximum relative residual=1.46308e-14; B maximum relative force/moment imbalance=9.07852e-16/1.31e-16. These are implementation/equilibrium checks, not a statistical uncertainty model.

`extraction_failure.json` preserves an early metadata-schema mismatch. The join was corrected using the geometry manifest, paths cross-checked, and all24cases subsequently completed; the current authoritative status is extraction_manifest.json and verification.json.

## F. Deliverable map

| File | Content |
|---|---|
| data/*_native_faces.npz | Native vertices, areas, normals, source/spatial clusters, pay mask,7time arrays, cumulative/stage paths and recovery |
| case_cluster_history.csv | 24×8scopes×7times=1344rows |
| interval_paths.csv | 24×8scopes×7intervals=1344rows |
| terminal_metrics.csv | 24×8scopes=192rows |
| pressure_threshold_sensitivity.csv | Local eligibility and ratio statistics at0.01/0.05/0.10MPa |
| mechanical_controls/*.npz | Same-pressure A/B states and C_Gamma on native facets |
| mechanical_controls/summary.csv | 84paired-state summaries |
| mechanical_controls/recovery_cohort_diagnostic.csv | Both response-selected facet subsets for12controls |
| vtk/*.vtp |24native fracture meshes with cell data at7times; duplicated vertices preserve facet geometry without averaging |
| figures/*.png and *.pdf |17publication figure pairs; no artificial smooth interpolation |
| verification.json |Independent algebra/source/export/mechanics verification |

## G. Interpretation boundary

Do not infer unique external-to-internal energy supply from stress colors. Do not claim all arching is removed in B. Do not treat phase coefficients with tiny pressure denominators as meaningful. Do not interpret spatial bands as95%confidence intervals,0.01MPa as certified error tolerance, C loss as production loss, or two control cut positions as original-domain convergence. A pure-angle test, path-independent alternative friction histories, full coupled production controls and full numerical convergence remain separate experiments.
