# Fracture stress-path research — completed stage, 2026-11-05

浏览入口：[research_results.html](research_results.html)。完整正文：[analysis-report.md](analysis-report.md)。

本阶段完成24组原生裂缝面应力路径提取，以及6个代表案例×2个控制域×7个保存时刻的84组同孔压条件静力对照。原365天生产输入与结果保持不变。

主要结果：全年面积等效κ=0.701～0.748；局部总法向应力恢复面积3.24%～39.04%；所有12个案例/控制域组合的末期平均外围载荷贡献均为闭合缓解。后期压降过小，增量κ缺乏稳定分母，改用有量纲应力变化。

## Outputs

- `analysis-report.md`：中文研究报告、24组结果表、机制解释与未完成的独立实验。
- `stats-appendix.md`：统计量、面集、时间支持、控制域与摩擦历史说明。
- `figure-catalog.md`、`figures/`：17组PNG/PDF图件。
- `terminal_metrics.csv`、`case_cluster_history.csv`、`interval_paths.csv`：末期、逐时刻和分时段结果。
- `pressure_threshold_sensitivity.csv`：压力分母门槛敏感性。
- `data/`：24份原生裂缝面NPZ及逐例核验。
- `vtk/`：24份VTP，面片几何及7个时刻的应力、水力和路径字段。
- `mechanical_controls/`：84组A/B静力结果及平衡、复现和恢复面集诊断。
- `verification.json`、`browser_qa/verification.json`：数值与网页检查。
- `research_summary.json`：核心结果机器可读摘要。
- `task_plan.md`、`notes.md`：持续研究与上下文恢复记录。

## Reproducibility

Runtime: `C:/Python314/python.exe` with numpy/scipy/pandas/matplotlib/pyvista/pypardiso/Pillow. Frozen source batch: `G:/thesis_code/v6_layered/sensitivity_analysis/production_batch_20260910`.

1. `extract_paths.py` performs native-field extraction and source verification.
2. `mechanical_controls.py` solves conditional internal-domain static comparisons; this is a numerical solver, not just plotting.
3. `make_figures.py` produces17figure pairs and24VTP exports.
4. `verify_research.py` independently checks algebra, native/export agreement, mechanical reproduction/balance and source hashes.
5. `build_report.py` generates reports and the standaloneHTML.
6. `browser_qa.cjs` checks theHTML in an isolated headlessbrowser.

All required results already exist; rebuilding is unnecessary for browsing. Numerical verification passed24cases/84pairs and242unchanged source hashes. The earlier `extraction_failure.json` is retained as a resolved schema-join audit record, not the current status.

## Interpretation limits

Fixed geometry/aperture rotation controls, complete dynamic/frozen hydraulic production controls, dense actual output and full mesh/domain/time convergence are separate future experiments. These were not silently claimed as complete. Spatial quantiles are not sampling confidence intervals. A/Bcontrols retain actual committed friction history at each snapshot and are not independent alternative production histories. C=b³/12 is a hydraulic diagnostic, not a production-loss fraction.
