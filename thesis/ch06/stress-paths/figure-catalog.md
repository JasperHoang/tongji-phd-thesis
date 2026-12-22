# Figure catalog

17 figures, each exported as PNG and PDF. Values are native simulated data; embedded web images use display compression only. No AI-generated scientific plots.

## 01. 全年路径的三个组成量

- Figure: `f01_stress_path_decomposition`
- Source: `terminal_metrics.csv`
- Reading: 24组总法向应力均净下降，有效闭合应力均增加，κeq均小于1。孔压图采用0～10MPa范围，避免夸大末期微小压降差异。
- Purpose: Separate mechanical and pore-pressure contributions in all24 cases.
- Limit: Ratio of area means; not mean local kappa. Different geometries confound pure angle effects.
- [PNG](figures/f01_stress_path_decomposition.png) · [PDF](figures/f01_stress_path_decomposition.pdf)

## 02. 恢复面积与水力后果

- Figure: `f02_recovery_and_hydraulics`
- Source: `terminal_metrics.csv`
- Reading: 局部恢复、全年κ、导流保持率与开度下限比例不具有同一角度排序。面积权重，固定储层面集。
- Purpose: Compare cumulative paths, local recovery and hydraulic state.
- Limit: Recovery uses7 saved states and0.01MPa dual excursion/recovery screening. Floor is a constitutive cutoff.
- [PNG](figures/f02_recovery_and_hydraulics.png) · [PDF](figures/f02_recovery_and_hydraulics.pdf)

## 03. 孔压—总法向应力轨迹

- Figure: `f03_total_stress_paths`
- Source: `case_cluster_history.csv`
- Reading: 24组×5簇及面积总体。仅连接7个实际保存时刻；后期近恒定裂缝孔压下，应力仍在调整。
- Purpose: Show native pressure-normal-stress trajectories, not only terminal ratios.
- Limit: No interpolation of missing days; normalized increments refer to each face own equilibratedday0.
- [PNG](figures/f03_total_stress_paths.png) · [PDF](figures/f03_total_stress_paths.pdf)

## 04. 孔压—有效闭合应力轨迹

- Figure: `f03_effective_stress_paths`
- Source: `case_cluster_history.csv`
- Reading: 与总应力路径使用相同面集和保存时刻。孔压项解释了总应力卸载与有效闭合增载的并存。
- Purpose: Show native pressure-normal-stress trajectories, not only terminal ratios.
- Limit: No interpolation of missing days; normalized increments refer to each face own equilibratedday0.
- [PNG](figures/f03_effective_stress_paths.png) · [PDF](figures/f03_effective_stress_paths.pdf)

## 05. 累计κ的时序与空间差异

- Figure: `f04_kappa_time_spatial_bands`
- Source: `case_cluster_history.csv`
- Reading: 实线为面积积分之比；阴影为局部κ的面积加权5%～95%空间分位范围。两者是不同统计量，阴影不是95%置信区间。
- Purpose: Track cumulative closure loading and spatial heterogeneity.
- Limit: Band and line are distinct estimands: local-area quantiles versus ratio of integrated increments.
- [PNG](figures/f04_kappa_time_spatial_bands.png) · [PDF](figures/f04_kappa_time_spatial_bands.pdf)

## 06. 后期路径系数的有效支持

- Figure: `f05_late_stage_identifiability`
- Source: `interval_paths.csv`
- Reading: 180→365天局部压降大多接近零；0.05MPa门槛下24组有效面积均为0。仍可报告有量纲应力变化。
- Purpose: Check whether late interval path ratios have a meaningful pressure denominator.
- Limit: The threshold is an explicit denominator screening choice, not a95% numerical error bound.
- [PNG](figures/f05_late_stage_identifiability.png) · [PDF](figures/f05_late_stage_identifiability.pdf)

## 07. 固定总应力的本构参考

- Figure: `f06_pressure_only_constitutive_replay`
- Source: `terminal_metrics.csv`
- Reading: 24组真实导流指标均高于固定Sn的压力单独作用参考。该参考仅为开度本构重放，不是独立平衡模型。
- Purpose: Quantify the water-aperture effect of net mechanical unloading relative to a fixedSn replay.
- Limit: This replay is not mechanically equilibrated and is not a no-arching simulation; C loss is not production loss.
- [PNG](figures/f06_pressure_only_constitutive_replay.png) · [PDF](figures/f06_pressure_only_constitutive_replay.pdf)

## 08. 原生裂缝面：全年κ，层间差−5MPa

- Figure: `f07_kappa_m05_native_facets`
- Source: `data/*_native_faces.npz`
- Reading: 储层内原生面片，6种方位角；z显示比例放大。后期应力图为对称对数色标，±0.02MPa内线性；数值不变。全年κ与后期增量分别比较，不能混淆时间口径。
- Purpose: Locate local path or late stress variations on genuine3D fracture faces.
- Limit: z aspect exaggerated for visibility; fixed selection by facet centroid, no interpolation. Shared scales encompass pay-facet data; late stress uses symmetric log color with0.02MPa linear core.
- [PNG](figures/f07_kappa_m05_native_facets.png) · [PDF](figures/f07_kappa_m05_native_facets.pdf)

## 09. 原生裂缝面：180→365天总法向应力变化，层间差−5MPa

- Figure: `f07_late_total_m05_native_facets`
- Source: `data/*_native_faces.npz`
- Reading: 储层内原生面片，6种方位角；z显示比例放大。后期应力图为对称对数色标，±0.02MPa内线性；数值不变。全年κ与后期增量分别比较，不能混淆时间口径。
- Purpose: Locate local path or late stress variations on genuine3D fracture faces.
- Limit: z aspect exaggerated for visibility; fixed selection by facet centroid, no interpolation. Shared scales encompass pay-facet data; late stress uses symmetric log color with0.02MPa linear core.
- [PNG](figures/f07_late_total_m05_native_facets.png) · [PDF](figures/f07_late_total_m05_native_facets.pdf)

## 10. 原生裂缝面：全年κ，层间差0MPa

- Figure: `f07_kappa_p00_native_facets`
- Source: `data/*_native_faces.npz`
- Reading: 储层内原生面片，6种方位角；z显示比例放大。后期应力图为对称对数色标，±0.02MPa内线性；数值不变。全年κ与后期增量分别比较，不能混淆时间口径。
- Purpose: Locate local path or late stress variations on genuine3D fracture faces.
- Limit: z aspect exaggerated for visibility; fixed selection by facet centroid, no interpolation. Shared scales encompass pay-facet data; late stress uses symmetric log color with0.02MPa linear core.
- [PNG](figures/f07_kappa_p00_native_facets.png) · [PDF](figures/f07_kappa_p00_native_facets.pdf)

## 11. 原生裂缝面：180→365天总法向应力变化，层间差0MPa

- Figure: `f07_late_total_p00_native_facets`
- Source: `data/*_native_faces.npz`
- Reading: 储层内原生面片，6种方位角；z显示比例放大。后期应力图为对称对数色标，±0.02MPa内线性；数值不变。全年κ与后期增量分别比较，不能混淆时间口径。
- Purpose: Locate local path or late stress variations on genuine3D fracture faces.
- Limit: z aspect exaggerated for visibility; fixed selection by facet centroid, no interpolation. Shared scales encompass pay-facet data; late stress uses symmetric log color with0.02MPa linear core.
- [PNG](figures/f07_late_total_p00_native_facets.png) · [PDF](figures/f07_late_total_p00_native_facets.pdf)

## 12. 原生裂缝面：全年κ，层间差+5MPa

- Figure: `f07_kappa_p05_native_facets`
- Source: `data/*_native_faces.npz`
- Reading: 储层内原生面片，6种方位角；z显示比例放大。后期应力图为对称对数色标，±0.02MPa内线性；数值不变。全年κ与后期增量分别比较，不能混淆时间口径。
- Purpose: Locate local path or late stress variations on genuine3D fracture faces.
- Limit: z aspect exaggerated for visibility; fixed selection by facet centroid, no interpolation. Shared scales encompass pay-facet data; late stress uses symmetric log color with0.02MPa linear core.
- [PNG](figures/f07_kappa_p05_native_facets.png) · [PDF](figures/f07_kappa_p05_native_facets.pdf)

## 13. 原生裂缝面：180→365天总法向应力变化，层间差+5MPa

- Figure: `f07_late_total_p05_native_facets`
- Source: `data/*_native_faces.npz`
- Reading: 储层内原生面片，6种方位角；z显示比例放大。后期应力图为对称对数色标，±0.02MPa内线性；数值不变。全年κ与后期增量分别比较，不能混淆时间口径。
- Purpose: Locate local path or late stress variations on genuine3D fracture faces.
- Limit: z aspect exaggerated for visibility; fixed selection by facet centroid, no interpolation. Shared scales encompass pay-facet data; late stress uses symmetric log color with0.02MPa linear core.
- [PNG](figures/f07_late_total_p05_native_facets.png) · [PDF](figures/f07_late_total_p05_native_facets.pdf)

## 14. 原生裂缝面：全年κ，层间差+10MPa

- Figure: `f07_kappa_p10_native_facets`
- Source: `data/*_native_faces.npz`
- Reading: 储层内原生面片，6种方位角；z显示比例放大。后期应力图为对称对数色标，±0.02MPa内线性；数值不变。全年κ与后期增量分别比较，不能混淆时间口径。
- Purpose: Locate local path or late stress variations on genuine3D fracture faces.
- Limit: z aspect exaggerated for visibility; fixed selection by facet centroid, no interpolation. Shared scales encompass pay-facet data; late stress uses symmetric log color with0.02MPa linear core.
- [PNG](figures/f07_kappa_p10_native_facets.png) · [PDF](figures/f07_kappa_p10_native_facets.pdf)

## 15. 原生裂缝面：180→365天总法向应力变化，层间差+10MPa

- Figure: `f07_late_total_p10_native_facets`
- Source: `data/*_native_faces.npz`
- Reading: 储层内原生面片，6种方位角；z显示比例放大。后期应力图为对称对数色标，±0.02MPa内线性；数值不变。全年κ与后期增量分别比较，不能混淆时间口径。
- Purpose: Locate local path or late stress variations on genuine3D fracture faces.
- Limit: z aspect exaggerated for visibility; fixed selection by facet centroid, no interpolation. Shared scales encompass pay-facet data; late stress uses symmetric log color with0.02MPa linear core.
- [PNG](figures/f07_late_total_p10_native_facets.png) · [PDF](figures/f07_late_total_p10_native_facets.pdf)

## 16. 同孔压条件下的外围载荷贡献

- Figure: `f08_same_pressure_mechanical_contribution`
- Source: `mechanical_controls/summary.csv`
- Reading: 6个案例×2个控制域均给出负的末期平均CΓ：实际外围载荷演化相对初态载荷缓解闭合。阴影为面积空间范围。
- Purpose: Test how evolving exterior equivalent forces affect native fracture normal loading at identical pressure.
- Limit: Actual committed friction history is conditioned at each snapshot; not a complete alternative production history. Bands are spatial ranges, not confidence intervals.
- [PNG](figures/f08_same_pressure_mechanical_contribution.png) · [PDF](figures/f08_same_pressure_mechanical_contribution.pdf)

## 17. 力学贡献与导流指标差异

- Figure: `f09_mechanical_control_hydraulic_effect`
- Source: `mechanical_controls/summary.csv`
- Reading: 相同孔压下，平均闭合缓解对应导流保持率提高。增量以初始C为分母，单位为百分点，不是产量变化。
- Purpose: Connect controlled normal-load changes to aperture/conductivity at the same pressure.
- Limit: C remains a local conductivity diagnostic; these are not production-rate differences. Domain sizes define different reference questions.
- [PNG](figures/f09_mechanical_control_hydraulic_effect.png) · [PDF](figures/f09_mechanical_control_hydraulic_effect.pdf)
