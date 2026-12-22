from pathlib import Path
import base64
import html
import io
import json
import sys
import numpy as np
import pandas as pd
from PIL import Image

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
terminal = pd.read_csv(ROOT / 'terminal_metrics.csv').query("scope == 'pay_all'").sort_values(['contrast_MPa', 'angle_deg'])
stages = pd.read_csv(ROOT / 'interval_paths.csv').query("scope == 'pay_all'")
late = stages.query('start_day == 180 and end_day == 365')
controls = pd.read_csv(ROOT / 'mechanical_controls/summary.csv')
end_controls = controls.query('day == 365')
recovery_controls = pd.read_csv(ROOT / 'mechanical_controls/recovery_cohort_diagnostic.csv')
manifest = json.loads((ROOT / 'mechanical_controls/manifest.json').read_text(encoding='utf-8'))
verification = json.loads((ROOT / 'verification.json').read_text(encoding='utf-8'))
figures = json.loads((ROOT / 'figure_manifest.json').read_text(encoding='utf-8'))
assert verification['status'] == 'passed'


def rng(series, digits=3, scale=1):
    return f'{series.min()*scale:.{digits}f}～{series.max()*scale:.{digits}f}'


def write(name, value):
    (ROOT / name).write_text(value, encoding='utf-8')


def markdown_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows])


table_headers = ['层间差/MPa', '方位角/°', 'κeq', 'ΔSn/MPa', 'ΔS′n/MPa', '恢复面积/%', 'C保持率/%', '开度下限面积/%']
table_rows = [[f'{int(r.contrast_MPa):+d}', int(r.angle_deg), f'{r.kappa_integral:.4f}', f'{r.delta_total_MPa:.3f}', f'{r.delta_effective_MPa:.3f}', f'{100*r.recovery_area_fraction:.2f}', f'{100*r.conductivity_retention:.3f}', f'{100*r.floor_area_fraction:.2f}'] for r in terminal.itertuples()]
control_headers = ['层间差/MPa', '方位角/°', 'CΓ，半宽90m/MPa', 'CΓ，半宽110m/MPa']
control_rows = []
for cid in manifest['case_ids']:
    c = end_controls[end_controls.case_id == cid].set_index('radius_m')
    control_rows.append([f'{int(c.iloc[0].contrast_MPa):+d}', int(c.iloc[0].angle_deg), f'{c.loc[90, "C_gamma_mean_MPa"]:.5f}', f'{c.loc[110, "C_gamma_mean_MPa"]:.5f}'])
replay_errors = controls.max_native_Sn_reproduction_error_MPa
reference_records = [r['referenceB'] for c in manifest['cases'] for r in c['records']]
replay_records = [r['replayA'] for c in manifest['cases'] for r in c['records']]
gain = 100*(end_controls.actual_C_retention - end_controls.reference_C_retention)
summary = {
    'date': '2026-11-05', 'status': 'verified',
    'scope': '24 native fracture-path scenarios and 84 conditional same-pressure mechanical state pairs; not a new coupled production campaign',
    'case_count': 24, 'pay_facet_records': verification['pay_facet_records'], 'days': [0, 2, 30, 90, 180, 364, 365],
    'mechanical_case_count': 6, 'control_halfwidths_m': [90, 110], 'mechanical_state_pairs': 84,
    'kappa_eq_range': [float(terminal.kappa_integral.min()), float(terminal.kappa_integral.max())],
    'total_normal_increment_range_MPa': [float(terminal.delta_total_MPa.min()), float(terminal.delta_total_MPa.max())],
    'effective_normal_increment_range_MPa': [float(terminal.delta_effective_MPa.min()), float(terminal.delta_effective_MPa.max())],
    'recovery_area_fraction_range': [float(terminal.recovery_area_fraction.min()), float(terminal.recovery_area_fraction.max())],
    'conductivity_retention_range': [float(terminal.conductivity_retention.min()), float(terminal.conductivity_retention.max())],
    'late_pressure_drop_range_MPa': [float(late.pressure_drop_MPa.min()), float(late.pressure_drop_MPa.max())],
    'all_late_support_zero_at_0p05MPa': bool((late.eligible_area_fraction == 0).all()),
    'all_twelve_mechanical_mean_contributions_negative': bool((end_controls.C_gamma_mean_MPa < 0).all()),
    'mechanical_mean_contribution_range_MPa': [float(end_controls.C_gamma_mean_MPa.min()), float(end_controls.C_gamma_mean_MPa.max())],
    'max_native_reproduction_error_MPa': float(replay_errors.max()),
    'source_files_verified_unchanged': verification['source_files_verified'],
}
write('research_summary.json', json.dumps(summary, ensure_ascii=False, indent=2))

report = f'''# 裂缝面应力路径与外围载荷作用：24组模型的后续研究结果

日期：2026-11-05。数据源：冻结的 V6 `production_batch_20260910`。本次新增的是逐面分析和条件静力对照，没有重跑或修改原始365天生产结果。

## 1. 本次解决了什么

已经把此前的裂缝应力路径定义落实到全部24组模型：逐面、逐簇、累计与分时段提取原生裂缝总法向应力、孔压、有效法向应力、水力开度及导流指标；进一步完成6个代表案例、2种控制域、7个实际保存时刻的84组同孔压力学对照。

最重要的结果是：**局部总法向应力恢复确实存在，但所选外围载荷的演化，并未在面积平均意义上增加裂缝闭合；相对于保持初始界面载荷，它反而缓解了闭合。** 因此，不能把“外围出现红色增载区”直接解释为“外围必然向裂缝内部挤压并造成闭合”。

已完成交付：17组PNG/PDF图件、24份原生裂缝面VTP、24份逐面时序NPZ、累计/分段/逐簇CSV、84组A/B静力对照及核验记录。储层固定统计面集共203,573个面片记录；这不是203,573次独立试验。

## 2. 应力路径定义及计算口径

统一压缩为正，使用V6界面本构实际计算的总法向应力 Sn。它由原生界面法向位移跳跃与弹簧关系恢复，不能以相邻基质的最小水平主应力代替，也不能直接拿一个固定方向张量分量代替弯曲裂缝面的法向应力。

对同一面片、同一时段：

```
Dp = pf(t0) - pf(t) > 0
S′n = Sn - pf                         [本批次 αf = 1]
ΔS′n = ΔSn + Dp
γn = ΔSn / Δpf = -ΔSn / Dp
κn = ΔS′n / Dp = 1 - γn = 1 + ΔSn/Dp
```

这里 pf 是模型使用的裂缝相邻基质单元压力均值。裂缝αf与基质Biot参数是不同口径。若推广到恒定αf不等于1的本构，应写κn=αf−γn；本次未修改αf。

我们提出并实施的是**面向真实裂缝几何的总法向路径—有效闭合路径诊断框架**，不是新发现有效应力定律。研究价值在于统一逐面取样、时间支持条件、空间权重与机械对照，把基质剖面的应力重分布连接到裂缝实际受力与开度变化；不作未经文献检索验证的“首次”声明。

主统计面集为面片质心位于z∈[−40,−20]m的全部原生储层裂缝面，固定面集、面积权重；另外输出完整裂缝、储层内近井3m面集及5个空间排序簇。五簇按井向空间次序编号，同时保留源簇号。

集合等效系数采用：κeq = ΣAfΔS′n,f / ΣAfDp,f。它是面积积分之比，不是局部κ的算术平均，也不是五簇不加权平均。局部统计要求Dp>0.05MPa，同时输出0.01、0.10MPa门槛敏感性；不合格值保留NaN。

## 3. 24组全年路径：总应力卸载与有效闭合增载并存

- 全年面积等效κ为 **{rng(terminal.kappa_integral, 4)}**，全部小于1。
- 平均总法向应力变化为 **{rng(terminal.delta_total_MPa, 3)} MPa**，全部净卸载。
- 平均有效法向应力变化为 **+{rng(terminal.delta_effective_MPa, 3)} MPa**，全部增加。
- 全年平均pf下降约9.99MPa，超过总法向应力的下降幅度，所以有效闭合依然加强。

因此，先前“裂缝闭合应力上升、导流指标下降”的观察与“基质/裂缝总应力平均下降”没有矛盾：它们对应不同应力量。全年总法向卸载减缓了闭合，但未抵消孔压降低造成的有效应力增量。

{markdown_table(table_headers, table_rows)}

ΔSn、ΔS′n均为第365天相对于平衡第0天的面积均值变化；C保持率是〈C365〉A/〈C0〉A。恢复面积的定义见下文。几何、缝宽随输入案例改变，表中角度变化不是排除几何差异后的纯角度因果效应。

## 4. 时间路径：后期应力调整与近零压降分母

本批次实际可用7个完整状态：**0、2、30、90、180、364、365天**。364天来自实际接受的`predictor_previous.npz`，核查了时间戳；未用插值伪造每日应力场。图中连线只连接真实保存点。

180→365天的储层裂缝平均压降仅 **{rng(late.pressure_drop_MPa, 5)} MPa**；在Dp>0.05MPa门槛下，24组逐面有效支持面积全部为0。将阈值降至0.01MPa，也只有0～2.61%的面片面积满足条件。此时强行报告后期κ会把极小分母放大成貌似很强的机制效应。

因此，本次对后期使用**ΔSn、ΔS′n、恢复幅度及对应面积比例**，并明确显示路径系数的支持面积。κ缺失表示该时段无法稳定按压降参数化，不表示应力增量为0。ΣAfDp足够大的集合系数与逐面支持系数分别保留，不能混用。

沿pf—Sn轨迹观察，前期压降很快，后期pf变化很小而Sn仍调整。可将其描述为“早期压降主导、后期近恒定裂缝孔压下的力学调整”。这不意味着全储层孔压已停止扩散，也不等于已经识别出后期调整的唯一来源。

## 5. 局部恢复有多大、在哪里

逐面定义：R=Sn(365)−min Sn(ti)，D=Sn(0)−min Sn(ti)。同时要求R>0.01MPa、D>0.01MPa，剔除单纯单调增载或极小波动。

24组满足条件的储层裂缝面积比例为 **{rng(terminal.recovery_area_fraction, 2, 100)}%**；这些恢复面片内部的面积平均恢复幅度为 **{rng(terminal.normal_recovery_mean_candidates_MPa, 3)} MPa**。这是局部恢复，不要求恢复到初始应力，更不意味着整簇或整区平均恢复。24组180→365天整体平均ΔSn仍为负。

三维图直接绘制原生面片。全年κ图与后期ΔSn图分开，后期红色表示180→365天的总法向增载，不是全年净增载。色标使用对称对数以辨认小幅增长，±0.02MPa内线性，原始数值不变。z方向显示比例有所放大，实际坐标与导出网格不变。

由于只有7个保存状态，R是**已采样时刻的恢复幅度**，可能低估未保存时刻的真实谷值至末值幅度；不能精确给出每天的转折时间。0.01MPa是经验筛选门槛，不是95%误差置信上界。既有初态重复求解只能排查初始重复性，仍不替代完整时程/网格/边界收敛试验。

## 6. 同孔压力学对照：外围载荷的作用方向

### 6.1 对照问题和操作

预选案例为0MPa层间差的0°、30°、45°、75°，以及−5MPa和+10MPa的45°。从原生四面体网格选取以(150,150)m为中心、水平半宽90m/110m、贯穿原模型高度的方柱控制域；两个半宽不是圆形半径。以单元质心筛选导致控制面沿原网格呈离散边界。

在每个控制域重新装配内部四面体刚度、Biot项和原生裂缝界面，保留原始顶面载荷、底部竖向约束；使用三个水平刚体约束消除平移/转动零模，并核查其反力可忽略。所有裂缝及其相邻单元均在域内。并非截取全域刚度矩阵的主子块来冒充独立子域刚度。

- **A：实际界面载荷重放。** 由原始平衡解恢复切割控制面等效节点力，再实际求解子域；检查能否复现原始裂缝应力。
- **B：初态界面载荷参考。** 保持该时刻完整内部孔压场与A相同，仅把切割控制面的节点载荷替换为第0天值，重新求解力学平衡。

比较量 CΓ = Sn,A−Sn,B；因pf相同，也等于S′n,A−S′n,B。CΓ>0表示实际外围载荷演化相对初态参考促进闭合，CΓ<0表示缓解闭合。

两个解均以该时刻实际已提交的摩擦滑移历史为条件，B允许原生Coulomb返回映射产生进一步滑移。这是**给定生产历史状态的静力条件对照**，不是从0天开始独立演化的另一条365天生产历史，也不能叫“去掉全部应力拱”的模型。

### 6.2 所有预选结果

{markdown_table(control_headers, control_rows)}

12个“案例×控制域”组合的面积平均CΓ均为负。以|CΓ|>0.01MPa筛选，第365天 **{rng(end_controls.closure_relieved_area_fraction, 2, 100)}%** 的储层裂缝面积表现为闭合缓解；极少数局部面片可表现为促进闭合，不能写“每个面片均缓解”。

进一步仅筛选原始解中出现恢复的面片，或者180→365天总法向应力增大的面片，两类面集在全部12个对照中的面积平均CΓ仍为负，且其180→365天CΓ变化也为负。这表明：**在此控制面和历史条件下，外围载荷演化并不是这些恢复面片平均增载的正向驱动。** 恢复更需要从控制域内部压力扩散、几何约束和裂缝间载荷重分配中继续定位，当前不能把后者写成已证实来源。

两个控制域给出的幅值不同而符号一致。它们回答的是两种切割位置下的条件贡献，因此这是控制区域选择敏感性，不是数值网格收敛，也不是唯一不变的“应力拱强度”。

### 6.3 这如何修正应力拱的解释

此前基质水平剖面显示耗竭区卸载和外围弱降压围岩增载，与承载转移相容。现在的裂缝面控制对照说明，外围岩体承担更多载荷可以同时伴随内部裂缝卸载：**外围增载、内部卸载及部分位置的迟后恢复可以共存。** 空间外围红区本身不能决定裂缝局部法向应力的变化符号。

“应力能量补充”也不宜直接作为结果描述。本次没有闭合控制体机械功/能量通量预算，不能由应力云图颜色推断能量输运方向。论文可使用“非局部孔弹性应力重分布”“载荷转移”及“条件外部载荷贡献”。

## 7. 路径如何连到开度和导流指标

按冻结V6本构逐面核算：

```
b = clip[b_input − ΔS′n × 10^6 / Knh, bmin, bmax]
Knh = 10^9 Pa/m; bmin = 0.0005 m; bmax = 0.05 m
C = b^3/12
```

当前扩容角为0。这里C是平行板导流诊断量；实际V6裂缝跨面参数采用b²/12，与独立裂缝面内输送方程不同。模型使用分布式井指数、油水流动，不能把本结果直接称为气相产能损失。

24组最终〈C〉/〈C0〉为 **{rng(terminal.conductivity_retention, 3, 100)}%**；触及0.5mm开度下限的面积比例为 **{rng(terminal.floor_area_fraction, 2, 100)}%**。因此同一κ水平可能对应很不一样的导流保持率：初始缝宽、空间分布和下限截断都参与决定结果。

本次完成两层对照：

1. **固定Sn的本构重放：** 只将真实Dp代入、固定总法向应力不变。24组真实C均高于这一压力单独作用参考，说明全年总法向卸载缓解了压力降低导致的闭合。该参考不满足独立力学平衡，只能称本构诊断。
2. **同孔压静力A/B对照：** 外围实际载荷使C保持率比初态载荷参考提高 **{rng(gain, 4)} 个百分点**，以各案例初始〈C0〉为分母。它是局部水力参数差异，不是采收率差异，也不能当作上述本构重放的全部差异。

尚未进行动态开度与冻结水力参数的完整耦合生产对照，因此不能给出“应力拱导致多少百分比减产”。本次没有为得到期望趋势而改变输入、物性、应力或开度规则。

## 8. 数值核验与证据等级

- 24组逐面代数关系、同源孔压、实际开度/导流字段交叉核算通过；6个−5MPa案例与先前独立储层汇总一致。
- 24份VTP的原生面片顶点和关键字段与NPZ逐值核对；原始242个源文件哈希未变化。
- 同孔压A重放最大原生法向应力误差 **{replay_errors.max():.3e} MPa**。
- B最大相对平衡残差 **{max(r['residual'] for r in reference_records):.3e}**；最大相对合力不平衡 **{max(r['force_balance_relative'] for r in reference_records):.3e}**。
- B最大水平刚体约束反力 **{max(r['maximum_horizontal_gauge_reaction_N'] for r in reference_records):.5f} N**；A最大反力4.41N，但相对载荷仅1.43×10⁻¹²。两者均未靠显著人工横向支撑产生比较结果。
- B最大额外滑移 **{max(r['maximum_additional_slip_m'] for r in reference_records):.3e} m**，体现其为条件静力解，不能忽略历史依赖。

这些检查支持实现一致性和静力平衡，不构成全生产过程数值误差置信区间。空间面片/五簇/时间点都不是独立试验；图中阴影采用面积加权5%～95%空间分位范围，不标95%置信区间。

## 9. 可用的论文结论与尚未解决的问题

可以陈述：

> 在当前24组真实裂缝几何—层间应力组合中，全年裂缝有效闭合路径由孔压下降主导，面积等效路径系数为0.701～0.748。总法向应力整体卸载与局部迟后恢复并存。后期裂缝孔压变化不足以稳定定义增量路径系数，应结合有量纲应力变化与恢复面积评价。代表案例的同孔压静力对照表明，外围载荷演化对裂缝面的面积平均作用为闭合缓解，而非普遍的向内增载；这一作用方向在两种控制域中一致。

该结论支持把研究主线调整为：**裂缝几何相关的耗竭与载荷重分布，如何形成空间非均一、分阶段可辨识的有效闭合路径，以及开度下限如何调制其水力后果。** 这是可继续发展的研究贡献候选，尚未声称唯一或首次。

剩余独立实验及其判据：

- **后期恢复来源：** 对内部压力分区进行同孔压/分区冻结控制，并处理摩擦非线性交互项；判别哪些内部区域的变化能正向解释恢复面片，而不是预设外围红区为来源。
- **纯方位因果：** 同一裂缝几何、缝宽、簇距、网格尺度在原地应力坐标系中旋转，保持生产控制一致；现有24组输入不能替代这一控制。
- **产量反馈：** 对相同案例进行动态与冻结水力参数的完整耦合生产对照，比较产率与累产；先明确V6跨面水力参数与面内导流的物理范围。
- **时间/网格/外边界收敛：** 更密集保存真实解、至少多级网格/扩大域比较，并根据噪声上界修订恢复门槛。当前控制域90/110m比较不属于扩大原模拟域。

以上未做的项目明确保留，不伪装为本次已完成实验。完整数据、方法和原始图件均在本目录；网页入口为`research_results.html`。
'''
write('analysis-report.md', report)

stage_rows = []
for (lo, hi), df in stages.groupby(['start_day', 'end_day'], sort=True):
    stage_rows.append([f'{lo}→{hi}', rng(df.pressure_drop_MPa, 5), rng(df.eligible_area_fraction, 3, 100), int(df.kappa_integral.notna().sum())])
appendix = f'''# Statistical and numerical appendix

## A. Estimands and populations

This is a deterministic24-scenario sensitivity study with different supplied fracture geometries/apertures, not a randomized experiment. Facets, clusters and saved times are correlated spatial/temporal samples. No hypothesis-test p-values or sampling confidence intervals are calculated.

Main population: all native fracture facets whose centroids are within z=[−40,−20]m, fixed across time. Additional scopes: whole_all, pay_near_well_3m, pay_cluster1..5. Weights are undeformed native triangle areas. Source and spatially ordered cluster IDs are both retained. No selection on a favorable stress response is used for the main population.

For each scalar x: weighted mean=sum(A*x)/sum(A). Weighted spatial q05/q50/q95 use the inverse cumulative area distribution. Bands are spatial ranges, not uncertainty about a mean. Integral kappa=sum(A*DeltaSeff)/sum(A*Dp); eligible local kappa values require Dp>epsilon_p. `kappa_supported_integral` uses only this eligible subset. `kappa_integral` uses the full fixed cohort if its mean Dp exceeds epsilon_p. These estimands must not be substituted for one another.

Primary epsilon_p=0.05MPa; sensitivity values0.01/0.10MPa. Replicate count is not the facet count. We make no quantitative claim of pure-angle causality because geometry/aperture change with cases.

## B. Actual temporal support

Saved times:0,2,30,90,180,364,365days. Day364 is an accepted native full state from predictor_previous, with timestamp checked. No interpolated daily minima. A line between saved values only guides the eye.

{markdown_table(['Interval/day', 'Mean Dp range/MPa', 'Eligible local area range/% at0.05MPa', 'Cases with finite full-cohort ratio'], stage_rows)}

The recovery amplitude is R=Sn365−min_i Sn(t_i), after requiring both initial excursion D=Sn0−min_i Sn(t_i)>0.01MPa and R>0.01MPa. This is a sampled minimum and may underestimate a true unsaved minimum. The threshold is a declared empirical screen, NOT a95% error bound. Late stress increments and terminal recovery from a minimum are separate quantities.

## C. Native stress and hydraulic fields

Compression positive. Sn is the native interface spring traction, not a tensor eigenvalue. pf is the adjacent matrix-cell mean; Seff=Sn−pf with alpha_f=1. Extracted aperture is checked against saved native aperture using Knh=1e9Pa/m, bmin=0.0005m,bmax=0.05m and source b_input. C=b^3/12. C retention=area-mean(C365)/area-mean(C0), not the cube of mean aperture ratio and not mean individual retention. Current dilation angle=0. No new constitutive laws were introduced.

`pressure_only_*` is a constitutive fixed-Sn replay. It is not mechanically equilibrated. Same-pressure mechanical results come from fresh equilibrium solutions and are separate outputs. Neither gives production-rate changes without a coupled production control.

## D. Conditional mechanical controls

Six prespecified cases:0MPa×0/30/45/75deg and−5/+10MPa×45deg. Two square-column halfwidths90/110m about(150,150)m, full native height; native-cell-centroid membership. The legacy CSV/NPZ field name `radius_m` denotes square halfwidth, NOT a circular radius. Original top traction and bottom vertical support are retained. Three horizontal rigid-body gauges are set to actual-state displacements, with their reactions checked.

The internal stiffness/Biot operators are reassembled from selected native cells, with all native fracture interfaces retained. Cutting-interface equivalent nodal forces are inferred from the actual balanced state. Forces on constrained bottom vertical DOFs are assigned to the support reaction; this convention does not affect free DOFs. Interior residual leakage must be small; it cannot be silently spread as artificial body forces.

A solves using actual equivalent interface force F_Gamma(t). B solves using F_Gamma(0), same internal p(t), same original physical top/bottom conditions and same actual committed friction history at each snapshot, allowing further native Coulomb return mapping. Consequently C_Gamma=SnA−SnB=SeffA−SeffB is a conditional static effect. B is not integrated from day0 as a counterfactual history. Additional slip is recorded; maximum={max(r['maximum_additional_slip_m'] for r in reference_records):.8g}m. Reference-region sensitivity is not mesh/domain convergence.

Promotion/relief area thresholds are ±0.01MPa. Recovery/late-loading subcohorts are diagnostic response-selected subsets, not independent validation samples. They are reported alongside the fixed-cohort controls, never substituted for them.

## E. Reproducibility checks

Verification passed:24cases,203573payfacet records,24VTP exports,84A/Bstate pairs,242source hashes unchanged; six prior independent reservoir summaries matched. Algebra and native aperture/conductivity reproduction checked in the extractor; output-array hashes stored in extraction_manifest.json. NativeA maximum Sn error={replay_errors.max():.10g}MPa. B maximum relative residual={max(r['residual'] for r in reference_records):.6g}; B maximum relative force/moment imbalance={max(r['force_balance_relative'] for r in reference_records):.6g}/{max(r['moment_balance_relative'] for r in reference_records):.6g}. These are implementation/equilibrium checks, not a statistical uncertainty model.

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
'''
write('stats-appendix.md', appendix)

CAPTIONS = {
    'f01_stress_path_decomposition': ('全年路径的三个组成量', '24组总法向应力均净下降，有效闭合应力均增加，κeq均小于1。孔压图采用0～10MPa范围，避免夸大末期微小压降差异。'),
    'f02_recovery_and_hydraulics': ('恢复面积与水力后果', '局部恢复、全年κ、导流保持率与开度下限比例不具有同一角度排序。面积权重，固定储层面集。'),
    'f03_total_stress_paths': ('孔压—总法向应力轨迹', '24组×5簇及面积总体。仅连接7个实际保存时刻；后期近恒定裂缝孔压下，应力仍在调整。'),
    'f03_effective_stress_paths': ('孔压—有效闭合应力轨迹', '与总应力路径使用相同面集和保存时刻。孔压项解释了总应力卸载与有效闭合增载的并存。'),
    'f04_kappa_time_spatial_bands': ('累计κ的时序与空间差异', '实线为面积积分之比；阴影为局部κ的面积加权5%～95%空间分位范围。两者是不同统计量，阴影不是95%置信区间。'),
    'f05_late_stage_identifiability': ('后期路径系数的有效支持', '180→365天局部压降大多接近零；0.05MPa门槛下24组有效面积均为0。仍可报告有量纲应力变化。'),
    'f06_pressure_only_constitutive_replay': ('固定总应力的本构参考', '24组真实导流指标均高于固定Sn的压力单独作用参考。该参考仅为开度本构重放，不是独立平衡模型。'),
    'f08_same_pressure_mechanical_contribution': ('同孔压条件下的外围载荷贡献', '6个案例×2个控制域均给出负的末期平均CΓ：实际外围载荷演化相对初态载荷缓解闭合。阴影为面积空间范围。'),
    'f09_mechanical_control_hydraulic_effect': ('力学贡献与导流指标差异', '相同孔压下，平均闭合缓解对应导流保持率提高。增量以初始C为分母，单位为百分点，不是产量变化。'),
}
for f in figures:
    if f['name'].startswith('f07_'):
        kind = '全年κ' if '_kappa_' in f['name'] else '180→365天总法向应力变化'
        contrast = next(k for k in ['m05', 'p00', 'p05', 'p10'] if f'_{k}_' in f['name'])
        value = {'m05': '−5', 'p00': '0', 'p05': '+5', 'p10': '+10'}[contrast]
        CAPTIONS[f['name']] = (f'原生裂缝面：{kind}，层间差{value}MPa', '储层内原生面片，6种方位角；z显示比例放大。后期应力图为对称对数色标，±0.02MPa内线性；数值不变。全年κ与后期增量分别比较，不能混淆时间口径。')

catalog = ['# Figure catalog', '', '17 figures, each exported as PNG and PDF. Values are native simulated data; embedded web images use display compression only. No AI-generated scientific plots.', '']
for i, f in enumerate(figures, 1):
    title, caption = CAPTIONS[f['name']]
    catalog += [f'## {i:02d}. {title}', '', f'- Figure: `{f["name"]}`', f'- Source: `{f["source"]}`', f'- Reading: {caption}', f'- Purpose: {f["purpose"]}', f'- Limit: {f["caveat"]}', f'- [PNG](figures/{f["name"]}.png) · [PDF](figures/{f["name"]}.pdf)', '']
write('figure-catalog.md', '\n'.join(catalog))

ASSETS = {}
for f in figures:
    name = f['name']
    path = ROOT / 'figures' / f'{name}.png'
    with Image.open(path) as im:
        im = im.convert('RGB')
        im.thumbnail((2400, 2400))
        buff = io.BytesIO()
        im.save(buff, 'WEBP', quality=91, method=6)
    ASSETS[name] = {'src': 'data:image/webp;base64,' + base64.b64encode(buff.getvalue()).decode(), 'title': CAPTIONS[name][0], 'caption': CAPTIONS[name][1], 'png': path.as_uri(), 'pdf': path.with_suffix('.pdf').as_uri()}


def figure_box(name, box_id='', selector=''):
    asset = ASSETS[name]
    return f'''<figure class="figure" data-name="{name}" id="{box_id}">{selector}<button class="image-button" aria-label="放大：{html.escape(asset['title'])}"><img src="{asset['src']}" alt="{html.escape(asset['title'])}" loading="lazy"></button><figcaption><strong>{html.escape(asset['title'])}</strong><p>{html.escape(asset['caption'])}</p><a class="png-link" href="{asset['png']}" target="_blank">原图 PNG</a><a class="pdf-link" href="{asset['pdf']}" target="_blank">矢量 PDF</a><span>点击图件放大</span></figcaption></figure>'''


def table_html(headers, rows, row_attributes=None):
    result = '<div class="table-wrap"><table><thead><tr>' + ''.join(f'<th>{html.escape(h)}</th>' for h in headers) + '</tr></thead><tbody>'
    for i, row in enumerate(rows):
        attr = '' if row_attributes is None else row_attributes[i]
        result += f'<tr {attr}>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in row) + '</tr>'
    return result + '</tbody></table></div>'


options = lambda pairs: ''.join(f'<option value="{v}">{html.escape(t)}</option>' for v, t in pairs)
path_selector = '<div class="toolbar"><label>选择应力量 <select id="path-select">' + options([('f03_total_stress_paths', '总法向应力路径'), ('f03_effective_stress_paths', '有效闭合应力路径')]) + '</select></label></div>'
native_selector = '<div class="toolbar"><label>变量 <select id="native-kind">' + options([('late_total', '后期总法向应力增量'), ('kappa', '全年有效闭合路径 κ')]) + '</select></label><label>层间应力差 <select id="native-contrast">' + options([('p00', '0 MPa'), ('m05', '−5 MPa'), ('p05', '+5 MPa'), ('p10', '+10 MPa')]) + '</select></label></div>'
all_table = table_html(table_headers, table_rows, [f'data-contrast="{int(r.contrast_MPa)}"' for r in terminal.itertuples()])

template = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>裂缝应力路径 · 研究结果 02</title>
<meta name="description" content="24组原生裂缝路径与84组同孔压力学对照：后期恢复、外围载荷及导流指标的实证结果。">
<style>
:root{--ink:#183238;--green:#17695f;--muted:#64736e;--paper:#f6f5ef;--line:#d3dcd4;--rust:#a64c2e;--soft:#e6eee8}*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:28px}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.9 "Microsoft YaHei",system-ui,sans-serif}a{color:var(--green);text-underline-offset:4px}button,select{font:inherit;color:inherit}button,select{cursor:pointer}a:focus-visible,button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #b77c24;outline-offset:4px}.skip{position:absolute;left:20px;top:-80px;background:white;padding:12px;z-index:4}.skip:focus{top:10px}.layout{max-width:1580px;display:grid;grid-template-columns:205px minmax(0,1fr);gap:50px;margin:auto;padding:0 44px 0 26px}.rail{height:100vh;position:sticky;top:0;border-right:1px solid var(--line);padding:35px 22px 25px 0;display:flex;flex-direction:column}.brand{font:38px Georgia,serif;letter-spacing:-.04em}.brand small{display:block;font:11px/1.8 system-ui;letter-spacing:.15em;margin-top:9px;color:var(--green)}nav{display:grid;gap:10px;margin-top:38px}nav a{font-size:13px;text-decoration:none;color:var(--muted);padding:5px 0;border-right:3px solid transparent}nav a.active{color:var(--green);border-color:var(--green)}.rail-bottom{margin-top:auto;font-size:11px;color:var(--muted);line-height:1.8}.plain-btn{background:transparent;border:1px solid #9daea4;padding:7px 12px;font-size:12px;margin-top:15px}main{min-width:0}.hero{padding:62px 0 34px;border-bottom:1px solid var(--ink)}.eyebrow{letter-spacing:.14em;color:var(--green);font-size:11px;font-weight:700;text-transform:uppercase}.hero h1{font:600 clamp(33px,3.4vw,53px)/1.4 "Noto Serif SC","SimSun",serif;margin:24px 0}.hero h1 em{color:var(--green);font-style:normal}.deck{font-size:18px;max-width:850px;color:#405652}.issue{font-size:12px;color:var(--muted)}.metrics{display:grid;grid-template-columns:repeat(4,1fr);border-top:1px solid var(--line);margin-top:26px;padding-top:24px;gap:24px}.metric strong{display:block;font:35px/1.2 Georgia,serif}.metric small{display:block;font-size:11px;color:var(--muted);margin-top:9px}.section{padding:50px 0;border-bottom:1px solid var(--line)}.section-head{display:flex;align-items:baseline;gap:20px;margin:0 0 24px}.section-head span{font:28px Georgia,serif;color:#8aa397}.section-head h2{font:600 29px/1.4 "SimSun",serif;margin:0}.section p{max-width:990px}h3{font-size:19px;margin:28px 0 12px}p{margin:0 0 16px}.lead{font-size:18px}.callout{background:var(--soft);border-left:3px solid var(--green);padding:21px 25px;margin:25px 0}.callout p:last-child{margin-bottom:0}.callout.rust{background:#f2e8dd;border-color:var(--rust)}.callout.rust strong{color:var(--rust)}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:26px;margin:28px 0}.card{border-top:2px solid var(--green);padding-top:16px}.card strong{display:block;font:29px Georgia,serif;color:var(--green);margin-bottom:12px}.card p{font-size:13px;color:var(--muted)}.equation{background:#fffefa;border:1px solid var(--line);padding:22px 27px;margin:22px 0;font:22px/1.9 Georgia,"SimSun",serif}.equation small{display:block;font:12px/1.8 "Microsoft YaHei",sans-serif;color:var(--muted);margin-top:8px}.figure{margin:25px 0;background:white;border:1px solid var(--line)}.image-button{display:block;border:0;padding:10px;background:white;width:100%}.image-button img{display:block;width:100%;height:auto}figcaption{padding:15px 20px;border-top:1px solid var(--line);font-size:12px;color:var(--muted)}figcaption strong{font-size:14px;color:var(--ink)}figcaption p{margin:5px 0 8px}figcaption a{margin-right:20px}figcaption span{float:right;color:#87958b}.toolbar{display:flex;gap:20px;flex-wrap:wrap;padding:13px 18px;border-bottom:1px solid var(--line);background:#edf0e8}.toolbar label{font-size:12px;display:flex;align-items:center;gap:10px}.toolbar select{border:1px solid #a5b6aa;background:#fffefa;font-size:12px;padding:6px 11px;max-width:100%}.table-wrap{overflow:auto;border-top:1px solid var(--ink);margin:20px 0}table{border-collapse:collapse;width:100%;font-size:12px;line-height:1.8;font-variant-numeric:tabular-nums}th,td{padding:11px 12px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th{background:#ecefe7;color:var(--muted);font-size:11px}th:first-child,td:first-child{text-align:left}tbody tr:hover{background:#e6eee7}tr[hidden]{display:none}.small{font-size:12px;color:var(--muted)}.steps{counter-reset:step;display:grid;grid-template-columns:1fr 1fr;gap:26px;margin:25px 0}.step{border-top:1px solid var(--line);padding:15px 0 0 44px;position:relative}.step:before{counter-increment:step;content:counter(step,decimal-leading-zero);position:absolute;top:14px;left:0;font:24px Georgia,serif;color:var(--green)}.step h3{font-size:16px;margin:0 0 9px}.step p{font-size:13px;color:var(--muted)}.label{background:#e0eae0;color:var(--green);padding:4px 8px;font-size:10px}.label.pending{background:#f3e7da;color:var(--rust)}details{border-top:1px solid var(--line);padding-top:16px;margin:24px 0}summary{font-size:14px;cursor:pointer}.files{display:grid;grid-template-columns:1fr 1fr;gap:18px 28px;margin:20px 0}.file{border-top:1px solid var(--line);padding-top:12px}.file a{font-size:14px}.file p{font-size:12px;color:var(--muted);margin:6px 0}.foot{display:flex;justify-content:space-between;gap:20px;font-size:11px;color:var(--muted);padding:25px 0 45px}.status{display:inline-block;font-size:11px;margin-left:8px;color:var(--green)}.modal{padding:0;border:0;width:1500px;max-width:96vw;max-height:94vh}.modal::backdrop{background:#10272de0}.modal-top{background:#eaf0e9;display:flex;justify-content:space-between;gap:20px;align-items:center;padding:12px 17px;font-size:12px;position:sticky;top:0}.modal-top button{background:var(--ink);color:white;border:0;padding:6px 12px;font-size:12px}.modal-body{padding:10px;max-height:81vh;overflow:auto}.modal-body img{width:100%;display:block}.modal.zoom .modal-body img{width:auto;max-width:none}.modal-actions{display:flex;gap:10px;flex-wrap:wrap}.quote{border-left:2px solid #a4b7a9;padding-left:25px;font-family:"SimSun",serif;font-size:18px;line-height:2.1}noscript{display:block;padding:15px;background:#f8e8c7}
@media(max-width:1100px){.layout{grid-template-columns:170px minmax(0,1fr);gap:30px;padding:0 26px 0 20px}.hero h1{font-size:39px}.cards{gap:18px}.metrics{gap:14px}.metric strong{font-size:29px}}
@media(max-width:800px){.layout{display:block;padding:0 20px}.rail{position:static;height:auto;border-right:0;border-bottom:1px solid var(--line);padding:20px 0 10px}.brand{font-size:26px;display:flex;gap:18px;align-items:center}.brand small{margin:0;font-size:10px}.rail-bottom{display:none}nav{display:flex;overflow-x:auto;gap:20px;margin:18px 0 0}nav a{white-space:nowrap;border:0}.hero{padding-top:32px}.hero h1{font-size:36px}.deck{font-size:16px}.section{padding:36px 0}.section-head h2{font-size:26px}.cards{grid-template-columns:1fr}.card{padding-top:12px}.card strong{font-size:25px}.steps{gap:20px}.equation{font-size:20px}.metric strong{font-size:27px}}
@media(max-width:520px){.layout{padding:0 15px}.hero h1{font-size:30px}.metrics{grid-template-columns:1fr 1fr;gap:22px}.section-head{gap:14px}.section-head h2{font-size:24px}.section-head span{font-size:24px}.steps,.files{grid-template-columns:1fr}.toolbar label{display:block;width:100%}.toolbar select{display:block;width:100%;margin-top:5px}.image-button{padding:2px}figcaption{padding:12px}figcaption span{display:none}.equation{padding:17px;font-size:18px}.callout{padding:17px}.modal-top{align-items:start}.modal-top>span{max-width:45%}.foot{display:block}.quote{padding-left:17px;font-size:16px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
@media print{@page{size:A4;margin:15mm}body{background:white;font-size:10pt}.layout{display:block;padding:0}.rail,.skip,.toolbar,.modal,.plain-btn{display:none!important}.hero{padding:0 0 20px}.hero h1{font-size:27pt}.deck{font-size:12pt}.section{padding:25px 0}.section-head h2{font-size:20pt}.figure,.callout,.equation{break-inside:avoid}.image-button img{max-height:180mm;object-fit:contain}.table-wrap{overflow:visible}table{font-size:8pt}th,td{padding:5px}.section-head,h3{break-after:avoid}.files{grid-template-columns:1fr 1fr}figcaption a,figcaption span{display:none}.foot{font-size:8pt}.figure{margin:15px 0}tr[hidden]{display:table-row!important}}
</style></head><body><a class="skip" href="#main">跳到正文</a><div class="layout"><aside class="rail"><div class="brand">V6 / 02<small>FRACTURE STRESS PATH<br>RESEARCH RESULTS</small></div><nav aria-label="目录"><a href="#findings" class="active">01　主要发现</a><a href="#definition">02　裂缝应力路径</a><a href="#time">03　时间与空间图谱</a><a href="#mechanics">04　同孔压力学对照</a><a href="#hydraulics">05　开度与导流后果</a><a href="#claims">06　研究结论与边界</a><a href="#data">07　数据与核验</a></nav><div class="rail-bottom">更新：2026.11.05<br>原生产批次：2026.09.10<br>24组逐面提取 + 84组静力对照<br><button class="plain-btn" id="print">打印 / 保存 PDF</button><p style="margin-top:20px">可离线浏览<br>图件可切换、点击放大</p></div></aside><main id="main">
<header class="hero"><p class="eyebrow">From fracture stress paths to a testable mechanical contribution</p><h1>局部应力恢复之后<br><em>外围载荷究竟怎样影响裂缝？</em></h1><p class="deck">我们已将应力路径定义落实到24组原生裂缝面，并完成同孔压力学对照。结果确认了局部恢复，也修正了“外围增载必然向内挤压”的解释。</p><p class="issue">真实模拟数据 · 压缩为正 · 固定面集与面积权重 · 保留原始生产结果</p><div class="metrics"><div class="metric"><strong>24</strong><small>组完整逐面 / 逐簇图谱</small></div><div class="metric"><strong>203,573</strong><small>个储层裂缝面片记录</small></div><div class="metric"><strong>7</strong><small>个实际保存状态</small></div><div class="metric"><strong>84</strong><small>组同孔压 A/B 静力对照</small></div></div></header>
<noscript>正文与默认图件可以直接阅读。切换图件、筛选表格和放大需要JavaScript。</noscript>
<section class="section" id="findings"><div class="section-head"><span>01</span><h2>三条可以直接读出的结果</h2></div><div class="cards"><div class="card"><strong>0.701–0.748</strong><p>24组全年面积等效κ均小于1。总法向应力卸载，同时有效闭合应力仍增加约7.01～7.48MPa。</p></div><div class="card"><strong>3.24–39.04%</strong><p>储层裂缝面积发生采样可见的局部总应力恢复；并不代表整簇或整个区域平均回升。</p></div><div class="card"><strong>C<sub>Γ</sub> &lt; 0</strong><p>6案例×2控制域的末期平均机械贡献均为负。相对初态界面载荷，实际外围载荷演化缓解闭合。</p></div></div><div class="callout rust"><p><strong>关键修正：</strong>外围围岩变红与内部裂缝局部恢复可以同时出现，但两者的因果方向不能由颜色决定。本次对照没有支持“外围载荷演化普遍促使裂缝闭合”，却提供了可复核的平均卸载贡献。</p></div>{{F01}}
<details><summary>查看24组第365天指标表 <span class="status">按层间差筛选</span></summary><div class="toolbar"><label>层间应力差 <select id="table-filter"><option value="all">全部24组</option><option value="-5">−5 MPa</option><option value="0">0 MPa</option><option value="5">+5 MPa</option><option value="10">+10 MPa</option></select></label><span id="row-count" class="small">24组</span></div><div id="case-table">{{CASE_TABLE}}</div><p class="small">κeq为面积积分之比。C保持率为〈C365〉/〈C0〉；恢复面积同时要求曾下降和此后恢复均超过0.01MPa。不同案例几何与初始缝宽也在变化。</p></details></section>
<section class="section" id="definition"><div class="section-head"><span>02</span><h2>我们已经落地的裂缝面应力路径</h2></div><p>每个原生裂缝面都有自己的法向、总法向应力S<sub>n</sub>和孔压p<sub>f</sub>。它们共同决定有效闭合应力S′<sub>n</sub>。基质最小水平主应力负责描述岩体承载变化，不能替代所有弯曲裂缝面的法向应力。</p><div class="equation">D<sub>p</sub> = p<sub>f,0</sub> − p<sub>f</sub> &gt; 0<br>ΔS′<sub>n</sub> = ΔS<sub>n</sub> + D<sub>p</sub><br>κ<sub>n</sub> = ΔS′<sub>n</sub> / D<sub>p</sub> = 1 − γ<sub>n</sub><small>γn = ΔSn/Δpf；本批次αf=1。累计与分段使用同一公式、不同起止时刻。面积等效κeq = ΣAfΔS′n,f / ΣAfDp,f。</small></div><p>这是一套面向真实裂缝几何的<strong>“总法向路径—有效闭合路径—水力后果”诊断框架</strong>。贡献在统一口径并通过对照检验解释，而不是把有效应力恒等式本身声称为新物理定律。</p><p class="small">主统计域：固定原生面片质心z∈[−40,−20]m。完整裂缝、近井3m与五簇分别另表保存。局部κ要求Dp&gt;0.05MPa，并检查0.01/0.10MPa门槛。</p>{{F04}}</section>
<section class="section" id="time"><div class="section-head"><span>03</span><h2>分阶段描述，比一个全年系数更完整</h2></div><p>本次读取的实际时刻是<strong>0、2、30、90、180、364、365天</strong>。前期裂缝孔压迅速下降；后期裂缝孔压接近稳定，法向应力仍继续变化。压力—应力路径与时间曲线一起才能反映这一过程。</p>{{PATH_FIG}}<div class="callout"><p><strong>后期不强算κ：</strong>180→365天平均裂缝压降仅0.00106～0.00321MPa。在0.05MPa门槛下，24组逐面有效支持面积均为0。因此后期主要报告ΔSn及恢复幅度；“系数不可辨识”不等于“应力没有变化”。</p></div>{{F05}}<h3>局部恢复发生在真实裂缝面的哪些位置？</h3><p>下图可切换四种层间差与两类变量。后期红色仅表示180→365天的总法向增载，它可以发生在全年仍处于总应力衰减的面片上。</p>{{NATIVE_FIG}}<p class="small">恢复R=Sn365−min Sn(ti)，并要求初始下降D&gt;0.01MPa、R&gt;0.01MPa。只有7个状态，未保存时刻的真实谷值可能更低；0.01MPa是筛选门槛，不是95%误差界限。图中原生面片不插值，z显示比例放大。</p>{{F02}}</section>
<section class="section" id="mechanics"><div class="section-head"><span>04</span><h2>相同孔压下，单独改变外围载荷</h2></div><p class="lead">从同一个原生网格截取内部控制域，保持域内孔压场相同，比较实际演化的控制面节点载荷与第0天参考载荷。</p><div class="steps"><div class="step"><h3>A：实际界面载荷重放</h3><p>重新装配内部力学系统，恢复并施加实际控制面等效力，再求解平衡。最大裂缝应力复现误差低于4.6×10⁻⁸MPa。</p></div><div class="step"><h3>B：初态界面载荷参考</h3><p>保留相同内部孔压、原始顶底边界和实际已提交摩擦历史，把切割界面载荷冻结为初态，允许新增Coulomb滑移并重新平衡。</p></div></div><div class="equation">C<sub>Γ</sub> = S<sub>n,A</sub> − S<sub>n,B</sub> = S′<sub>n,A</sub> − S′<sub>n,B</sub><small>CΓ&gt;0：外围载荷演化相对参考促进闭合；CΓ&lt;0：相对参考缓解闭合。</small></div><p>预选0MPa的0°/30°/45°/75°，及−5/+10MPa的45°；控制域为中心方柱，水平<strong>半宽90m、110m</strong>，贯穿原模型全高。每个组合计算7时刻，共84组A/B状态。</p>{{F08}}{{CONTROL_TABLE}}<div class="callout rust"><p><strong>12个末期面积平均贡献均为负。</strong>以−0.01MPa为缓解门槛，约95.33%～99.85%的储层裂缝面积受益。极少数局部面片仍可增载，不能概括为“全部面片卸载”。</p></div><h3>已经恢复的那些面片，是否受外围载荷正向推动？</h3><p>仅统计原始解中发生恢复或后期增载的面片，其平均CΓ依然为负，后期CΓ变化也为负。这不支持将这些面片的平均恢复归因于本对照中的外围载荷。后续应从内部压力扩散、几何约束与裂缝间载荷转移继续定位来源。</p><p class="small">这是给定实际摩擦历史的条件静力对照，尚非独立演化365天的替代历史。两种控制域符号一致、幅值不同，说明贡献取决于切割位置；不能把它称为唯一的“应力拱系数”，也不是网格收敛试验。</p></section>
<section class="section" id="hydraulics"><div class="section-head"><span>05</span><h2>路径能解释闭合，但不能直接换算减产</h2></div><div class="equation">b = clip(b<sub>input</sub> − ΔS′<sub>n</sub>/K<sub>nh</sub>, b<sub>min</sub>, b<sub>max</sub>)<br>C = b³/12<small>本行ΔS′n采用Pa；Knh=10⁹Pa/m；bmin=0.5mm，bmax=50mm；剪切扩容角=0。C为局部平行板导流诊断量。</small></div><p>24组最终导流保持率为<strong>0.219%～19.221%</strong>，开度下限面积为<strong>30.51%～98.74%</strong>。相近的κ不必对应相近导流能力：初始缝宽和截断下限会显著改变非线性水力响应。</p>{{F06}}{{F09}}<p>固定Sn本构重放量化全年总法向卸载的水力缓解；同孔压静力对照量化所选外围载荷的条件贡献，两者不是同一种比较。本次没有求解动态与冻结水力参数的完整生产对照，因此不把C变化解释为产量变化。</p><p class="small">当前V6的实际跨面水力参数按b²/12更新，采用分布式井指数和油水流动；没有独立裂缝面内流动方程。本页C=b³/12用于一致的局部导流诊断。</p></section>
<section class="section" id="claims"><div class="section-head"><span>06</span><h2>研究主线应怎样凝练？</h2></div><p class="quote">裂缝几何相关的耗竭与载荷重分布，形成空间非均一、分阶段可辨识的有效闭合路径；外围承载增强可与裂缝平均卸载并存，而局部迟后恢复需要进一步定位其内部力学来源。</p><p>此前的水平应力剖面支持“耗竭区卸载—外围弱降压围岩增载”的空间承载转移。本次把它推进到裂缝面路径和条件机械贡献，说明应力拱相关现象并不自动意味着裂缝闭合增强。</p><div class="steps"><div class="step"><h3>逐面路径与水力指标 <span class="label">本次完成</span></h3><p>全部24组、五簇、7时刻，累计与分段支持面积、恢复幅度、下限比例、导流保持率和原生三维数据。</p></div><div class="step"><h3>外围载荷条件贡献 <span class="label">本次完成</span></h3><p>6案例×2控制域，实际重放、初态载荷参考、原生摩擦返回映射及平衡核验；平均结果为闭合缓解。</p></div><div class="step"><h3>纯方位与内部恢复来源 <span class="label pending">独立后续实验</span></h3><p>相同几何/缝宽旋转控制；内部压力分区对照与非线性交互检查。当前角度趋势存在输入几何混杂。</p></div><div class="step"><h3>产量反馈与完整收敛 <span class="label pending">独立后续实验</span></h3><p>动态/冻结水力参数完整生产对照，真实时程加密、网格与扩大域比较。现有静力对照不能代替这些验证。</p></div></div><p class="small">不由应力颜色推断“能量补充”。本次没有控制体机械功/能量通量预算，不作能量来源、独一创新或现场适用性的过度结论。</p></section>
<section class="section" id="data"><div class="section-head"><span>07</span><h2>可复核的数据与完整记录</h2></div><div class="callout"><p><strong>核验通过：</strong>24组代数与原生字段复核、6组旧独立统计交叉核对、24份VTP逐值导出检查、84组力学平衡检查。242个原始源文件哈希保持不变。该结论验证计算实现，不等于完整数值收敛或95%置信水平。</p></div><div class="files">{{FILES}}</div><p class="small">所有17组图件同时提供PNG/PDF；网页只压缩显示图片，不改数值。另有24份逐面NPZ和24份可在ParaView中查看的VTP。文件内保留原生面片、法向、面积、簇号及7时刻字段。</p><details><summary>方法细节与阈值说明</summary><p class="small">主统计域采用面片质心筛选和原生面积权重。五簇/面片/时间点不是独立重复；阴影为5%～95%空间分位。后期κ近零分母显式剔除，NaN不替换为0。机械对照保留实际历史，允许进一步摩擦滑移；使用的是方柱半宽，CSV旧字段radius_m并非圆半径。完整方法见统计与数值附录。</p></details></section><footer class="foot"><span>V6 · Research results 02 · 2026.11.05</span><a href="{{OVERVIEW}}">返回此前整体研究概览</a></footer></main></div>
<dialog class="modal" id="modal" aria-labelledby="modal-title"><div class="modal-top"><span id="modal-title"></span><div class="modal-actions"><button id="zoom">原始显示尺寸</button><button id="close">关闭</button></div></div><div class="modal-body"><img id="modal-image" alt=""></div></dialog>
<script id="assets" type="application/json">{{ASSETS}}</script><script>
const assets=JSON.parse(document.getElementById('assets').textContent), modal=document.getElementById('modal');
function setFigure(id,name){const box=document.getElementById(id),a=assets[name];box.dataset.name=name;const img=box.querySelector('img');img.src=a.src;img.alt=a.title;box.querySelector('.image-button').setAttribute('aria-label','放大：'+a.title);box.querySelector('figcaption strong').textContent=a.title;box.querySelector('figcaption p').textContent=a.caption;box.querySelector('.png-link').href=a.png;box.querySelector('.pdf-link').href=a.pdf;}
document.querySelectorAll('.image-button').forEach(btn=>btn.addEventListener('click',()=>{const a=assets[btn.closest('.figure').dataset.name];document.getElementById('modal-title').textContent=a.title;const img=document.getElementById('modal-image');img.src=a.src;img.alt=a.title;modal.classList.remove('zoom');document.getElementById('zoom').textContent='原始显示尺寸';modal.showModal();}));
document.getElementById('close').onclick=()=>modal.close();document.getElementById('zoom').onclick=()=>{modal.classList.toggle('zoom');document.getElementById('zoom').textContent=modal.classList.contains('zoom')?'适应窗口':'原始显示尺寸';};modal.addEventListener('click',e=>{if(e.target===modal)modal.close();});
document.getElementById('path-select').onchange=e=>setFigure('paths',e.target.value);
function updateNative(){setFigure('native','f07_'+document.getElementById('native-kind').value+'_'+document.getElementById('native-contrast').value+'_native_facets');}
document.getElementById('native-kind').onchange=updateNative;document.getElementById('native-contrast').onchange=updateNative;
document.getElementById('table-filter').onchange=e=>{let n=0;document.querySelectorAll('#case-table tbody tr').forEach(tr=>{tr.hidden=e.target.value!=='all'&&tr.dataset.contrast!==e.target.value;if(!tr.hidden)n++;});document.getElementById('row-count').textContent=n+'组';};
document.getElementById('print').onclick=()=>window.print();const links=[...document.querySelectorAll('nav a')];function nav(){let active=links[0];for(const a of links)if(document.querySelector(a.getAttribute('href')).getBoundingClientRect().top<innerHeight*.3)active=a;for(const a of links){a.classList.toggle('active',a===active);if(a===active)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current');}}addEventListener('scroll',nav,{passive:true});nav();
</script></body></html>'''

file_specs = [('analysis-report.md', '完整研究报告', '方法、24组数据表、对照结果、机制修正与可用于论文的表述。'), ('stats-appendix.md', '统计与数值附录', '面集、权重、缺失系数、压力门槛、机械边界与条件历史。'), ('terminal_metrics.csv', '24组末期数据表', '192行，包含储层整体、五簇、近井与完整裂缝范围。'), ('interval_paths.csv', '分时段应力路径', '1344行，明确每时段压降与有效支持面积。'), ('case_cluster_history.csv', '逐簇及整体时序', '7个真实保存状态；包含开度、导流和面积分位。'), ('mechanical_controls/summary.csv', '84组力学对照', '实际与参考载荷的应力、水力与平衡结果。'), ('mechanical_controls/recovery_cohort_diagnostic.csv', '恢复面片的条件贡献', '检验已经恢复的面片是否由外围载荷正向推动。'), ('figure-catalog.md', '17组图件索引', '原图用途、数据来源、阅读要点与解释限制。'), ('vtk', '24份三维裂缝面数据', 'VTP原生面片和逐时刻字段，适合ParaView审阅。'), ('verification.json', '核验记录', '原始数据不变、代数、导出及机械平衡检查。')]
file_blocks = ''.join(f'<div class="file"><a href="{(ROOT/p).as_uri()}">{title}</a><p>{desc}</p></div>' for p,title,desc in file_specs)
replace = {'F01': figure_box('f01_stress_path_decomposition'), 'F02': figure_box('f02_recovery_and_hydraulics'), 'F04': figure_box('f04_kappa_time_spatial_bands'), 'F05': figure_box('f05_late_stage_identifiability'), 'F06': figure_box('f06_pressure_only_constitutive_replay'), 'F08': figure_box('f08_same_pressure_mechanical_contribution'), 'F09': figure_box('f09_mechanical_control_hydraulic_effect'), 'PATH_FIG': figure_box('f03_total_stress_paths', 'paths', path_selector), 'NATIVE_FIG': figure_box('f07_late_total_p00_native_facets', 'native', native_selector), 'CASE_TABLE': all_table, 'CONTROL_TABLE': table_html(control_headers, control_rows), 'ASSETS': json.dumps(ASSETS, ensure_ascii=False).replace('</', r'<\/'), 'FILES': file_blocks, 'OVERVIEW': (WORK/'research_overview_20261102/v6_research_overview.html').as_uri()}
for key, value in replace.items():
    template = template.replace('{{'+key+'}}', value)
assert '{{' not in template
write('research_results.html', template)
print(json.dumps({'report':str(ROOT/'research_results.html'),'html_bytes':(ROOT/'research_results.html').stat().st_size,'figures':len(ASSETS),'tables':len(terminal),'verification':verification['status']},ensure_ascii=False))
