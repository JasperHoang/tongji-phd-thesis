"""Assemble result prose directly from completed, audited evidence tables."""
from pathlib import Path
import json,math
import numpy as np
import pandas as pd
REV=Path(__file__).resolve().parent;ROOT=REV.parent;TAB=ROOT/'outputs/main/tables'
import revision_sections as revised
def read(name):return json.loads((TAB/name).read_text('utf-8'))
def f(value,n=3):return f'{float(value):.{n}g}'
def depth_intervals(d):
    x=np.sort(d.inj_MD_m.to_numpy());groups=[]
    for value in x:
        if groups and value-groups[-1][-1]<1.1:groups[-1].append(value)
        else:groups.append([value])
    return '、'.join(f'{g[0]:.2f}' if len(g)==1 else f'{g[0]:.2f}～{g[-1]:.2f}' for g in groups)
def render(b):
    p=b.addtext;h=b.heading;fig=b.fig;table=b.table;eq=b.eq
    g=read('geology_summary.json');v=read('production_summary.json');fit=read('dual_fit.json')
    d=pd.read_csv(TAB/'dual_134.csv');sel=pd.read_csv(TAB/'selection_compare.csv')
    sens=pd.read_csv(TAB/'geology_sensitivity.csv');near=pd.read_csv(TAB/'production_near_inflow.csv')
    zone=pd.read_csv(TAB/'production_zone_inflow.csv');static=pd.read_csv(TAB/'production_static_contact.csv')
    con=pd.read_csv(TAB/'contrast_30.csv');sc=pd.read_csv(TAB/'scenario_18.csv');cu=pd.read_csv(TAB/'Cu0_sensitivity.csv')
    h('2.7.5 地质供液剖面与静态分类的比较')
    p(f"G1标准缝扫描完成158个位置。按层厚平均的供液能力为{f(g['layer_g_min'])}～{f(g['layer_g_max'])} m³/m²，最大与最小之比为{f(g['layer_g_max_min_ratio'])}。该差异包含相同裂缝尺度下的孔渗、含油性、储集及邻层补给影响，不能仅由注入层孔隙度解释。图2.17在同一测深坐标下对应静态分类、物性和供液响应。")
    gl=pd.read_csv(TAB/'geology_layers.csv');lowest=gl.loc[gl.g_G1.idxmin()]
    p(f"最低响应位于K{int(lowest.K)}，其含油饱和度低于设定残余油饱和度，油相相对渗透率采用{lowest.kro:g}的数值下限。因此，上述供液跨度包含流度下限和饱和度假设的影响，表征本模型条件下的响应差距。")
    p(f"厚度加权2/3分位阈值为{f(g['G_th_m3_per_m2'],4)} m³/m²，对应高供液层厚{g['G1_high_thickness_m']:.2f} m。静态Ⅰ、Ⅱ类层中，分别有{100*g['class_Ⅰ_high_fraction']:.1f}%和{100*g['class_Ⅱ_high_fraction']:.1f}%的厚度处于高供液区；将静态Ⅰ、Ⅱ类与其他层二分后，其与供液高低分区的厚度一致率为{100*g['static_dynamic_agreement_thickness_fraction']:.1f}%。一致率随两类阈值及标准缝尺度变化，不是独立地质验证的准确率。")
    p(f"G0与G1的层段供液排序Spearman相关系数为{g['G0_G1_spearman']:.3f}，G1/G0供液能力比的层间中位数为{g['G1_G0_median_g_ratio']:.3f}。分别按各自2/3分位选出的高值层厚为{g['G0_high_thickness_m']:.2f} m和{g['G1_high_thickness_m']:.2f} m，高值层的厚度加权交并比为{g['G0_G1_high_weighted_Jaccard']:.3f}。分位数定义本来就把高值厚度限制在约三分之一，故含油性效应应从供液强度和高值层位迁移判断，不能单凭两个相近的厚度得出含油性不重要。")
    p('图2.17的黑线为初始水平渗透率，红色虚线为G1油相有效渗透率；供液道中的灰色虚线和绿色实线分别为G0、G1，绿色填充超过G1阈值。图2.18的矩阵按实际层厚求和，散点大小表示层厚；所有层段均按统一阈值统计。')
    fig('G1_geology_profile','图2.17 标准缝供液响应与分层地质属性')
    fig('G2_class_consistency','图2.18 静态地质分类与标准缝供液能力的对应')
    h('2.7.6 标准缝尺度与油相流度敏感性')
    p(f"标准缝高度1 m、4 m，长度60 m，以及各向异性比、残余油饱和度和幂指数的九组变化，均在相同40个中心深度计算。比较时将主方案也取到这40个位置，再按同一插值和层厚平均方法处理，避免采样密度差异混入参数效应。九组与主方案在长7范围内{int(sens.long7_sample_n.iloc[0])}个共同采样点的供液秩相关系数为{sens.spearman_g_at_same_depths.min():.4f}～{sens.spearman_g_at_same_depths.max():.4f}，高供液层的厚度加权交并比为{sens.high_weighted_Jaccard.min():.3f}～{sens.high_weighted_Jaccard.max():.3f}。")
    sensitivity_index=sens.set_index('scenario');h4=sensitivity_index.loc['G1_h4_L30'];long60=sensitivity_index.loc['G1_h2_L60']
    p(f"九组对照中，4 m标准缝高度对应的供液排序相关系数和高值层厚交并比最低，分别为{h4.spearman_g_at_same_depths:.3f}和{h4.high_weighted_Jaccard:.3f}，单位面积供液能力相对主方案的中位比为{h4.median_response_ratio:.3f}。缝长增至60 m时，排序相关系数为{long60.spearman_g_at_same_depths:.4f}，单位面积供液比中位数仍变为{long60.median_response_ratio:.3f}。这说明评价尺度既影响供液强度，也可能改变薄层附近的相对排序；按面积归一化并未使供液指标完全独立于标准缝尺度。")
    p('图2.19分别显示供液排序与高值层位重合。排序接近并不意味着绝对累产不变；高值层位重合较低时，推荐层段需同时检查尺度敏感性。40点插值不能恢复未采样深度处的局部峰值，其用途是检验相同采样条件下的参数响应。')
    fig('G3_geology_sensitivity','图2.19 标准缝尺度与流动参数对地质评价的影响')
    sensitivity_names={'G1_h1_L30':'缝高1 m','G1_h4_L30':'缝高4 m','G1_h2_L60':'全长60 m',
        'G1_kv0.01':'垂/水平渗透率比0.01','G1_kv0.2':'垂/水平渗透率比0.20',
        'G1_Sor0.1_n2':'残余油饱和度0.10','G1_Sor0.2_n2':'残余油饱和度0.20',
        'G1_Sor0.15_n1.5':'油相幂指数1.5','G1_Sor0.15_n3':'油相幂指数3.0'}
    table('表2.7 标准缝敏感性结果',['变化方案','秩相关ρ','g比中位数','高值层厚/m','厚度交并比'],
       [[sensitivity_names[r.scenario],f'{r.spearman_g_at_same_depths:.4f}',f'{r.median_response_ratio:.3f}',f'{r.high_thickness_m:.2f}',f'{r.high_weighted_Jaccard:.3f}'] for r in sens.itertuples()], [4.1,2.2,2.7,2.7,2.96])
    revised.render_matching(b)
    h('2.8.4 实际缝形产能及基质压降演化')
    p(f"G1主批次完成134例有限导流与134例近似无限导流计算。30 d有限导流累产为{v['Np_actual_min']:.3f}～{v['Np_actual_max']:.3f} m³，中位数为{v['Np_actual_median']:.3f} m³；参照累产为{v['Np_infinite_min']:.3f}～{v['Np_infinite_max']:.3f} m³。导流效率为{v['eta_min']:.3f}～{v['eta_max']:.3f}，中位数{v['eta_median']:.3f}。产量和效率须同时解释，高效率并不保证高绝对累产。")
    p('图2.24综合展示注入位置、实际与参照产量、层类入流份额和三类导流赋值面积。背景色块表示Petrel井旁分层的小层，不能当作岩性填色；顶部及入流统计中的砂质、泥质来自孔隙度代理分类，C73底部单列为缺测赋值类，斜线标记层表外复制贡献。图2.25为六个代表位置的时间产量、累计入流分配与支撑面积，累产柱顶数字表示导流效率$\\eta_C$。累产柱按缝面入流份额分配，反映流体进入裂缝的层位，并不与三维基质储量亏空的空间来源完全相同。')
    b.wide_fig('P1_production_overview','图2.24 134个位置的G1产能、入流构成与导流赋值面积')
    fig('P2_representative_production','图2.25 六个代表算例的生产响应与导流分区')
    bottom=d.set_index('case_id').loc['u127']
    p(f"底部u127的导流效率为{bottom.Np_actual_m3/bottom.Np_infinite_m3:.3f}，但有限导流和参照30 d累产仅为{bottom.Np_actual_m3:.3f}和{bottom.Np_infinite_m3:.3f} m³。较高效率在此主要表示有限导流结果接近该位置本身较低的供液上限，并不能据此将其判为高产甜点。其底部含油性等参数含缺测赋值，数值大小仍以该输入假设为条件。")
    pair=d.set_index('case_id').loc[['u020','u043']]
    p(f"u020与u043的有效支撑面积分别为{pair.loc['u020','A_p_m2']:.1f}和{pair.loc['u043','A_p_m2']:.1f} m²，支撑区接触平均供液能力分别为{pair.loc['u020','g_c']:.4f}和{pair.loc['u043','g_c']:.4f} m³/m²，实际30 d累产分别为{pair.loc['u020','Np_actual_m3']:.3f}和{pair.loc['u043','Np_actual_m3']:.3f} m³。这一对照同时包含注入层位、支撑分布及导流连接差异，说明面积排序不能直接替代产量排序，不能将其解释为单独改变缝形类别的因果效应。")
    n=near[(near.case_id=='u020')&(near['mode']=='actual')].set_index('radius_m').inflow_fraction
    z=zone[(zone.case_id=='u020')&(zone['mode']=='actual')].set_index('zone').inflow_fraction
    st=static[(static.case_id=='u020')&(static['mode']=='actual')].iloc[0]
    p(f"u020中，距注入点2、5、10 m内的缝面分别贡献{100*n.loc[2]:.1f}%、{100*n.loc[5]:.1f}%和{100*n.loc[10]:.1f}%的累计入流。有效支撑、部分单层和无支撑三区的入流份额分别为{100*z.loc['有效支撑']:.1f}%、{100*z.loc['部分单层']:.1f}%和{100*z.loc['无支撑']:.1f}%。静态Ⅰ、Ⅱ类层的接触面积份额为{100*st.static_GS_contact_fraction:.1f}%，却贡献{100*st.static_GS_inflow_fraction:.1f}%的缝面入流，说明面积份额和供液份额并非同一量。上述比例均由本次G1结果重新统计，不沿用G0数值。")
    revised.render_direct_flow(b)
    p('图2.27展示u020在1、7、30 d的三个正交切面。坐标x沿缝长，y沿裂缝法向，z为相对注入点的向下深度；XY和YZ只显示所求解的y≥0半空间，XZ取最靠近裂缝的基质单元层。星号为注入位置，黑线为原始裂缝前缘，蓝色虚线为0.1 MPa压降等值线。压力传播区域随时间扩大，但仍保留分层流动参数造成的带状差异。')
    p('所有时间和算例使用相同的0～3 MPa分段色标，分界为0、0.01、0.03、0.1、0.3、0.6、1、2、3 MPa。色带采用等视觉宽度，物理间隔并不相等，以便同时辨认小压降与近井大压降。图中按原始控制体数值填色，没有改变压力数组，也没有对云图做插值平滑；局部显示窗口不能代表整个计算域边界。')
    fig('P4_matrix_evolution','图2.27 u020基质压降在1、7、30 d的演化')
    p('图2.28采用相同物理尺度、窗口和色标比较六例30 d近裂缝基质压降。u062的星号附注表示原始压力筛查，u127的剑号表示底部参数延拓。压降的横向带状延伸和垂向限制反映层间供液差异，不能将彩色区域面积直接解释为真实已动用油量或最终采收范围。图2.29补充u020终态的三正交切面，展示沿缝面与法向传播的差别。')
    fig('P5_matrix_final_cases','图2.28 六个代表算例30 d的近裂缝基质压降')
    p('u127近裂缝处压降较大而向外传播有限，与其较低累产同时出现。压降幅度表示局部压力响应，产量还取决于地层流动能力及持续补给；因此不能按云图中深色区域的颜色强弱直接排列产能。')
    fig('P6_matrix_orthogonal','图2.29 u020在30 d的基质压降正交切面')
    p(f"G1全批次质量守恒相对误差最大为{v['mass_max']:.2e}，基质—裂缝交换核对误差最大为{v['fm_max']:.2e}，线性残差最大为{v['linear_residual_max']:.2e}。外边界最大压降与生产压差之比为{v['boundary_ratio_max']:.3%}，层表外入流份额最大为{v['beyond_inflow_max']:.3%}。这些检查限定数值账目及边界影响，不能消除层表延拓和参数未标定的地质不确定性。")
    revised.render_supplement(b)
    h('2.9 参数变化下的匹配检验')
    h('2.9.1 应力差缩放及匹配位置的移动')
    b.paragraphs(b.prose.SCENARIOS[:2])
    p('u020的五组λ统一仅指定90 s强制输出，全部已接受时间步仍保留压力和守恒记录。采用这一设置是因为原中间输出方案在完全反转应力时未能形成有效终态；前缘检查与原时间步因子保持不变。输出时刻会影响自适应积分路径，故组内比较采用相同设置，并单独核查新基线与历史结果的差异。已有减小时间步试算也未获得完整终态，本组扩展尚不能作为时空收敛证据。')
    eq(r'\sigma_h^{(\lambda)}=\sigma_{ref}+\lambda(\sigma_{h,0}-\sigma_{ref})+s\eta',14)
    checks=[json.loads(pth.read_text('utf-8')) for pth in (ROOT/'outputs/contrast/verification').glob('*_lambda1_comparison.json')]
    reproduced=sum(x['geometrically_reproduced'] for x in checks)
    p(f"30组扩展均达到90 s，随后完成30组运移并获得60组生产结果。六个$\\lambda=1$重算中，{reproduced}例在相同数组网格下达到相对L2差小于10⁻⁶的历史复现判据。各$\\lambda$的比较统一使用本次重算基线；未满足历史复现判据的差异单独归档，不能解释为应力差效应。")
    u020check=next(x for x in checks if x['case_id']=='u020')['geometric_metrics']['relative_difference']
    p(f"统一输出时间后的u020基线相对历史结果，缝长、缝高及面积变化分别为{100*u020check['L_m']:.2f}%、{100*u020check['H_m']:.2f}%和{100*u020check['A_m2']:.2f}%。这些差异是计算路径敏感性，扩展分析以新λ=1为自身对照，不把它们计入应力反转响应。")
    p('图2.30在相同物理尺度下对照λ为1、0和−1的裂缝与支撑分布。各行对应一个注入位置，垂向坐标为相对注入点向下的距离；黑线为真实前缘，红线为有效支撑边界，绿色层带仍为原静态Ⅰ、Ⅱ类层。星号标记终态压力筛查。三种状态使用共同支撑宽度色标，以观察应力关系改变后支撑区是否进入原高品质层。')
    fig('X0_contrast_morphology','图2.30 应力差改变后的裂缝前缘与支撑分布')
    example=con[con.case_id=='u043'].set_index('lambda_value');ea,ez=example.loc[1.],example.loc[-1.]
    p(f"以u043为例，λ由1变为−1时，有效支撑面积由{ea.A_p_m2:.1f}变为{ez.A_p_m2:.1f} m²，而支撑区落在静态Ⅰ、Ⅱ类层内的面积比例由{100*ea.R_GS_p:.1f}%变为{100*ez.R_GS_p:.1f}%。该例的面积变化很小，接触层位却发生明显变化，说明支撑面积和支撑区所接触的地质品质需要分别度量。这里的静态层类比例只描述几何接触，随后再以连续供液能力和实际产量检验其意义。")
    p('图2.31将同一注入点的五个应力差状态连接在同一匹配图版中。缩放应力不仅改变前缘和支撑分布，还通过生产阶段的有效闭合应力改变局部导流。因此，实际产量变化不应全部归给支撑面积；对支撑区接触供液能力、匹配系数和产量分别比较。图中工程阈值固定为106例的340.5 m²，地质阈值固定为全背景的0.140073 m³/m²。')
    fig('X1_contrast_shift','图2.31 层间应力差缩放下的工程—地质匹配移动')
    r=read('contrast_summary.json')
    revised_counts={x['lambda']:x['dual_n_primary'] for x in json.loads((REV/'tables/contrast_threshold_summary.json').read_text('utf-8'))}
    for item in r['all_lambda_vs_control']:item['n_dual']=revised_counts[item['lambda']]
    p(f"30组应力差扩展的体积守恒相对误差最大为{r['pl3d_mass_error_max']:.2e}；终态压力标记{r['pressure_terminal_flag_count']}组，全部已接受时间步中共有{r['pressure_history_flag_count']}组至少一次触发标记。诊断条件为活动区负流体压力或净压力绝对值超过100 MPa，用于定位待复核单元，不作为通用物理失效判据。全组响应与无终态标记子集分别保存，扩展曲线不用于直接确定现场应力差阈值。")
    flagged=con[con.pressure_flag_terminal]
    p(f"终态被标记的{int(flagged.terminal_pressure_flag_cells.sum())}个单元均为部分充填尖端单元，通道单元标记数为{int(flagged.terminal_pressure_flag_channel_cells.sum())}，其开度体积占各自总裂缝体积的比例最大为{flagged.terminal_pressure_flag_volume_fraction.max():.2e}。零流体滞后极限允许尖端净压力具有奇异性[24]，因而这些局部极值不能直接等同于全缝压力失稳；但体积占比小也不能证明其不影响前缘推进。本次定位只提供了渐近与离散影响的待核查线索，仍需独立的网格和时间收敛研究。")
    table('表2.11 应力差扩展的六例统计',['λ','双甜点例数','支撑面积中位数/m²','M中位数','30 d累产中位数/m³'],
       [[f"{x['lambda']:.1f}",x['n_dual'],f"{x['median_Ap']:.1f}",f"{x['median_M']:.3f}",f"{x['median_Np']:.3f}"] for x in r['all_lambda_vs_control']])
    grouped={x['lambda']:x for x in r['all_lambda_vs_control']}
    p(f"使用主批次固定阈值时，六例中的双甜点数从λ=1的{grouped[1.]['n_dual']}例变为λ=0的{grouped[0.]['n_dual']}例，再变为λ=−1的{grouped[-1.]['n_dual']}例。消除基础应力差并不等于消除随机扰动；完全反转后，接触地质的改善也未必伴随较大支撑面积。这里的象限归类由工程面积和标准缝供液直接计算，不使用扩展组实际产量。产量对照用于判断这种匹配变化在给定导流条件下能否兑现，而不用于倒推分类阈值。")
    p(f"λ为1、0和−1时，六例实际累产的中位数分别为{grouped[1.]['median_Np']:.3f}、{grouped[0.]['median_Np']:.3f}和{grouped[-1.]['median_Np']:.3f} m³。双高象限的例数在λ=0时最多，产量中位数却在λ=−1时更高，进一步说明双阈值归类与连续产量排序并不等价。")
    for cid in ['u020','u043','u127']:
        ss=con[con.case_id==cid].set_index('lambda_value');a,z=ss.loc[1.],ss.loc[-1.]
        p(f"{cid}的λ由1变为−1时，支撑面积由{a.A_p_m2:.2f}变为{z.A_p_m2:.2f} m²，匹配系数由{a.M:.3f}变为{z.M:.3f}，有限导流累产由{a.Np_actual_m3:.3f}变为{z.Np_actual_m3:.3f} m³。")
    ss43=con[con.case_id=='u043'].set_index('lambda_value');a43,z43=ss43.loc[1.],ss43.loc[-1.]
    p(f"u043的支撑区接触平均供液能力由{a43.g_c:.4f}变为{z43.g_c:.4f} m³/m²；其生产控制体面积由{a43.A_f_m2:.1f}变为{z43.A_f_m2:.1f} m²，近似无限导流参照累产由{a43.Np_infinite_m3:.3f}变为{z43.Np_infinite_m3:.3f} m³，导流效率由{a43.Np_actual_m3/a43.Np_infinite_m3:.3f}变为{z43.Np_actual_m3/z43.Np_infinite_m3:.3f}。本例有限导流产出提高时，整体接触面积及参照产能反而下降，表明仅按扩展面积解释响应并不充分；支撑接触位置与改变后的闭合导流需共同考察。")
    ss52=con[con.case_id=='u052'].set_index('lambda_value');a52,z52=ss52.loc[1.],ss52.loc[-1.]
    p(f"u052呈现相反的实际产量响应。λ由1变为−1时，接触平均供液能力由{a52.g_c:.4f}增至{z52.g_c:.4f} m³/m²，支撑接触产能势由{a52.A_p_m2*a52.g_c:.3f}增至{z52.A_p_m2*z52.g_c:.3f} m³，但实际累产由{a52.Np_actual_m3:.3f}降至{z52.Np_actual_m3:.3f} m³，导流效率由{a52.eta_C:.3f}降至{z52.eta_C:.3f}。其注入单元最小应力从{a52.case_source_sigma_MPa:.3f}增至{z52.case_source_sigma_MPa:.3f} MPa，几何、支撑分布和闭合导流同时改变；这些结果支持进一步检查输送限制，尚不能将下降单独归因于某一因素。该位置注入层供液能力仅为{a52.g_inj:.3g} m³/m²，使M由{a52.M:.1f}增至{z52.M:.1f}；较大的比值不能替代绝对供液与输送能力评价。图2.31的M采用对数坐标，以同时显示各例。")
    p(f"同样在这{r['nonbaseline_n']}组非基线结果中，不拟合系数的支撑接触产能势与实际产量的秩相关系数为{r['nonbaseline_support_potential_spearman']:.3f}。进一步单列u127之外的{r['nonbaseline_nonbottom_n']}组时，支撑接触产能势的秩相关为{r['nonbaseline_nonbottom_potential_spearman']:.3f}。这一区分用于检查底部赋值段与其他层段的产量差异是否主导整体排序，不把重复应力情景当作独立现场样本。")
    p(f"生产结果中有{r['baseline_reused_production_count']}组λ=1基线复用了主批次完整计算，复用前逐一核对裂缝网格、开度、活动区、支撑宽度、应力、注入位置、粒径、浓度、生产配置、层表和求解器代码的完全一致性。原输出及其来源指纹保持原样，另存复用证明；发生几何变化的u020基线独立重算。")
    h('2.9.2 储层配置改变后的匹配与排序')
    b.paragraphs(b.prose.SCENARIOS[2:])
    metas=json.loads((ROOT/'evidence/scenario_definitions.json').read_text('utf-8'));tab=pd.read_csv(ROOT/'outputs/geology_tables/layer_table_G1.csv');t=tab[tab.K>=41];weights=t.bot_MD_m-t.top_MD_m
    p(f"G1主层表在长7段的层厚加权孔隙度、油相有效水平渗透率分别为{100*np.average(t.por_frac,weights=weights):.3f}%、{np.average(t.kh_mD,weights=weights):.4f} mD；S1分别变为{100*metas[0]['mean_phi']:.3f}%、{metas[0]['mean_effective_k_mD']:.4f} mD。S1的响应同时包含空间重排与加权总量变化，不能作为严格库存守恒的单因素因果对照。S2则保持这些参数的加权均值，用于比较流动分层减弱后的响应。")
    fig('X2_geology_scenarios','图2.32 固定支撑形态在不同储层配置下的匹配与产量')
    stats=read('scenario_summary.json')
    scenario_names={'G1':'原始G1','G1_S1':'S1重排','G1_S2':'S2流动均值'}
    table('表2.12 固定六例工程形态的地质情景响应',['情景','累产中位数/m³','M中位数','与G1产量排序ρ','接触产能势ρ'],
          [[scenario_names[x['scenario']],f"{x['median_actual_Np']:.3f}",f"{x['median_M']:.3f}",f"{x['rank_vs_G1_spearman']:.3f}",f"{x['support_potential_spearman']:.3f}"] for x in stats])
    p('G1、S1、S2中，未拟合系数的支撑接触产能势与六例实际产量的秩相关系数分别为'+'、'.join(f"{x['support_potential_spearman']:.3f}" for x in stats)+'；剔除u127、仅比较其余五例时，分别为'+'、'.join(f"{x['without_u127_support_potential_spearman']:.3f}" for x in stats)+'。同一五例集合的四项固定系数预测分别为'+'、'.join(f"{x['without_u127_fixed_prediction_spearman']:.3f}" for x in stats)+'。这些小样本排序用于描述代表位置的条件响应，不视为独立地质样本的统计验证。')
    case43=sc[sc.case_id=='u043'].set_index('scenario');base43=case43.loc['G1']
    for scenario,label in [('G1_S1','S1'),('G1_S2','S2')]:
        rr=case43.loc[scenario]
        p(f"固定u043的裂缝与支撑分布时，{label}注入点供液能力为G1的{100*rr.g_inj/base43.g_inj:.3f}%，实际30 d累产为{rr.Np_actual_m3:.3f} m³、为G1的{100*rr.Np_actual_m3/base43.Np_actual_m3:.1f}%；其支撑区接触平均供液能力为{rr.g_c:.4f} m³/m²。点位供液与完整足迹产出的变化幅度不同，体现了跨层接触及缝内输送共同参与生产响应。")
    p(f"u043在S1中的支撑区接触平均供液能力为原G1的{case43.loc['G1_S1','g_c']/base43.g_c:.2f}倍，实际累产却下降。固定工程形态后仍出现这种差异，说明支撑面积与接触平均供液的乘积不足以单独表示实际产出；射孔附近供液、全缝面流入分布及缝内输送需要联合检查。")
    case127=sc[sc.case_id=='u127'].set_index('scenario');scenario_stats={x['scenario']:x for x in stats}
    p(f"S2将底部赋值段一并纳入流动参数均值处理，u127实际累产由{case127.loc['G1','Np_actual_m3']:.3f}增至{case127.loc['G1_S2','Np_actual_m3']:.3f} m³，成为六例中的高值。S2与G1的六例排序相关系数为{scenario_stats['G1_S2']['rank_vs_G1_spearman']:.3f}，排除u127后为{scenario_stats['G1_S2']['without_u127_rank_vs_G1_spearman']:.3f}；S1在其余五例中为{scenario_stats['G1_S1']['without_u127_rank_vs_G1_spearman']:.3f}。因此，完整六例的排序变化包含底部地质赋值改变的明显影响，不能解释为所有层段的产能关系整体反转。")
    p('情景对照只覆盖六个代表位置。相同支撑面积接触不同地质配置后，累产和匹配系数可以改变；但六例排序不代表完整134点排序，也不能由某一个情景的改善推定所有低应力层都应作为工程目标。')
    s2_rows=sc[sc.scenario=='G1_S2']
    p(f"S2六例的接触平均供液能力集中于{s2_rows.g_c.min():.4f}～{s2_rows.g_c.max():.4f} m³/m²，M为{s2_rows.M.min():.4f}～{s2_rows.M.max():.4f}，接触层位差别已显著减弱；实际累产仍为{s2_rows.Np_actual_m3.min():.3f}～{s2_rows.Np_actual_m3.max():.3f} m³。该结果说明流动物性均值化并未消除不同裂缝、支撑分布和闭合导流条件下的产出差异，工程侧仍需单独刻画。S2保留的力学属性差异也应计入这一解释，不将其当作完全均质介质中的纯几何比较。")
    h('2.9.3 无支撑残余导流参数的影响')
    p('无支撑基准导流取10⁻⁴、10⁻³和3×10⁻² μm²·cm，其他主方案条件不变，对六个代表位置进行有限导流计算。该参数为条件输入，敏感性用于检查低导流区在30 d试油尺度内是否改变选点排序，不作为实验标定。')
    cust=read('Cu0_summary.json')
    table('表2.13 无支撑残余导流敏感性',['Cu0/(μm²·cm)','与主方案排序ρ','累产比最小值','累产比最大值'],
          [[f"{x['Cu0_um2cm']:.4f}",f"{x['spearman_vs_main']:.3f}",f"{x['min_ratio']:.3f}",f"{x['max_ratio']:.3f}"] for x in cust])
    fig('X3_residual_conductivity','图2.33 无支撑残余导流对六例实际产量的影响')
    cu_changed=cu[cu.Cu0_um2cm!=.001]
    cu_worst=cu_changed.loc[(cu_changed.ratio_vs_main-1).abs().idxmax()]
    cu_baseline=d.set_index('case_id').loc[cu_worst.case_id,'Np_actual_m3']
    p(f"两组非主值中，相对累产变化最大的是{cu_worst.case_id}：无支撑基准导流取{cu_worst.Cu0_um2cm:g} μm²·cm时，30 d累产由主方案的{cu_baseline:.3f}变为{cu_worst.Np30_m3:.3f} m³，相对变化为{100*(cu_worst.ratio_vs_main-1):+.1f}%。相对变化应与对应绝对产量共同判断，不能把低产基线上的比例变化直接当作更大的生产收益。")
    cu_min_rho=min(x['spearman_vs_main'] for x in cust)
    p(f"三种导流取值与主方案的六例排序秩相关最低为{cu_min_rho:.3f}。"+('这一组代表位置的排序较接近，但仍需保留绝对产量对参数的响应。' if cu_min_rho>=.9 else '代表位置的排序随导流取值发生变化，选点结论需要注明所采用的残余导流条件。')+'该对照仅覆盖六例，不等同于全部134个位置在此范围内均已验证稳健。')
    h('2.10 讨论');b.paragraphs(b.prose.DISCUSSION)
    p('本章的工程甜点不是地质参数的加权重命名，地质供液也没有把实际缝形的优势预先算入自身定义。二者通过逐层接触发生联系，但验证结果仍决定这种联系能解释多少产量差异。若分块预测、参数敏感性或新应力场下的检验明显下降，应保留三维计算作为候选层段复核，不通过调整分类名称或阈值制造更好的匹配。')
    revised.render_summary(b)
