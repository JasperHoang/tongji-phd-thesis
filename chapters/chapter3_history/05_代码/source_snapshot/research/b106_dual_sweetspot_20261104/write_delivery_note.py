"""Write a concise reading guide from the completed chapter and actual result tables."""
from pathlib import Path
from collections import Counter
import csv
import json

ROOT = Path(__file__).resolve().parent


def main():
    audit = json.loads((ROOT/'evidence/final_calculation_audit.json').read_text('utf-8'))
    build = json.loads((ROOT/'evidence/document_build.json').read_text('utf-8'))
    assert audit['all_complete'] and build['all_required_jobs_complete']
    table = ROOT/'outputs/main/tables'
    fit = json.loads((table/'dual_fit.json').read_text('utf-8'))
    contrast = json.loads((table/'contrast_summary.json').read_text('utf-8'))
    scenarios = {r['scenario']:r for r in json.loads((table/'scenario_summary.json').read_text('utf-8'))}
    contrast_groups = {r['lambda']: r for r in contrast['all_lambda_vs_control']}
    with (table/'dual_134.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 134
    with (table/'selection_compare.csv').open(encoding='utf-8-sig',newline='') as f:
        selection={r['判据']:r for r in csv.DictReader(f)}
    contact=selection['支撑接触产能势'];pred=selection['四项叠合（分块验证）']
    counts = Counter(r['dss_class'] for r in rows)
    ranked = sorted(rows, key=lambda r: float(r['Np_actual_m3']), reverse=True)
    doc = Path(build['output']).relative_to(ROOT).as_posix()
    text = [
        '# 第二章修订成果：先读本页',
        '',
        f'本次以2026年11月3日上传修改稿为底稿，完成工程支撑、独立地质供液、空间匹配与实际缝形产能验证的重构。正式产能结果共{audit["jobs"]}组，其中{audit["identical_baseline_reused_results"]}组为物理输入逐项一致的基线复用；复用不计为独立重复试验。另完成30组应力差压裂、30组对应运移及268组新增支撑剂敏感性。',
        '',
        f'- [修订Word]({doc})',
        f'- [同版PDF]({Path(doc).with_suffix(".pdf").as_posix()})',
        '- [图件索引](delivery/图件索引.csv)',
        '- [全部数据与代码导航](成果与数据导航.md)',
        '',
        '修订稿共60页，含33幅图、13张编号表和33个编号公式；已完成全部页面的视觉检查。原始附件保持不变，所有模拟结果和图件保留来源记录。',
        '',
        '## 如何理解双甜点',
        '',
        '工程侧由支撑后的面积、位置和连接分布定义。地质侧采用统一标准缝得到供液剖面。实际缝形产能用于检验匹配，不同时作为两侧指标。原始缝形仍采用基础扩展、上T、下T和工字四类展示标签。',
        '',
        f'主阈值为有效支撑面积{fit["E_th_m2"]:.2f} m²及接触平均供液能力{fit["G_th_m3_per_m2"]:.6f} m³/m²。134例中，双甜点{counts["双甜点"]}例、仅工程甜点{counts["工程甜点"]}例、仅接触地质甜点{counts["接触地质甜点"]}例、双非{counts["双非"]}例。象限计数依赖阈值和接触平均尺度，需与连续指标及实际产量共同解释。',
        '',
        f'10 m深度分块并保留5 m缓冲时，叠合预测的Spearman相关系数为{fit["blocked_validation"]["spearman"]:.3f}。完整选点对照见`outputs/main/tables/selection_compare.csv`；每个位置是独立单缝方案，前10点平均值不是多缝联合产量。',
        f'缝面未直接接触底部赋值段及层表外区域的85例，四项重新分块拟合后的相关系数为{fit["native_contact_subset"]["blocked_spearman"]:.3f}；不拟合产量的支撑接触产能势为{fit["native_contact_subset"]["support_potential_spearman"]:.3f}。接触指标和拟合预测的表现需要分别理解。',
        f'支撑接触产能势选出的前10点与实际前10重合{int(float(contact["前10重合数"]))}个，所选平均产量距最优组合{100*float(contact["relative_regret"]):.2f}%；四项分块预测分别为{int(float(pred["前10重合数"]))}个和{100*float(pred["relative_regret"]):.2f}%。本批次中，简单接触匹配指标更适合初筛，具体位置继续以三维产能核查。',
        f'30组应力差对照使用相同主阈值：λ为1、0、−1时，双高象限分别为{contrast_groups[1.]["n_dual"]}、{contrast_groups[0.]["n_dual"]}、{contrast_groups[-1.]["n_dual"]}例，六例累产中位数分别为{contrast_groups[1.]["median_Np"]:.3f}、{contrast_groups[0.]["median_Np"]:.3f}、{contrast_groups[-1.]["median_Np"]:.3f} m³。象限例数与产量排序不等价。24个非基线情景的支撑接触产能势与实际累产秩相关为{contrast["nonbaseline_support_potential_spearman"]:.3f}；正文同时保留u052接触改善而实际累产下降的相反响应，说明还需检验输送限制。',
        '',
        f'固定六例裂缝与支撑形态后，S1储层重排、S2流动均值情景仍改变实际产量；剔除底部u127后，两种情景的支撑接触产能势与实际产量秩相关分别为{scenarios["G1_S1"]["without_u127_support_potential_spearman"]:.3f}和{scenarios["G1_S2"]["without_u127_support_potential_spearman"]:.3f}。主批次的初筛表现不能直接推广到新地质配置。S1中u043接触供液提高而实际产量下降，S2的六例排序则明显受到底部参数改变的影响，详见正文2.9.2。',
        '',
        '## 实际产能最高的五个数值候选',
        '',
        '以下为给定输入及施工制度下的直接计算排序，与分块模型推荐集合分别保留。',
        '',
        '| 算例 | 近似MD/m | 30 d累产/m³ | 原压裂压力诊断 |',
        '|---|---:|---:|---|',
    ]
    for r in ranked[:5]:
        is_true = lambda v: str(v).lower() in {'true', '1', '1.0'}
        flag = '张开通道标记' if is_true(r['open_channel_pressure_flag']) else ('尖端/闭合标记' if is_true(r['pressure_flag']) else '无历史标记')
        text.append(f'| {r["case_id"]} | {float(r["inj_MD_m"]):.2f} | {float(r["Np_actual_m3"]):.3f} | {flag} |')
    text += [
        '',
        '## 使用边界',
        '',
        '- 压裂不考虑岩石滤失；支撑剂运移使用冻结末态几何。',
        '- G1为固定含油性下的单相油流度近似，含油性、底部缺测赋值及导流参数尚未完成现场标定；累产不等于增产量或最终采收率。',
        '- 134例共享同一地质场。主结果保留49例历史压力标记，并给出130例、85例排除对照；不能把数值守恒通过等同于独立物理验证。',
        '- 原始附件、原求解代码与输入保持备份；未采用的试算有单独目录，不混入正式统计。',
        '',
        '具体来源、计算口径和数值核对见`数值实现与核查记录.md`及`evidence`。归档保留本工作站路径；迁移计算需按环境记录调整路径和依赖。',
        '',
    ]
    (ROOT/'交付说明_先读.md').write_text('\n'.join(text), encoding='utf-8')
    print('Saved completed-result reading guide.')


if __name__ == '__main__':
    main()
