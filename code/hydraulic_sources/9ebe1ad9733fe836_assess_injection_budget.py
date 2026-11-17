"""Read accepted pilot histories; report a proposed rate sensitivity, not new runs."""
from pathlib import Path
from datetime import datetime
import csv, hashlib, json

ROOT=Path(__file__).resolve().parents[1]
OLD=Path('G:/thesis_code/Fortran转Python_sr311/research/b106_integrated_report_20261010/delivery/Chang7_B106_124_Rainbow_Integrated_20261010/cases.json')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
mapping=json.loads((ROOT/'pilot_results_registry.json').read_text(encoding='utf-8-sig'))
records=[]; sources=[]
for uid in ('u020','u052','u072'):
    folder=Path(mapping[uid+'_layered_pi'])
    summary=json.loads((folder/'summary.json').read_text(encoding='utf-8-sig'))
    history=list(csv.DictReader((folder/'history.csv').open(encoding='utf-8-sig',newline='')))
    selected=[]
    for target in (60.,90.,float(history[-1]['time_s'])):
        rows=[r for r in history if abs(float(r['time_s'])-target)<1e-7]
        if not rows or any(abs(x['time_s']-target)<1e-7 for x in selected): continue
        r=rows[-1]; vin=summary['seed_volume_m3']+float(r['pumped_since_seed_m3'])
        vf=float(r['volume_m3']); vl=float(r['leakoff_m3'])
        assert abs(vin-vf-vl)/vin<1e-6
        selected.append({'time_s':target,'input_including_seed_m3':vin,'fracture_volume_m3':vf,
                         'leakoff_m3':vl,'retained_fraction':vf/vin,'n_closed_cells':int(float(r['n_closed_cells']))})
    first=next(s for s in selected if s['time_s']==60.)
    last=selected[-1]; dt=last['time_s']-60.
    records.append({'position':uid,'Q_m3_s':summary['config']['injection_rate_m3_s'],
        'accepted_states':selected,'mean_leakoff_rate_after_60_m3_s':(last['leakoff_m3']-first['leakoff_m3'])/dt,
        'mean_fracture_growth_after_60_m3_s':(last['fracture_volume_m3']-first['fracture_volume_m3'])/dt})
    sources += [{'path':str(p),'sha256':sha(p)} for p in (folder/'history.csv',folder/'summary.json')]
old=json.loads(OLD.read_text(encoding='utf-8-sig'))
old_selected=[{k:c.get(k) for k in ('case_id','last_accepted_time_s','volume_m3','front_scheme','physical_use_status')}
              for c in old['cases'] if c['case_id'] in ('u020','u052','u072')]
assert len(old_selected)==3 and all(abs(c['volume_m3']-1.799665481)<1e-6 for c in old_selected)
sources.append({'path':str(OLD),'sha256':sha(OLD)})
doc={'created_local':datetime.now().astimezone().isoformat(),'new_rate_runs_started':False,
     'formal_baseline_changed':False,'records':records,'old90_volume_reference':old_selected,
     'proposed_rates':[{'Q_m3_s':q,'Q_m3_min':q*60,'duration_s':120,'nominal_volume_m3':q*120} for q in (.02,.025,.03)],
     'sources':sources,'reading_scope':{'Peirce_2022':'Author PDF pages 1–4: abstract, introduction, model and global balance. Post-shut-in setting.',
                                      'Detournay_Peirce_2014':'Author institution abstract and bibliographic metadata.'},
     'zotero':{'collection':'JKS3ZT5K','Peirce_2022':'3D82H6YY','Detournay_Peirce_2014':'ZZXANL8Z'}}
(ROOT/'运行记录/注液排量与滤失闭合判断.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf-8')
rows=[]
for r in records:
    for a in r['accepted_states']:
        if a['time_s']!=90: continue
        rows.append(f"|{r['position']}|{a['time_s']:.0f}|{a['input_including_seed_m3']:.6f}|{a['fracture_volume_m3']:.6f}|{a['leakoff_m3']:.6f}|{a['retained_fraction']:.1%}|")
lastrows=[]
for r in records:
    a=r['accepted_states'][-1]
    lastrows.append(f"|{r['position']}|{a['time_s']:.6f}|{a['fracture_volume_m3']:.6f}|{r['mean_leakoff_rate_after_60_m3_s']:.6f}|{r['mean_fracture_growth_after_60_m3_s']:.6f}|{a['n_closed_cells']}|")
report='''# 注液排量、分层滤失与前缘闭合的判断

用户提出的逻辑在物理上有条件成立：滤失会减少用于维持裂缝开度和推动前缘的液体，增加排量值得做对照。但现有失败试算不能证明滤失已经导致前缘真实闭合，也不能把增排量当作数值修复。保持120秒；建议先试0.025 m³/s，0.030 m³/s仅作上界。本文仅作预算与方案判断，尚未启动更高排量算例，也未替换正式134组基准。

## 1. 注入总量与缝内保留量应分开

当前不可压缩模型的收支为：种子液量 + 种子后累计泵注量 = 裂缝存液量 + 累计滤失量。滤失液进入周围地层，不继续作为缝内储液支撑开度。这里的排量是模型给定的裂缝入口排量，不能未经井筒和多簇分流换算直接当作现场总泵注排量。

Q=0.020 m³/s时，90秒名义注入1.8 m³，120秒名义注入2.4 m³，已经增加33.3%。含种子初始化的实际输入分别约1.799665481和2.399665481 m³。

旧90秒网页中u020/u052/u072缝内液量约1.799665481 m³；它们采用旧数值方案、包含不同前缘版本，只用作液量预算参照，不视为同一算法下的几何对照或现场验证。新分层滤失主先导在共同90秒的实际已接受结果如下。

|位置|时间(s)|实际输入(m³)|缝内存液(m³)|累计滤失(m³)|缝内保留比例|
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(rows)+'''

u072未到90秒，不填补或外推其90秒结果。这些保留比例仅对应已接受时刻；延长时间或增大排量会改变裂缝面积与滤失，不能把它们直接当作120秒预测。

## 2. 前缘供液不足可能导致什么

对某一裂缝局部，如果净流入不足以补偿当地滤失及原先预计的新增储液，前缘可能推进减慢、停止，已有开度也可能减小。只有进一步满足相应力学条件并出现开度收缩至接触、接触约束生效或裂缝边界回退等证据，才能判断闭合。整体仍在增容时，局部也可能发生收缩；单凭总滤失量或某个负压力无法作此判断。

Peirce（2022）在停泵后径向裂缝模型中区分了继续扩展、停止推进但开度减小、边界回退和最终闭合。该结果帮助区分上述现象；其停泵、均质径向条件不直接证明本研究持续泵注、分层条件下发生闭合。[作者公开论文](https://personal.math.ubc.ca/~peirce/Peirce_JMPS_V166_2022_104926_The%20arrest%20and%20recession%20dynamics%20of%20a%20deflating%20radial%20hydraulic%20fracture%20in%20a%20permeable%20elastic%20medium.pdf)

## 3. 当前数据并非整体失去维持开度的液量

下表平均值采用各例60秒至最后接受时刻的差分，入口排量均为0.020 m³/s。它们是区间平均值，不代表最后瞬时流率。

|位置|最后接受时间(s)|缝内存液(m³)|平均滤失率(m³/s)|平均缝内增容率(m³/s)|最后接触单元数|
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(lastrows)+'''

三个分层先导的总体缝内存液均仍在增加；u072最后接受状态没有接触单元。因此不能认定它们均因前缘闭合而失败。u020和u052少量接触单元只表明模型的接触约束在这些单元生效，不足以证明整体前缘回退，更不是停泵闭合的验证。

三个末次拒绝试步中的目标移动尖端已将实际外滤失降为0，仍出现维持试算新增储液所需的负绝对压力。该结果属于前缘储液、通量与压力耦合不可接受的试算；无滤失u020也失败，所以不能把所有失效归于Carter滤失。离线固定邻压的局部缺额检查没有重新求解整个耦合系统，不能由其缺额直接换算需要提高多少井口排量。见[先导失效原因说明](先导失效原因说明.md)。

还须区分净压力（流体压力减去总法向压应力）与绝对流体压力。前缘渐近关系、流体滞后假设和速度求法会影响尖端压力解释。Detournay与Peirce（2014）的研究讨论了零流体滞后极限下的移动边界和尖端渐近关系；据此应核查前缘处理，不能把负值自动当作闭合证据或放行不合格压力。[作者机构摘要与书目信息](https://experts.umn.edu/en/publications/on-the-moving-boundary-conditions-for-a-hydraulic-fracture/)

新的u020小时间步续算从90秒恢复，最大步长0.25秒，最终自然失败于109.16秒，仍未达120秒。缝内液量1.202353881 m³、滤失0.980511592 m³，已接受终点收支相对误差3.71×10⁻⁹。局部与整体收支通过不等于后续前缘求解已经解决。

## 4. 建议的120秒排量对照

|作用|排量(m³/s)|排量(m³/min)|名义总液量(m³)|相对当前120秒基准|
|---|---:|---:|---:|---:|
|保留基准|0.020|1.20|2.40|0%|
|优先增加一级|0.025|1.50|3.00|+25%|
|仅作上界考察|0.030|1.80|3.60|+50%|

若仅作预算假设，以约1.8 m³缝内液量为参照、保留比例暂取50%–60%，则Q≈1.8/(120×保留比例)=0.025–0.030 m³/s。该区间不是已标定设计值；更高排量会产生更大缝面，滤失也可能增加。0.030×120=3.6 m³，已经等于原排量0.020×180秒的液量，故不宜直接作为用户所要求的小规模正式方案。

各排量应从各自一致的起裂条件重新计算，保留同一地层、Carter、黏度、120秒终点和数值检查；不能在原90秒状态上改排量，却把结果称为从0秒恒排量的比较。检查共同时间的存液与滤失、前缘速度和开度、接触单元出现过程、局部收支、源压力和全局收支，并对可完成的代表例复核时间步/网格敏感性。增排量可能缓解某些物理供液不足，也可能增加缝高或形成新的数值困难，不保证单调改善。

开展支撑剂对照时应明确砂量：若保持同一浓度历程，增排量25%/50%也会增加砂量25%/50%；若要单独识别排量影响，应固定总砂量并相应调整浓度。通过完整水力与运移检查后，产能模型使用新几何和新空间导流场；支撑面积与导流能力仍分别表达覆盖范围与流动阻力。

## 来源与阅读范围

- 本报告液量来自真实已接受history.csv与summary.json，逐项路径及SHA256见[数据核查记录](运行记录/注液排量与滤失闭合判断.json)。拒绝试步不计入有效结果。
- Peirce（2022）：阅读作者公开PDF第1–4页的摘要、引言、模型假设与式(10)全局收支，未声称通读20页。Zotero条目3D82H6YY。
- Detournay与Peirce（2014）：本次读取作者机构摘要及书目信息。复用条目ZZXANL8Z。
- 两条文献均已回读核验归属顶层“博士文献”（JKS3ZT5K），见[Zotero回执](运行记录/排量与闭合文献_Zotero回读.json)。原Word、旧案例和正式134配置未因本报告修改。
'''
(ROOT/'注液排量与滤失闭合判断.md').write_text(report,encoding='utf-8')
print(json.dumps({'report':str(ROOT/'注液排量与滤失闭合判断.md'),'positions':len(records),'source_files':len(sources),'new_simulations':False},ensure_ascii=False))
