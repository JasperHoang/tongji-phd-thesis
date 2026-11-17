"""Save the current handoff and inspect Git without staging or committing."""
from pathlib import Path
from datetime import datetime
import hashlib,json,subprocess

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT.parents[1]
now=datetime.now().astimezone().isoformat()
header=f'''# 最新接续：{now} 排量与闭合判断、两页图集已完成，本轮作业全部结束

本段覆盖下面旧的“30076运行中/代理仍在工作”状态。ROOT为G:/博士论文撰写/_模拟计算/B106_分层滤失_120s_20261111。

用户最新问：考虑滤失后是否应比旧90秒增加总液量，后续供液不足是否使前缘闭合，是否提高排量。已从真实history核算并形成ROOT/注液排量与滤失闭合判断.md及运行记录同名JSON（7个源文件SHA）。结论有条件成立；旧90秒无滤失约1.799665481m³，新90秒u020/u052缝内1.020464857/1.080112663m³、保留56.7%/60.0%。但60秒至末态三个主分层总体缝内液量仍增加，平均滤失.01003/.01072/.01266m³/s低于入口.02；u072末态接触单元0，不能把拒绝负绝对压力当真实前缘闭合。零滤失u020也失败。建议固定120秒保留.020基准，先.025（3.0m³），.030（3.6m³）仅上界，相当原.02×180秒总量。50%–60%保留率只预算，不是120秒预测。尚未启动更高排量算例，也未改正式134基准；单个裂缝入口排量不直接等于现场整井排量。支撑剂需区分固定砂量与固定浓度，避免排量和砂量同时变化混淆。

唯一新增诊断session30076/u020_layered_dt025已自然失败，SystemExit exit1回执已取，wall1169.788897s，末态109.16s，实际输入2.182865481m³、VF1.202353881、VL.980511592、收支相对误差3.71277e-9。从90秒完整检查点续算、maxdt.25、目标120，未改材料/排量；不做下游，不纳入冻结主对照。不要启动同名副本。readiness active0、passed=false、正式launch不存在；全部本轮作业结束。旧细网格111.516s是人工停止，勿与新自然失败混淆。

两页图集：ROOT/delivery/120s_图件汇总/index.html 和 profiles_134/index.html#detail，外加failure_notes.html。8组总体图+6个真实主先导位置图；134位置可选/搜索，其余未算保留待计算。正式0/134、主先导2/6分开，旧90秒结果未混入新图。页面是生成快照，不自动刷新；15分钟Markdown机制另在正式driver。新增六个位置水力三面板PNG/PDF/SVG，图件清单共42文件；程序build_gallery.py与plot_position_details.py。静态资源与纯JS逻辑检查完成。浏览器file://被工具安全规则拒绝并禁止代理/其他浏览器绕过，因此没有实际浏览器点击；CUA已用completion_summary结束，后续不得绕过该限制。

失效证据：三个最后移动尖端在实际L=0仍需要负绝对压力，局部固定邻压1Pa预算不足，不是完整耦合重解；详先导失效原因说明.md与运行记录/失效原因证据索引_20261111.json。根因仍待验证：首次扩展前缘猜测缺可行性回溯、渐近开度Cprime与实际有界滤失反馈、几何距离接口。pressure_observer旧L引用finally恢复与closed残差处理不应用来断言实际装配失衡。

本轮代码：多阶段continuation_segments及continue_hydraulic/verify_hydraulic元数据修正，以6例1528真实步验证；不是物理解算修复。pressure_supply新增拒绝瞬间快照，在finally前复制真实F和状态，区分原生潜在L、已知实际L及尚未赋值的界限行，不伪称已保存真实装配w；3实际失败状态离线复制/恢复/序列化检查通过（非PDE重演）。新诊断启动时源码已冻结，未使用随后新增快照补丁。

参考核查：Peirce2022 DOI10.1016/j.jmps.2022.104926，作者公开PDF读摘要/引言/模型与式10（第1–4页），停泵径向模型不可直接证明当前持续泵注闭合。已新增Zotero3D82H6YY并回读博士文献JKS3ZT5K；2014 Detournay/Peirce DOI10.1016/j.ijengsci.2014.06.010复用ZZXANL8Z、读取作者机构摘要和元数据，本次未宣称通读。回执运行记录/排量与闭合文献_Zotero回读.json。新的网络连接起初Win10013，按权限要求提升后成功，没有审批拒绝。

原先两条zero压裂→运移→产能链仍有效：u052/u072砂225.3825kg，Ap457/445m²，30d实际28.0548246/34.4928802m³，无限268.6385263/278.7236696；PC预先冻结26.7054/34.2144。不能据两例声称分层对照/134排序完成。原Word和G:/thesis_code工程未覆盖。无更高排量作业后台运行，不承诺无人维护自动继续。

原GitHEAD684c2f24ede17d340c76056b1b705d5438ed2be8、indexfc28e286c61b84cbcf812140e5e2507c56b48ef4242ed67bcb4afcb41253b199、192暂存项保持，不自动暂存或提交。下一步仍需解决并核验前缘储液/通量/压力耦合，代表例通过完整120秒后才允许正式134和对应分层下游。

---

'''
mem=WORK/'_codex_memory/context_backup_latest.md'
mem.write_text(header+mem.read_text(encoding='utf-8-sig'),encoding='utf-8')
long=WORK/'_codex_memory/博士论文项目记忆_20260705.md'
brief=f'''# {now} B106排量评估与图集更新

两页本地图集已落在_模拟计算/B106_分层滤失_120s_20261111/delivery/120s_图件汇总/（index.html、profiles_134/index.html#detail），均为真实结果快照，正式0/134、主先导2/6分开，14组共42个图文件。新增最大步长.25秒的分层u020诊断自然失败于109.16秒，本轮所有作业结束。不能将其与111.516秒人工停止的旧细网格例混淆。

用户提出滤失导致供液不足/前缘闭合与增加排量。核查报告为该目录“注液排量与滤失闭合判断.md”：逻辑有条件成立，但负绝对压力拒绝不能作为真实闭合证据；全局存液仍增，零滤失也失败。固定120秒，建议.025m³/s先对照、.030仅上界，尚未启动或变更正式134。Peirce2022条目3D82H6YY已加入博士文献JKS3ZT5K，旧2014条目ZZXANL8Z已复核集合。详context_backup_latest最新段；原论文和外部工程未覆盖，Git未提交。

---

'''
long.write_text(brief+long.read_text(encoding='utf-8-sig'),encoding='utf-8')
def git(*args):
    return subprocess.check_output(['git',*args],cwd=WORK,encoding='utf-8',errors='replace').strip()
head=git('rev-parse','HEAD')
index_sha=hashlib.sha256((WORK/'.git/index').read_bytes()).hexdigest()
staged=git('diff','--cached','--name-only','-z').strip('\x00').split('\x00')
result={'checked_local':now,'head':head,'index_sha256':index_sha,'staged_paths_count':len(staged),
        'head_unchanged':head=='684c2f24ede17d340c76056b1b705d5438ed2be8',
        'index_unchanged':index_sha=='fc28e286c61b84cbcf812140e5e2507c56b48ef4242ed67bcb4afcb41253b199',
        'agent_staged_or_committed':False,'status':git('-c','core.quotepath=false','status','--short')}
(ROOT/'运行记录/Git状态核对.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
assert result['head_unchanged'] and result['index_unchanged'] and len(staged)==192
print(json.dumps({k:v for k,v in result.items() if k!='status'},ensure_ascii=False))
