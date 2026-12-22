from pathlib import Path
R=Path(__file__).resolve().parent
p=R/'make_chinese_figures.py';s=p.read_text(encoding='utf-8')
repl={'井方位角':'井筒夹角','层间应力差':'层间水平应力差','平均恢复':'平均回升','恢复面片':'回升单元','总法向恢复':'总法向应力回升','恢复投影':'回升投影','原生面片':'裂缝三角网格单元','面片':'单元','后期恢复':'后期回升','本构重放':'本构回代','三层计算域与不同井筒夹角的真实裂缝几何':'分层计算域与重构裂缝几何','竖向':'垂向',"'下层'":"'下伏岩层'","'上层'":"'上覆岩层'"}
for a,b in repl.items():s=s.replace(a,b)
p.write_text(s,encoding='utf-8')
