# 1965 m 计算续接记录

本目录只计算 1965 m，使用 H:\miniconda3\envs\sr311\python.exe，运行命令含 -B，禁用字节码和图形界面。MKL、OpenBLAS、OMP、NumExpr 与 Numba 均限单线程。不同数值分支使用独立目录，未改动旧项目。

## 输入与单位

- 原始分支为 a221/revision05/run_z1965_component267_to_target/accepted_step_001。完整清单的 SHA-256 为 13f036243002b82b90cda9923919aa85e9546896cdcf56e478cfac6412f2248a。
- 原接受史 268 行含种子行。种子时刻为 0.344488330205279 s，种子液量为 0.009851929462360718 m³。新增体积排除种子。按原历史，种子后前 90 s 为 0.03 m³/s，此后为 0.8 m³/s。目标为新增 3.6 m³。
- 每步从已提交的完整组件状态恢复，步长上限为 0.1 s，实际末步由原调度限定。161 × 161 网格单元尺寸为 1 m × 0.5 m。保持源端应力、分层 Carter 参数、原 U1 尖端模型及边界条件。
- 12782 号父格有两个湿区，保留两套独立压力及空间到达历史。父网格 pFluid 和 pNet 在该格为 NaN。可从 component_authority_schema.json 对应键读取 component_authority.npz 的 parent_ids、pFluid 和 pNet。开度按父格面积平均，前缘为 Ffront。任何图表读取必须保留这一表示方式。

## 计算与复核

1. s1 仅准备，原驱动中旧诊断暂存目录不可写。r1 在安装原接触观察器时缺少模块导入路径，PDE 调用为零。make_branch.py 在本目录生成 prepare_real_runtime.py 和 first_step.py，修复本地暂存路径及模块定位。
2. r2 以原接受父态为唯一物理起点。旧未通过步的第 12 个同父映射仅用于提供初始迭代开度，先重放来源、供液矩阵及时间步，随后完全重算前缘、EHL、接触和滤失。原判据中未松弛残差 R 的上限为 1。
3. algebra.py 在内存中对同父索引查找、不可变湿面长度缓存及无需编辑的稀疏矩阵转换做等价优化。algebra_validation.json 记录小样例。verify_algebra_case.py 在 algebra_case 复算 r2 两轮，数值输入、求解结果、原生状态、schema、九项与累计守恒均与 r2 一致，未重复提交。
4. r3 从独立复验后的 r2 父态试直接迭代。r4 使用 r3 同父的第 3、4 轮求解资料，通过 adaptive.py 生成新的数值迭代初值。若前后残差反号，以相邻实际残差估算每个坐标的阻尼，将权重限制在 0.25 到 1 之间。每次新输入均在当轮输入和实际求得的开度之间。跨物理步时仅从已验证提交状态冷启动。
5. 每步由归档代码检查实际时长、流体压力、单步和累计守恒、滤失证书、Carter 上限、压力互补、未松弛耦合残差、独立几何与前缘不退缩。另从原种子及实际排量积分复核守恒。质量相对误差上限为 1e-6。通过后始可原子提交。
6. replay.py 用归档 component_terminal_audit.py 的 verify_source、inspect_actual_step、full_history 和终点判据独立回读。仅调整跨项目目录的定位。各级父文件逐字节核对，重放全部九项、原供液矩阵、空间谱系与全史。verify_fields.py 另用原始数组和分段排量公式核对几何、独立湿区压力和储液量。
7. 诊断中 NumPy 的 invalid value encountered in cast 来自原 PyFrac mesh.py 第 208–210 行将三个整型网格连接数组的初值设为 NaN。调用栈见 numpy_warning_trace.log，准备时核对重建网格和归档状态完全一致。未屏蔽该警告。

## 确认进度

分支内的 progress.json、steps.csv 只列已原子提交并独立复核的有效步。r4 对应有界阻尼分支。若有计算中的新映射，查看对应 step 目录下 native_outer/input_search.json。映射的 R 或计算器返回成功本身均不足以证明终点。
