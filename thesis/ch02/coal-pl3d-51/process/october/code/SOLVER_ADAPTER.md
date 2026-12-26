# 煤层PL3D求解适配器

原项目 `G:/thesis_code/Fortran转Python_sr311` 保持只读。以下入口写入全新输出目录，不覆盖已有运行。

- `solve_case.py`：原harness_v8 + patch_v9 / incremental_contact，显式前缘。
- `solve_case_v11.py`：原harness_v10 + patch_v11 / implicit_incremental_contact，原生隐式前缘；没有重编译或更换原生产 `_run_case` 函数。

两个接口相同：

```powershell
& 'H:/miniconda3/envs/sr311/python.exe' 'code/solve_case_v11.py' --config '配置绝对路径.json' --output '全新运行目录绝对路径' --timeout 1800
```

在本交付目录运行。`--prepare-only`只做真实地质、材料、网格和seed构造预检，不启动瞬态PDE；已预检但尚未启动的目录可用`--launch-prepared`启动一次。已经启动过的目录不得重新启动；新试验使用新目录。

## 保留的原有行为

- 同一固定PyFrac版本、cpu_cached后端，Numba和BLAS单线程。
- 原地质覆盖检查、精确注入中心要求、seed弹性平衡、材料刷新适配。
- 原guard、目标时间调度、接受态日志、capture、原结果验证器。
- 每次冻结生产、vendor、harness和patch源码，以及输入配置的SHA256。
- 原始压力、开度、占据率、前缘、失败状态全部保留，不裁剪压力，不制造目标终态。

输出`results/`为原求解器导出；`execution.json`、`child_execution.json`为原运行与验证记录；`adapter_status.json`仅为调度摘要，不能代替原记录。

## 本轮技术验证

1. dx=1m、dz=0.5m、rseed=1m的2022m试验在真实构造阶段因没有channel单元失败，未启动PDE；证据在`rate_trials/runs/z2022_q010/setup_probe_outputs/failure.json`。
2. rseed=2m、2022m、Q=.01m³/s、t=3s的v9技术验证真实完成，原验证器63项通过。独立目录`adapter_smoke/r2_3s_run`。
3. rseed=2m、1974m、Q=.01m³/s的v9试算首步后出现零速度新tip的负无穷到达时间，下一步Carter积分返回status13。诊断在`adapter_smoke/z1974_leakoff_diagnosis.json`。
4. 相同1974m物理输入、rseed=2m、t=3s的原v11隐式技术验证真实完成，原验证器63项通过，29个接受尝试，末态无负流体压力或非有限压力。独立目录`adapter_smoke/v11_z1974_r2_3s_run`。

以上3s验证不计入51个正式深度，也不能代替180s稳健性验证。原`final_time_s`表示模型绝对时刻；严格追加注液180s的正式配置应以真实seed时刻为起点设置目标及快照，并在后处理显示追加时长。
