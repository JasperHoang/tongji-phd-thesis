# 2019 m 原 PL3D 续算与核验

已用原 v67 移动前缘 PL3D 求解器完成四个接受步。种子外累计新增液量 3.59999999999999 m³，种子后历时 62.06341076796085 s。原始时刻为 62.40789909816613 s。目标体积不含种子 0.009851929462360718 m³。末态缝容 3.4211203837422324 m³，累计滤失 0.18873154544138404 m³。两者之和扣除种子和新增注液后的差为 −2.79×10⁻¹⁰ m³。

[汇总记录](qualified.json) · [四个接受步](accepted.csv) · [完整原始状态](large/capture/accepted_states/output_000004.npz) · [完整状态定义](large/capture/accepted_states/output_000004_schema.json) · [绘图快照](large/results/state_00062.408s.npz) · [完整历史](large/results/history.csv)

## 输入和算法

沿用 work/native_only/source.json 所指的 z2019/native2 第五个完整状态，SHA-256 为 cb15e04c62d0b106915ab063196b12ea2ed1a72d300fde37e870aad9ed42d063。起点原始时刻 61.891796857544136 s，新增液量 1.9484728300095993 m³。输入的 1,925 行历史原样保留，实际计算终点共 1,929 行。原排量在原始时刻 61.826290998178344 s 从 0.03 增至 0.8 m³/s，在 61.8702909981784 s 增至 3.2 m³/s，后续同排量节点保持 192 m³/min。与其他深度对比时应注明同新增液量和各自的排量历史。

采用旧接受态的开度作为隐式外迭代初值，Anderson 法只为下一次映射提供试值。直接启动强制执行至少两次真实移动前缘映射。原网格、流动与弹性方程、接触和供液约束、Carter 滤失、前缘及非松弛残差验收保持原设置。控制器初始建议步为 0.235 s，保留逐次折半、计划时点和前缘推进上限。初次 0.235 s 试步未能继续降低残差。第二个接受步前的 0.199301120311 s 试步出现前缘重建非有限值，程序拒绝这两次试步。其余通过的四步构成最终数据。

| 接受步 | Δt / s | 累计新增 / m³ | 最低绝压 / MPa | 非松弛残差 R | 完全穿过单元数 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.117500000000 | 2.324472830 | 4.5327 | 0.14310 | 17 |
| 2 | 0.117500000000 | 2.700472830 | 30.2379 | 0.65674 | 23 |
| 3 | 0.140551120311 | 3.150236415 | 13.0237 | 0.35514 | 42 |
| 4 | 0.140551120311 | 3.600000000 | 16.7150 | 0.64495 | 62 |

## 验收和取数

- [原程序检查](large/results/validation.json) 135 项和[原项目独立终点审计](large/independent_continuation_audit.json) 67 项通过。[逐步复核](large_verified.json)显示全部 R≤1，前缘回退面积为 0。全历史最大累计质量相对误差 1.938×10⁻¹⁰，最大逐步相对误差 3.531×10⁻¹⁰。
- [补充检查](neighbor_and_mass_check.json)再次核对原始状态摘要、所有前一步通道单元与推进邻域。四个接受步中，完全穿过的单元均属于前一步尖端单元的相邻集合。原运行日志含 NumPy 类型转换警告。全部接受态开度和活动单元流体、净压力通过有限性检查。
- 按 work/data.py 的逐行、逐列填充率和的最大值折算，L 为 69.19735645 m，H 为 21.13732534 m，最大开度为 7.83168728 mm，面积为 1093.36709716 m²。原 history.csv 按前缘范围输出 69.73219328 m、21.31164621 m。两种长度定义应分别标明。坐标转为深度向下后，完整状态与绘图快照的九组字段逐项相同。
- 末态完整 NPZ 的 SHA-256 为 c1754161f0fee76edfc7d5b835204a28e15e0ec2ee5532f4c1e749bb984ec314。large/execution.json 是原程序在独立核验之前写出的运行回执，最终结论见 qualified.json。tiny 和 mid 为单独的诊断分支，未拼入正式记录。

## 复核命令

在本目录的 PowerShell 中执行以下命令。terminal.py 调用原项目独立终点审计和 work/verify.py，随后核对完整历史及绘图快照。crosscheck.py 再核对推进距离、通道保留、原始文件及执行文本摘要。原执行文本摘要按 Python 编译前统一的 LF 换行计算，另存 Windows 文件的字节摘要。

```powershell
$python = 'H:\miniconda3\envs\sr311\python.exe'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = $env:NUMBA_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
$env:TEMP = $env:TMP = $env:MPLCONFIGDIR = Join-Path (Get-Location) 'tmp'
& $python -B .\terminal.py large
& $python -B .\crosscheck.py
```

正式求解参数见 [large_launch.json](large_launch.json)，入口执行文本见 [large_entry.py.txt](large_entry.py.txt)，启动脚本见 [launch.py](launch.py)。完整重算需使用未占用的输出名，例如在上述环境执行 `& $python -B -u .\launch.py replay .235 --mode directacc --trials 170 --limit 14 --extra trace`。原工程和原断点保持只读。

