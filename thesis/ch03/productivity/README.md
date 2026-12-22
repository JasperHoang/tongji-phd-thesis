# 第三章 B106 产能模拟算法

本包保留第三章产能求解器的原始 Python 实现。九个源码文件与 134 个注入位置、两种导流工况的 268 份正式 30 天结果所记录的源码指纹逐项一致，也与 v16 补充对照记录一致。完整计算需要已有层表、压裂终态和支撑剂运移结果。

| 文件 | 用途 |
| --- | --- |
| `run_productivity.py` | 运行指定位置和导流工况，输出产率、累产与配对汇总 |
| `case_input.py`、`layer_props.py`、`config.py` | 核对并读取上游输入，计算分层性质，定义流体、岩石、网格和生产参数 |
| `model.py`、`conductivity.py` | 搭建三维半域基质与裂缝网格，赋予支撑三区的导流能力 |
| `system.py`、`simulate.py` | 组装基质、裂缝及两者之间的通量，使用两点通量近似（TPFA）、向后欧拉和 Picard 迭代求解 |
| `diagnostics.py` | 将半域地下流量折算为全井地面产量，核对物质平衡并统计分层入流 |

源码位于 `code/productivity/`。模型计算定井底压差下的单相油流。`actual` 使用空间分布且随闭合应力变化的导流能力。`infinite` 使用固定高导流值作为参照。配对汇总的 `etaC_30d_m3` 列为两者 30 天地面累产之比，数值无量纲。

## 运行

在解压后的 `chapter3_productivity` 目录中执行：

```text
python -m pip install -r requirements.txt
python code/productivity/run_productivity.py --help
```

准备用于计算的原输入。下面的来源路径均相对博士论文主目录。

1. 将 `_模拟计算/B106_分层滤失_120s_20261111/code/productivity/data/layer_table_K1_135.csv` 原样复制到包内 `code/productivity/data/layer_table_K1_135.csv`。
2. `--proppant-dir` 指向支撑剂运移结果的父目录。以 `u042` 为例，原基准位于 `_模拟计算/B106v16/studies/downstream/_ref/transport`，其中有 `u042/summary.json` 和 `u042/fields.npz`。程序通过 `summary.json` 的 `final_snapshot` 读取 120 s 水力终态。跨电脑搬运时，在复制的 `summary.json` 中将该路径指向水力终态副本，保留 NPZ 原始字节以通过指纹校验。

将 `<运移结果父目录>` 替换成实际路径。`--scheme 1` 对应正式结果中的支撑剂方案序号。

```text
python code/productivity/run_productivity.py --cases u042 --scheme 1 --modes actual infinite --days 30 --proppant-dir "<运移结果父目录>" --out ./outputs --tag u042_30d
```

在 `outputs/u042_30d/` 中查看 `runs_summary.csv`，确认各分支 `status` 为 `ok`。分支目录中的 `timeseries.csv` 包含地面产率 `q_sc_m3d` 和累产 `Np_sc_m3`，单位分别为 m³/d 和 m³。`summary.json` 保存报告日结果与守恒检查。

复算 S7 的固定导流对照时，使用 `--modes actual --set fracture_stress_dependence=false --tag u042_fixedC`，其余输入和参数同动态导流对照。此设置将裂缝导流固定在初始场，并保留基质渗透率的应力敏感性。

依赖版本对应本次在 Python 3.14.2 上的运行核对。可选安装 `pypardiso` 以使用 PARDISO 求解，源码也提供 SciPy 直接求解。

源码来源为论文主目录的 `_模拟计算/B106v16/code/productivity/`。源码保留原有作者与许可信息。
