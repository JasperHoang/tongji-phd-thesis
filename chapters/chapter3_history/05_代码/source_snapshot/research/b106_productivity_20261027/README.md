# B106 单缝小型压裂试油产能模型（三维 TPFA 半域、伪耦合）

按《单缝小型压裂试油_分层伪耦合产能模型构思》（用户 2026-10-27）第 1–4、6 节实现。
输入为每个射孔位置的 PL3D 90 s 缝形、在该缝形上算出的支撑剂铺置场，以及逐层参数表；
输出为定井底流压试油的产量、累产、逐层贡献与导流三区面积。

## 快速运行

所有脚本用 `C:\Python314\python.exe -I` 运行（脚本自行加入用户 site-packages）。

```bash
python -I build_layer_table.py          # 生成 data/layer_table_K1_135.csv（只需一次）
python -I test_inputs.py                # 输入与组装一致性，约 1 分钟
python -I test_analytic.py              # 解析解验证 V1、V2，约 4 分钟
python -I run_productivity.py           # 6 例 × 方案1 × {actual, infinite}，30 天
python -I plot_productivity.py --tag demo
python -I check_convergence.py --case u052 --days 7   # V4 网格/时间步收敛，约 15 分钟
python -I run_productivity.py --cases all --proppant-dir <运移输出目录> --tag batch134_base   # 134 例
python -I check_batch.py --tag batch134_base --expect 134                               # 批量验收
```

常用参数：`--cases u000 u001 …`、`--scheme k`（支撑剂场 `<case>_s<k>.npz`）、`--days`、`--const`（加跑常系数对照）、
`--set section.field=value`（如 `--set fracture.Cu0_um2cm=0.03 --set schedule.dp_MPa=2`）、`--tag`（输出子目录）、
`--proppant-dir`（指向你自己的运移结果目录，需含 `fields/`）。

## 文件

| 文件 | 作用 |
|---|---|
| `config.py` | 全部参数与默认值（SI 换算）；每个默认值注明来源或"占位" |
| `build_layer_table.py` | K41–135 取用户 CSV；K1–40 由 Petrel x=0 剖面按同一规则补齐，并先验证规则能复现用户 CSV |
| `layer_props.py` | 读层表、重算 S_m 与 ξ、按网格行粗化（k_h 算术、k_v 调和） |
| `case_input.py` | 读快照与支撑剂场，做 SHA 与逐格一致性检查；w_p = φ_b·w |
| `conductivity.py` | 导流三区与 C(σ'_c) |
| `model.py` | 网格（核心区沿用 PL3D 1 m × 0.5 m，外延几何放大）与模型组装 |
| `system.py` | TPFA 连接、Dirichlet 消元、对称正定求解（pypardiso），迭代精化 |
| `simulate.py` | 向后欧拉 + Picard，步长控制，质量守恒 |
| `diagnostics.py` | 产量换算、逐层与分类统计、边界与守恒告警 |
| `run_productivity.py` | 命令行入口，写每个运行的结果目录与 `runs_summary.csv` |
| `plot_productivity.py` | 6 个代表形态的结果图，见下方"绘图" |
| `plot_batch_overview.py` | 134 例总览图（按射孔测深，带地层背景），见下方"134 例总览图" |
| `test_inputs.py`、`test_analytic.py`、`check_convergence.py` | 验证 |
| `check_batch.py` | 批量验收：例数、失败、守恒、边界、η_C 范围、代码/参数/输入一致；不通过时退出码为 1 |

## 模型要点

- 未知量为压降 D = p_i(z) − p。层表 p_i 是 0.8 倍静水梯度，初始静止要求流体梯度与之相同，重力项因此精确抵消。
- 半域 y ≥ 0；缝面单元与第一层基质共面耦合，缝内传导用 C/2，产量 ×2。
- 射孔：注入列内 |u − u_s| ≤ 0.5 m 的缝面单元取 D = Δp（井指数无穷大）；基质不与井直接相连（套管固井）。
- 伪耦合：k = k_0·exp(−γ_k ξ D)；C = max(C_p, C_u) 随 σ'_c = σ_h − p_i + D 指数衰减；σ_h 取 PL3D 快照逐格 `stress_pa`。
- 导流三区：w_p ≥ n_d·d_p 有效支撑；0.1d_p ≤ w_p < n_d·d_p 部分单层（默认按 w_p 线性缩放）；其余无支撑。
- 层表以外：上方 K1–40 有 Petrel 资料；1961.4 m 以下复制 K135（C73 底部），`--set beyond_table=seal` 改为 k×1e-3。

## 绘图（plot_productivity.py）

```bash
python -I plot_productivity.py --tag <tag>     # → outputs/<tag>/fig_productivity.png（300 dpi）、.pdf
```

**读取的文件**
- `runs_summary.csv`：只用 status=ok、mode=actual、coupling=True 的行。
- 每例 `<case>_s<k>_actual/` 和 `<case>_s<k>_infinite/` 下的 `timeseries.csv`、`by_class.csv`。
- 第一个 actual 运行的 `summary.json`，图底注的参数从这里取。

**分图**

| 分图 | 内容 | 配色 |
|---|---|---|
| (a) | 地面产油量 q(t) 双对数；实线为实际导流，虚线为足迹内无限导流 | 每例一色（tab10） |
| (b) | 末时刻累产 N_p，按层类别堆叠（缝面入流占比 × N_p），柱顶标 η_C；层表外复制层并入所复制的类别 | 砂质层 #d9a441，泥质层 #6b6b6b，C73 底部 #4a6fa5 |
| (c) | 闭合后导流三区的单侧缝面面积，堆叠 | 有效支撑 #b2182b，部分单层 #f4a582，无支撑 #d1d1d1 |

底注写明支撑剂方案、生产压差，以及 Cu0 和实验铺砂浓度。后两项是占位值，图上标"占位"。

**版式**：9.15 × 2.9 in。宽 23.24 cm，与图 2.8 同宽，按 A4 横排 1:1 设计。字体 Microsoft YaHei 加 Arial（mathtext 下标），正文 8 pt，图例 6.5 pt。

**限制**：只画 `SHAPES` 里的 6 个代表形态，按 u020、u041、u043、u052、u062、u127 的顺序。134 例用下面的总览图。

## 134 例总览图（plot_batch_overview.py）

```bash
python -I plot_batch_overview.py --tag batch134_base            # 默认 30 天累产
python -I plot_batch_overview.py --tag batch134_base --day 7    # 可选 1/3/7/15/30
```

输出到 `outputs/<tag>/`：
- `fig_overview_<day>d.png`（300 dpi）和 `.pdf`；
- `fig_overview_<day>d_data.csv`：作图用的逐例数据，可直接贴进表格。

横轴为射孔测深。背景是 Petrel 井分层的地层小层，配色与图 2.8 相同，不表示岩性。

| 分图 | 内容 |
|---|---|
| (a) | K 层孔隙度分类条带（φ ≥ 6% 为砂质层），上方标小层名 |
| (b) | N_p 对数纵轴。实心点为实际导流，填色是射孔所在层类别；空心红点为足迹内无限导流。顶部竖排标出 6 个代表形态 |
| (c) | 导流效率 η_C |
| (d) | 实际导流下缝面入流按层类别的占比；斜线为其中来自层表外复制层的部分 |
| (e) | 闭合后导流三区面积（单侧缝面） |

- 只画 status=ok 的运行，批量没跑完也能出图。底注写明已完成 n/134，并标出占位参数。
- `runs_summary.csv` 正在被批量进程重写时，会自动重试读取。
- `--in-dir` 可指向其他结果目录，`--out-dir` 可改输出位置。
- 版式：9.15 × 6.1 in，宽 23.24 cm，与图 2.8 同宽。用合成的 134 例数据检查过，15 个文字和图例块无重叠、无出界，最小字号 6 pt（代表形态标注）。

## 验证结果（2026-10-27）

| 检查 | 内容 | 结果 |
|---|---|---|
| test_inputs | 层表重算 S_m、γξ 与 CSV 一致；粗化权重闭合；错配支撑剂场被拒；三区判据与 C 单调；矩阵对称、均匀 D 为稳态；静止初始态保持为零 | 全部通过 |
| V1 一维平板（精确级数解） | 默认步长：累产误差 1.24%、产量 1.94%；细步长：0.78%、0.49%；缝面 21×5、只射孔中心格时结果相同 | 通过 |
| V2 双线性流 | 幅值误差 0.45%，斜率 −0.2504（理论 −1/4） | 通过 |
| V4 收敛（u052，7 天） | y 首层 0.02/公比 1.15：+0.12%；x、z 外延公比 1.15：+0.02%；外延加倍：0；时间步增长 1.05、上限 6 h：+0.04%；Picard 容差 1e-4：0.002% | 通过（< 2%） |
| 质量守恒 | 每例写入 `checks.mass_err`、`fm_err`；u052 7 天为 1e-15 | — |

为满足 V1，默认值比构思稿更保守：y 向公比 1.6 → 1.3，时间步增长 1.2 → 1.1，外延 1 → 1.5 倍 2√(ηt)。
V3（无缝射孔井的 Peaceman 井指数）不适用：本模型井只经射孔缝面单元出油。
V5①（一维固结）在伪耦合下与 V1 是同一方程；V5②（EFM55 双向耦合对照）没有做。

## 批量运行前请注意

1. **先补跑支撑剂。** 现在 `fields/` 里只有 6 例 × 3 方案。134 例要先跑：
   ```bash
   python run_b106_proppant.py --cases all --schemes 1 --out outputs/batch134
   ```
   产能时用 `--proppant-dir <目录>` 指过来。场文件必须由 2026-10-27 之后的版本生成，并且满足：
   - 带 `case_id`、`d_p_m`、`scheme_index`、`source_mode`、`t_end_s`、`snapshot_sha256`；
   - 局部源（`radius`）、90 s；
   - 文件里记录的方案号与 `--scheme` 一致。

   任何一项不符，该例都会记为 failed。
2. **单例失败不中断批量。**
   - `runs_summary.csv` 每例写一次。`status=failed` 的行在 `error` 列写明原因。
   - 中途停下后，用同一 `--tag` 加 `--resume` 续跑，已成功的运行会跳过。
   - 改了参数要换新的 `--tag`，否则 `--resume` 会把旧参数的结果当成已完成。
3. **耗时。** 单例 30 天 3–9 分钟。134 例 × {actual, infinite} 约 15–20 小时，建议按 `--cases` 分批。
4. **告警。** 每个运行的 `summary.json` 里 `warnings` 非空时要看：
   - p_wf 低于饱和压力；
   - 外边界压降 > 5% Δp；
   - 守恒误差 > 1e-6；
   - 层表外产量 > 5%；
   - 缝面有孤岛。15/134 例有 2–6 块，`frac_area_connected_m2` 给出与射孔连通的面积。
5. **层表外。** 1961.4 m 以下的复制层在分类统计中并入 C73 底部，另有 `inflow_share_beyond_table` 列。27/134 例的缝面伸到那里，从 u107 开始。
6. **占位参数对结果影响很大。** Cu0、lab_conc、βu、n_d 和部分单层取法都是占位值。排序结论至少要做 Cu0 上下限两档，例如 `--set fracture.Cu0_um2cm=1e-4` 与 `=3e-2`，各用一个 `--tag`。
