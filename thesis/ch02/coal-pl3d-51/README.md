# 第二章补充 · 薄互层煤层 PL3D 逐深度续算

算例采用 57 层区域合成层表与同一冻结二维闭合应力场。射孔深度从 1950 m 到 2100 m，间隔 3 m，共 51 例。2026 年 12 月 13 日完成此前待续的 9 例。12 月 14 日补回原先退出的 6 例，并从 1998 m 的历史保留帧继续计算。51 例均通过新增注液量 3.6 m³ 的终点验收，统计从初始裂缝之后开始。

| 资料 | 文件 |
|---|---|
| 51 个深度的计算结果 | [逐深度结果表](PL3D_51_20261214/核验记录/51个深度逐帧数据.csv) · [终态与绘图场索引](data/terminal-index.csv) |
| 裂缝几何图 | [51 点总图](PL3D_51_20261214/PL3D_Slide11_EN.png) · [51 帧动图](PL3D_51_20261214/PL3D_Fronts_EN.gif) · [8 例插图版](PL3D_51_20261214_8例图/PL3D_8_Inset_EN.png) |
| PowerPoint | [交付目录原件](https://github.com/JasperHoang/tongji-phd-thesis/releases/download/ch02-coal-pl3d-51-20261214/PL3D_Fracture_Geometry_EN.pptx) · [8 例插图版](https://github.com/JasperHoang/tongji-phd-thesis/releases/download/ch02-coal-pl3d-51-20261214/PL3D_8_Inset_EN.pptx) |
| 求解与验收 | [续算进度](process/december/进度.md) · [原验收说明](PL3D_51_20261214/核验记录/第11页续算与图件说明.md) · [12 月 14 日的 177 个新接受步](PL3D_51_20261214/核验记录/step_checks.csv) · [原生状态与逐步证据索引](process/accepted-state-index.csv) |
| 代码和模型输入 | [12 月续算驱动和出图脚本](process/december/work) · [实际选用的分支记录](process/december/solver) · [原计算程序](process/october/code) · [层表、应力场和输入参数](process/october/inputs) · [PyFrac 版本与许可证](process/vendor/PyFrac) |

## 第二章可引用的证据

本批次补充分层非均质条件下因接触集合、尖端供液和前缘几何导致的计算中断，以及断点核对、试步和终点验收的实例。续算按各分支真实排量历史从已经验收的状态推进。对新接受的状态检查前缘、开度、压力、分层滤失和质量守恒。包含分离湿区的 1977 m 算例保留分量压力和独立到达历史。该算例选定的 7 步另外与同起点、同排量的 9 步复算比较。通过终点的分支及前缘数值可在相应验收记录中追溯。 [1977 m 终点回执](PL3D_51_20261214/核验记录/1977_qualified.json) · [两组时间步复核](PL3D_51_20261214/核验记录/1977m两组时间步对照.json)

51 例中有 19 例沿用全程 1.8 m³/min、120 s 的工况，其余 32 例含变排量续算。总图反映各自注液历史下达到 3.6 m³ 时的裂缝几何。正文引用时应同时报告排量与历时。对射孔深度的单因素比较应使用同工况子集或统一工况复算。该批资料的验证范围为既有网格及保存的计算历史。 [工况列和结果](data/terminal-index.csv)

## 下载与复核

[终态原始文件](data/terminals)和[标准化绘图场](data/fields)可随仓库下载。最新续算的原生接受状态、较大的配套结构文件和关键断点分为两个 ZIP，解压路径均相对于本目录。 [1998 m 接受状态](https://github.com/JasperHoang/tongji-phd-thesis/releases/download/ch02-coal-pl3d-51-20261214/coal-pl3d-1998-accepted-states.zip) · [其余续算状态](https://github.com/JasperHoang/tongji-phd-thesis/releases/download/ch02-coal-pl3d-51-20261214/coal-pl3d-remaining-continuation-states.zip)

在安装 NumPy 的环境中运行下列命令，复核仓库中登记的字节、51 个状态的缝长、缝高、最大开度、面积、储液体积及终点注液量。带 `--attachments` 参数时同时复核四个发布附件及每个 ZIP 内的状态文件。

```text
python verify_archive.py
python verify_archive.py --attachments <包含四个附件的目录>
```

[逐文件 SHA-256](manifest.csv)保留来源路径和本目录的存放位置。[发布附件清单](attachments.csv)记录四个附件的大小与哈希。原始回执和脚本保留当时的目录引用及格式，仓库内查找路径使用本目录生成的索引。数值重跑需按相应分支的配置和断点恢复其原环境，使用的 Python 版本为 3.11.13、NumPy 为 2.3.5、SciPy 为 1.16.3。

原交付目录中的 PPT 后扩展为两页，早期单页版的哈希保留在原始验收记录。此处发布的是当前两页文件，其实测哈希见发布附件清单。 [原交付哈希记录](PL3D_51_20261214/核验记录/sha256.json)
