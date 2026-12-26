# 论文版本和数据说明

[返回七章目录](../README.md)　·　[下载与校验](https://github.com/JasperHoang/tongji-phd-thesis/releases/tag/thesis-2026-12-22)

## 正文版本

| 资料 | 适用范围 |
|---|---|
| [完整稿 v16](thesis-v16.pdf) | 七章正文和文后部分。原交付记录为 276 页、184 组引文字段、132 条参考文献。本次仅核对文件与分卷，不更新文献字段。 |
| [第二、三章 v16](ch02-03/chapters-2-3-v16.pdf) | 两章合卷，便于独立阅读。整篇引用以完整稿为准。 |
| 第二章 v19 | [Word](ch02/chapter-2-v19.docx)于 11 月 28 日保存。[PDF](ch02/chapter-2-v19.pdf)和[四幅流程图](ch02/figures-v19.zip)由 11 月 27 日导出。Word 的校验值与当日登记值不同，PDF 保留作较早预览。 |
| 第二章薄互层煤层 PL3D 补充 | [51 深度归档](ch02/coal-pl3d-51/README.md)收录续算程序、逐深度终态、结果图件和验收。按历史排量达到 3.6 m³ 新增注液量。 |
| 第三章 12 月补充 | [产能计算](ch03/productivity/README.md)、[四象限图版说明](ch03/quadrants/图版使用说明.md)及[衍生研究](ch03/related-study)分别保留。第三章后续网格核查仍为暂停状态。 |
| 第四至六章独立稿 | 第四章为 11 月 8 日 v2，第五章为 11 月 8 日非平面曲面稿，第六章另有 11 月 10 日[第 6.3 节公式释义修订](ch06/chapter-6-section-6.3.docx)。其中对增量算子、法向投影等的增补说明未并入 v16。单章与整稿的图表、引用编号可有差异。 |
| [另存的早期整合稿](https://github.com/JasperHoang/tongji-phd-thesis/releases/download/thesis-2026-12-22/earlier-integration-saved-20261221.docx) | 原名为“黄雷_博士论文完整整合稿_20261109.docx”。12 月 21 日有保存记录，其第二、三章仍用早期题名。作为历史副本保留，未用它替换 v16。 |

## 数据和复核范围

- [第一章整稿用图](ch01/roadmap-v16.png)与 v16 Word 内嵌图逐字节一致，另附[配套 PDF](ch01/roadmap-v16.pdf)。[早期路线图 PDF](ch01/roadmap.pdf)和 [PNG](ch01/roadmap.png)保留术语修订版。整稿拆出的 11 份 PDF 在 [pdf](pdf) 文件夹内，依次覆盖全部 276 页。拆分时逐页核对了页尺寸、提取文字及同一缩放比例的渲染结果。全文搜索、跨章跳转请使用整稿。
- 第三章图版的 106 个位置与分层滤失研究的 134 个位置分组保存。[图版输入表](ch03/quadrants/inputs.csv)列出五个原始输入的仓库位置和校验值。部分脚本依赖外部输入和原始目录，重算前请在副本中调整输入输出路径。
- 第四章收录合成算法、示例与研究说明，未新增现场验证。第五章 [FracRecon3D](ch05/fracrecon3d) 为原曲面重构项目，相邻的 [sem](ch05/sem) 目录单独提供结构方程模型的输入、脚本和表格。原重构项目中同名缩写的预留说明不用于解释结构方程分析。点云到 120 行统计表的完整映射仍需复核。
- 第六章由[计算输入与求解器](ch06/batch)和[原生裂缝面结果](ch06/stress-paths)组成。将附件 ch06-stress-paths.zip 解压到 ch06/stress-paths 下，按相对路径补充 data、mechanical_controls 和 vtk 三个目录。附件内含逐文件 SHA-256。历史提取记录 extraction_failure.json 对应已解决的字段名问题，最新[核验记录](ch06/stress-paths/verification.json)单独保存。原始求解器各时步状态和临时检查点保留在本地。计算对照的适用范围见[研究报告](ch06/stress-paths/analysis-report.md)。
- [文件清单](manifest.csv)登记研究文件和版本附件的字节数及 SHA-256。清单不重复登记本说明、首页、历史导航和清单本身。工作环境、临时锁文件、逐页缓存、第三方论文全文库和私人工作记录未随本次整理上传。现有模拟结果沿用原研究，整理期间未重跑模拟。

## 第二、三章历史入口

[原始说明](../B106-README.md) · [v15 第二章证据](../chapters/chapter2_evidence/README.md) · [第三章历史正文及数据](../chapters/chapter3_history/README_从这里开始.md) · [原图鉴](../atlas/index.html) · [11 月 18 日版本](https://github.com/JasperHoang/tongji-phd-thesis/releases/tag/v2026.11.18)
