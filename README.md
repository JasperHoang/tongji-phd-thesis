# 黄雷的博士论文

**层间应力非连续控制下水力裂缝扩展与储层衰竭应力演化**  
以鄂尔多斯盆地长7段为例

同济大学 · 海洋与地球科学学院 · 地球物理学

## 当前 LaTeX 正式稿

[阅读完整 PDF（262 页）](latex/graduate.pdf) · [浏览整个工程](latex/) · [主文件 graduate.tex](latex/graduate.tex) · [七章正文与附录](latex/chapters/) · [编译指南](latex/README.md)

2026 年 12 月 31 日合稿。含中英文摘要、七章正文、附录 A–D、126 幅图、37 张表、129 组编号公式及 160 条参考文献。第四章采用下载目录修订稿，第五章采用同济修订 v3。完整稿含作者个人信息，请勿擅自转发。

- [图件与绘图源文件](latex/figures/) · [Zotero 导出书目](latex/bib/references.bib) · [补充数据](latex/supplement/) · [章节来源与核对记录](latex/records/编译与核对说明.md)
- 进入 `latex` 目录，用 TeXstudio 打开 `graduate.tex`。本机使用 XeLaTeX 和 Biber，也可运行 `latexmk -xelatex graduate.tex`。
- PDF 使用 Git LFS 保存。下载 PDF 可打开上面的链接并选择下载。使用 Git 克隆后若仅得到 PDF 指针，在已安装 Git LFS 的环境中进入仓库根目录，执行 `git lfs pull --include="latex/graduate.pdf"` 即可取回原件。

## 早期 Word 稿与研究资料

[下载整稿 Word v16](https://github.com/JasperHoang/tongji-phd-thesis/releases/download/thesis-2026-12-22/thesis-v16.docx)　·　[阅读整稿 PDF，276 页](thesis/thesis-v16.pdf)　·　[第二章独立稿 v19](thesis/ch02/chapter-2-v19.docx)　·　[本次版本及附件](https://github.com/JasperHoang/tongji-phd-thesis/releases/tag/thesis-2026-12-22)

> 早期整合稿为 v16。第二章另有 v19，第六章另有[第 6.3 节释义修订稿](thesis/ch06/chapter-6-section-6.3.docx)。 完整稿 v16 于 11 月 22 日导出，未合入上述两份独立修订。第三章 12 月补充的算法和图版单列保存。本文为研究工作稿，留待审阅。

### 早期整稿的七章正文

下表页码为 Word v16 整稿的印刷页码。分章 PDF 保留原页眉和页码。第二、三章的题名取自正文章标题，原稿对应页眉还沿用旧题名。

| 章 | 研究内容与分章 PDF | 正文页 | 可编辑稿和配套资料 |
|---|---|---:|---|
| 一 | [绪论](thesis/pdf/ch01.pdf) | 1–14 | [独立稿 v10](thesis/ch01/introduction-v10.docx) · [整稿技术路线图](thesis/ch01/roadmap-v16.png) |
| 二 | [二维层状非均质储层 PL3D 数值失效机理与稳定性研究](thesis/pdf/ch02.pdf) | 15–48 | [独立稿 v19](thesis/ch02/chapter-2-v19.docx) · [流程图](thesis/ch02/figures) · [算例核查](thesis/ch02/checks) · [薄互层煤层 51 深度补充](thesis/ch02/coal-pl3d-51/README.md) |
| 三 | [分层储层工程甜点与地质甜点的有效匹配机制研究](thesis/pdf/ch03.pdf) | 49–108 | [第二、三章 v16](thesis/ch02-03/chapters-2-3-v16.docx) · [产能代码](thesis/ch03/productivity) · [双甜点图版](thesis/ch03/quadrants) |
| 四 | [受限井场下多簇压裂裂缝弯曲扩展行为与合成微地震响应研究](thesis/pdf/ch04.pdf) | 109–129 | [独立稿 v2](thesis/ch04/chapter-4-v2.docx) · [合成微地震算法](thesis/ch04/microseismic) · [XSite 理论译读](thesis/ch04/xsite-theory.docx) |
| 五 | [非平面多簇裂缝曲面重构与形成机理研究](thesis/pdf/ch05.pdf) | 130–163 | [独立稿](thesis/ch05/chapter-5.docx) · [点云与曲面](thesis/ch05/fracrecon3d) · [结构方程模型](thesis/ch05/sem) |
| 六 | [多簇裂缝储层开采诱导应力重分布与导流能力演化](thesis/pdf/ch06.pdf) | 164–212 | [第 6.3 节释义修订稿](thesis/ch06/chapter-6-section-6.3.docx) · [模拟程序](thesis/ch06/batch/runtime) · [应力路径报告](thesis/ch06/stress-paths/analysis-report.md) |
| 七 | [结论与展望](thesis/pdf/ch07.pdf) | 213–215 | 可编辑正文保存在整稿 Word 中 |

[封面、摘要与目录](thesis/pdf/front-matter.pdf)　·　[参考文献](thesis/pdf/references.pdf)　·　[附录 A–D、符号与公式](thesis/pdf/appendices.pdf)　·　[致谢、简历及声明](thesis/pdf/end-matter.pdf)

## 从结果追到计算

- **数值稳定性与选层**　先看[第二章数值问题](docs/01_numerical_problems.md)和[第三章预测流程](docs/02_prediction_workflow.md)，再查看 [v16 图表数据](v16-results/chapters)和[对照计算](v16-results/simulations)。[网格建模](thesis/ch03/productivity/code/productivity/model.py)与[产能求解入口](thesis/ch03/productivity/code/productivity/run_productivity.py)均在[九个源码文件的下载包](thesis/ch03/productivity.zip)中。
- **双甜点评价**　[12 月 21 日四象限图版](thesis/ch03/quadrants/四象限图版与算例.pdf)使用 90 s 零滤失基准组中的 106 个位置。[五份输入文件](thesis/ch03/quadrants/inputs.csv)已按校验值对应至仓库路径。[离线讲解包](thesis/ch03/quadrants.zip)附图件、数据和讲稿。[期刊衍生研究](thesis/ch03/related-study)采用 120 s 分层滤失等计算资料，两组统计口径应分开。
- **弯曲扩展与曲面重构**　由[合成微地震脚本](thesis/ch04/microseismic/ms_simulator_cn_checked.py)进入第四章。第五章可查 [24 组点云](thesis/ch05/fracrecon3d/data/xsite)、[STL 和 VTK 曲面](thesis/ch05/fracrecon3d/data/recon_outputs)与 [SEM 路径表](thesis/ch05/sem/full_output_2547538888/Table_SEM_paths.csv)。SEM 在本文指结构方程模型。
- **衰竭与导流能力**　查看[24 组计算输入](thesis/ch06/batch/inputs)、[逐簇时程](thesis/ch06/stress-paths/case_cluster_history.csv)和[离线研究网页](thesis/ch06/stress-paths/research_results.html)。[应力路径与三维数据包](https://github.com/JasperHoang/tongji-phd-thesis/releases/download/thesis-2026-12-22/ch06-stress-paths.zip)含 24 组原生裂缝面结果、12 组对照与 24 份 VTP 文件。

## 版本与使用说明

[逐项版本说明](thesis/README.md) · [文件与 SHA-256 清单](thesis/manifest.csv) · [原第二、三章资料导航](B106-README.md) · [原资料权利与来源](RIGHTS_AND_SOURCES.md)

继续使用原 B106 仓库的历史。原第二、三章目录、图鉴和模拟结果保持原路径。独立稿、研究图版与计算文件对应各自阶段，引用时按版本核对。旧版完整 Word 和配套附件见对应版本发布页。请勿公开分发含个人信息或受限资料的原件。
