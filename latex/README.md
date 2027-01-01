# 黄雷 · 同济大学博士学位论文

[阅读全文](graduate.pdf)　[打开主文件](graduate.tex)　[核对版本和排版](records/编译与核对说明.md)　[按图号查原图](records/全稿图源核对.csv)　[按编号查页码](records/图表公式页码.csv)

中英文题名、学籍与导师信息保存在 [front/metadata.tex](front/metadata.tex)。本版是实名写作稿，封面年月按本人要求留空。请保留整个文件夹，发送给他人前留意封面和简历中的个人信息。

## 打开与修改

1. 双击桌面“博士论文正式稿”。TeXstudio 以 **graduate.tex** 为主文档。按 **F7** 查看已编译的 PDF，左侧书签可直接跳转到章、节、附录或参考文献。
2. 在 TeXstudio 里按 **Ctrl+O**，挑选下表的章节文件。修改后按 **Ctrl+S** 保存，再按 **F5** 编译并预览。全稿含高分辨率原图，编译时请等到 PDF 更新完成。
3. 平时修改正文只用 F5。新增或修改 Zotero 文献时按下文刷新书目。请在章节文件里改文稿，目录、图表编号、公式编号、参考文献序号由编译程序生成。

| 内容 | 编辑文件 | 配图和数据 |
| --- | --- | --- |
| 中英文摘要、关键词、主要符号 | [摘要](front/abstract.tex) · [符号表](front/notation.tex) | [封面](front/metadata.tex) |
| 第一章　绪论 | [ch01.tex](chapters/ch01.tex) | [原图](figures/ch01/) · [配套图源](figures/ch01/source/) · [可编辑流程图](figures/ch01/source/论文流程图_可编辑版_v2.pptx) |
| 第二章　层状非均质储层 PL3D 数值失效机理与稳定性研究 | [ch02.tex](chapters/ch02.tex) | [原图](figures/ch02/) · [新增图代码包](figures/ch02/source/) |
| 第三章　基于水力压裂改造效果的工程甜点评价与射孔层位优选 | [ch03.tex](chapters/ch03.tex) | [原图及附录 A 插图](figures/ch03/) · [配套图源和程序](figures/ch03/source/) |
| 第四章　受限井场下多簇压裂裂缝弯曲扩展行为与合成微地震响应研究 | [ch04.tex](chapters/ch04.tex) | [原图](figures/ch04/) |
| 第五章　非平面多簇裂缝曲面重构与形成机理研究 | [ch05.tex](chapters/ch05.tex) | [原图](figures/ch05/) · [可编辑图源](figures/ch05/source/) · [重构统计工作簿](supplement/第五章_重构与统计补充数据_来源副本.xlsx) |
| 第六章　不同井筒方位角下非平面裂缝的衰竭响应与有效法向应力演化 | [ch06.tex](chapters/ch06.tex) | [原图](figures/ch06/) · [24 组工况](supplement/第六章_24组工况对照.csv) |
| 第七章　结论与展望 | [ch07.tex](chapters/ch07.tex) | [章节来源](records/章节来源与版本.csv) |
| 附录 | [A 补充计算](chapters/appA.tex) · [B 重构统计](chapters/appB.tex) · [C 符号定义](chapters/appC.tex) · [D 公式汇编](chapters/appD.tex) | 附录 D 按编号调用正文公式，修改数学表达式只改正文。新增或删除编号公式后需同步附录 D 的调用清单。 |
| 文后材料 | [致谢](back/ack.tex) · [简历和成果](back/resume.tex) | 声明及授权页由模板生成 |

## 引用文献

1. 在本机 Zotero 中按题名或 DOI 查重。把要引用的条目加入顶层集合“博士文献”，复制条目详情里的 Better BibTeX 引用键。
2. 在支持的内容之后、句末标点之前插入 `\cite{引用键}`，多篇用英文逗号隔开。现有条目和键可查[全稿书目与 Zotero 对照表](records/全稿书目与Zotero对照.csv)，表内含本机跳转地址。[引用位置表](records/全稿引文位置.csv)可查章号和原文位置。
3. 保存章节，让 Zotero 保持运行，双击 [更新Zotero文献并编译.cmd](更新Zotero文献并编译.cmd)。看到 `PDF ready` 后查看全文。仅按 F5 会使用已经保存在工程里的书目，离线也能编译。

[刷新脚本](tools/refresh_zotero.py)通过本机 Better BibTeX 的 Better BibLaTeX 导出器读取题录，保留[已核对的条目键](bib/zotero-keys.json)，并扫描章节中新增的引用。它不会写入 Zotero。请在 Zotero 里维护题录，直接修改 [references.bib](bib/references.bib) 会在刷新时被覆盖。本稿的署名显示、英文题名及 DOI 补充保存在 [metadata-supplement.tex](bib/metadata-supplement.tex)，刷新后继续生效。

如果提示 `Missing or renamed Zotero keys`，请核对旧条目键、当前引用键、正文和补充设置。导出未通过时原书目会保留。若编译失败，请查看 graduate.log、graduate.blg，并检查外部阅读器是否锁定文件。

## 本机环境

TongjiThesis v1.8.0，学术型博士，单面排版。本机 TeX Live 2026 使用 XeLaTeX、Biber 和 latexmk。也可在本目录的 PowerShell 中执行以下命令。

```powershell
latexmk -xelatex -synctex=1 -interaction=nonstopmode -file-line-error -halt-on-error graduate.tex
```

引文、版面与章节来源核查范围见[合稿记录](records/编译与核对说明.md)。提交前请依据学院当年的要求核对封面、声明、保密和盲审信息。

