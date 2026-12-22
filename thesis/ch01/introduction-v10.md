# 第1章 绪论


## 1.1 研究背景与意义

### 1.1.1 长7段层状储层地应力非连续性的地质力学成因

现今地应力是地壳岩石变形与破裂的边界条件，也控制着流体注入和开采所引起的力学响应。对于法向与最小水平主应力方向一致的近似平面水力裂缝，最小水平主应力可用于近似表征总闭合应力。在沉积盆地中，最小水平主应力并不随深度平滑增加，而是随岩性变化，并在层界附近出现跃变（Zoback, 2007）。层间应力差的符号并非先验确定：黏土含量较高的泥页岩可通过黏塑性应力松弛积累较高的水平应力，从而成为应力屏障（Zoback & Kohli, 2019）；在构造水平应变作用下，刚度较大的砂岩则承担更高的水平应力，成为层段内的应力高点（Zoback, 2007）。两种机制的相对强弱，决定了裂缝倾向于被约束在砂体内部，还是向相邻泥质层扩展。

鄂尔多斯盆地三叠系延长组长7段为半深湖—深湖相富有机质泥页岩与重力流砂体频繁互层的源储共生层系，储集单元薄，纵向叠置频繁（付金华等，2019）；砂质纹层、薄夹层与原油聚集的关系表明，孔隙度、渗透率和含油饱和度具有强烈的纵向变化（郭芪恒等，2023）。长7段现今地应力随层系变化（Ju et al., 2020）。本文研究的B106井长7段中，物性好、含油饱和度高的砂体同时是层段内的高闭合应力层，被低应力泥质层上下包夹，与“泥岩隔层应力较高、可遮挡裂缝”的常规设计假设相反（第三章）。在这种配置下，于优质砂体内起裂的裂缝可能向相邻低应力层扩展，由地应力定义的力学层序与由孔渗和含油性定义的岩石物理层序在空间上并不一致。

本文将相邻层之间的最小水平主应力之差定义为层间应力差，将层界处的应力跃变称为层间应力非连续，并以此作为全文的核心物理量。

### 1.1.2 薄互层储层工程甜点与地质甜点匹配的正演需求

薄互层储层的选层通常归结为工程甜点与地质甜点的识别与匹配。地质甜点描述哪些层位含油并具有供液能力，由孔隙度、渗透率和含油饱和度等岩石物理参数刻画；工程甜点描述在给定注入条件下裂缝能够在哪些层位形成并保持有效支撑，是注入位置在层状应力场中的非局部力学响应：裂缝的缝高、主体位置和支撑剂落层取决于注入点上下一定范围内的层序、层厚和层间应力差，而不仅取决于注入点所在层的属性。由于二者分别受控于应力结构与储集条件，工程甜点与地质甜点之间并不存在稳定的一一映射关系，高产位置既可能位于优质砂体内部，也可能位于能够通过跨层扩展沟通多套砂体的应力低值层。

在只有单井地质力学资料、缺少多井孔渗饱数据约束区域地质甜点分布的条件下，难以先确定唯一的地质甜点再反求最优注入位置。更可行的途径是：由二维层状非均质地质—应力模型沿深度正演裂缝扩展与支撑剂铺置，获得不同层间应力配置下的裂缝形态与支撑分布，确定单井的工程甜点位置；再将这些裂缝形态与多种可能的地质甜点分布情景配对开展产能模拟，在敏感性分析框架下得到不同甜点分布条件下的优选结果。这一注入深度正演扫描有两个前提。其一，地质模型须能够表达层内横向变化。长7段重力流薄砂体的厚度常低于常规地震资料的垂向分辨率（Wang L J et al., 2025），裂缝尺度的砂泥配置需要在井震约束地质模型的基础上，以统计方法补充地震分辨率以下的横向非均质性。其二，裂缝模型在密集应力跃变界面处的求解须稳定可信。B106井长7段沿井分布九十余个内部层界，每个注入位置的裂缝前缘都需连续跨越多个界面，而经典尖端渐近关系以局部均匀应力为前提。界面处的前缘停滞、试算失败或截断面积，既可能源于应力屏障造成的物理受阻，也可能源于数值失效，后者将直接混入工程甜点的深度曲线。因此，在扫描之前需要阐明层界附近数值失效的产生机理，并评价求解的稳定性。

### 1.1.3 受限井场斜交水平井的裂缝扩展问题

理想条件下，水平井沿最小水平主应力方向布置，射孔簇处起裂的裂缝与远场应力方位一致。鄂尔多斯盆地庆城、合水等地区受黄土塬地貌及林缘区、水源区的限制，部分井场采用扇形井网，水平段以不同角度偏离最小水平主应力方向（汤继周等，2023；曹炜等，2024；张涛等，2024）。从地质力学角度看，这类井网构成了一组天然的方位对照：裂缝在近井受井筒方位控制起裂，在远场趋向远场应力方位，并在多簇诱导应力作用下发生转向、面外弯曲、排斥或汇合（Wang et al., 2023；李帅等，2025）。

斜交水平井使层间应力差与井筒方位两种约束同时作用于裂缝。水平段在选定层位着陆后，其方位又受地面条件限制而难以自由选择：层间应力差决定裂缝向哪些层位扩展，井筒方位改变裂缝相对于远场应力的初始几何关系，多簇诱导应力则重新分配局部应力。因此，垂向力学层序与水平应力方位应作为同一三维应力问题的两个方面加以研究，即将单一注入点上的层间约束认识拓展至斜交水平井的多簇裂缝系统。

### 1.1.4 水力压裂诱发微地震的观测约束

地下裂缝的几何形态难以直接观测。压裂过程中，裂缝尖端附近及周围岩体的张性破裂与剪切滑动辐射弹性波，形成可被井中或地面台阵记录的微地震事件。事件的空间分布、时空迁移和震源机制为裂缝扩展提供了独立的地球物理约束（Maxwell, 2010；Baig & Urbancic, 2010；Shapiro et al., 2002）。然而，事件云记录的是破裂发生的位置而非裂缝面本身，且受台阵几何、检测阈值和定位误差的影响。以微地震检验数值模型，需要由模拟的破裂过程正演合成事件目录，并在与观测一致的空间、时间和震级尺度上开展比较。

### 1.1.5 开采耗竭诱发的应力重分布与裂缝闭合

开采引起的孔隙压力下降是作用于地层的另一类扰动。根据孔隙弹性理论，储层收缩不仅提高有效应力，还通过储层与围岩之间的变形协调改变总应力，形成随位置和时间变化的应力路径，并可在围岩中引起应力集中乃至断层活化（Segall, 1989；Segall & Fitzgerald, 1998；Zoback & Zinke, 2002；Altmann et al., 2010）。在层状储层中，储层与围岩之间的刚度对比和储层几何共同控制这种载荷转移。

对于含水力裂缝的储层，裂缝面是孔隙压力变化最为集中的位置。裂缝导流计算中常令闭合总应力保持初始值，使有效闭合应力随裂缝压降等量增加；而按照应力路径理论，总法向应力本身也随耗竭发生变化。非平面裂缝的不同面片具有不同法向，即使处于相近的基质应力场，也会经历不同的法向应力路径。耗竭期的应力重分布同时包含储层内部的卸载与外围岩体的增载，后者通常归入应力拱效应，并被理解为对储层的附加挤压；但对于嵌入储层的裂缝，外围载荷演化究竟加剧还是缓解裂缝面闭合，取决于载荷传递路径与裂缝法向的相对关系，需要在等孔隙压力条件下通过载荷置换分析加以判定，难以由应力分布图直接推断。此外，开采初期裂缝孔压迅速下降，后期孔压趋于稳定而总应力仍在调整，单一的全时段路径系数难以描述这一分阶段过程。由此可见，注入期由力学层序和井筒方位决定的裂缝几何，将进一步调制开采期裂缝面上的应力演化，并为检验注入期评价所采用的闭合假设提供依据。

### 1.1.6 研究目的与意义

本研究以长7段层状储层为对象，围绕层间应力非连续，研究注入扰动下的裂缝扩展及工程甜点与地质甜点的匹配、诱发微地震响应，以及开采扰动下的裂缝面应力演化。其科学意义在于阐明层状地应力场中流体驱动裂缝的扩展规律、可观测响应与后续应力演化之间的联系；方法意义在于揭示应力非连续界面处PL3D数值失效的产生机理并评价求解稳定性，建立基于二维非均质层状正演扫描的工程甜点与地质甜点匹配方法，以及离散破裂过程的合成微地震正演方法、非平面裂缝曲面表征方法和裂缝面应力路径分析方法。研究结果亦可为受限井场条件下目标层位与水平段方位的选择提供地质力学依据。

## 1.2 国内外研究现状

### 1.2.1 层状地层地应力与非均质性表征研究

地应力剖面通常由测井资料结合孔隙弹性模型获得，并以小型压裂、漏失试验等实测数据标定（Zoback, 2007）。在开发区块中，测井解释与地震约束共同进入三维地质属性模型，Wang和Li（2024）针对合水南区长7段建立了页岩油地质模型。对于长7段重力流薄砂体，常规地震资料主频偏低、频带较窄，其垂向分辨率难以直接识别单砂体，需要拓频处理与井震联合反演才能预测砂体展布（Wang L J et al., 2025）；属性模型的横向网格尺寸因而通常大于裂缝尺度的砂泥配置变化。Bérard和Desroches（2021）讨论了地质结构及地质力学扰动对压裂表现的影响，表明仅依据井筒中心模型难以描述井外差异。如何在保留井震约束分层结构的同时，表达地震分辨率以下的横向应力变化，是裂缝扩展正演面临的输入问题。

### 1.2.2 甜点评价与裂缝跨层扩展研究

甜点评价通常综合地质、工程与开发条件。Qian等（2018）将多属性智能预测用于页岩油气甜点评价，夏宏泉等（2021）针对长7页岩油储层联合烃源岩品质、储层品质和完井品质预测甜点，He等（2023）总结了庆城油田长7页岩油的开发技术。工程侧多以可压性表征：袁俊亮等（2013）从岩石力学与测井资料出发构建了可压裂性评价方法，Bai（2016）指出岩石脆性与可压性并不等价，Yan等（2024）将压裂表现引入可压性评价。这些方法以逐深度属性或综合指数为主，难以保留邻层厚度、层序和屏障横向延续性对裂缝传播的非局部约束。

裂缝跨层扩展研究表明，层间应力差是控制缝高的主要因素（Simonson et al., 1978；Warpinski et al., 1982）。侯冰等（2021）的多甜点压裂试验、Hou等（2022）关于煤系地层穿层压裂射孔优化的研究，以及谢锦阳等（2024）关于苏里格砂泥薄互层穿层判别准则的研究，均表明垂向沟通取决于地层配置与注入位置；Fischer等（2009）从驱动应力梯度解释了裂缝两翼的不对称生长。裂缝闭合后的流动能力还取决于支撑剂的沉降与分布（Dontsov & Peirce, 2014；Shiozawa & McClure, 2016；Wang & Elsworth, 2018）以及沿缝的有限导流（Cinco-Ley et al., 1978）。

总体而言，甜点评价多以局部属性为依据，并依赖较为完备的多井资料；跨层扩展研究多针对给定层位或少量工况。二者之间缺少一个环节：在资料受限的单井条件下，于二维非均质层状模型中沿深度正演裂缝扩展与支撑剂铺置，归纳不同层间应力配置下的裂缝形态，并将其与多种地质甜点分布情景配对，从而在二者映射关系较弱的情况下评价工程甜点与地质甜点的匹配效果。

### 1.2.3 平面三维模型在应力非连续界面处的求解研究

平面三维模型在预设裂缝平面内求解二维流动与三维非局部弹性响应，能够保留非规则前缘而无需对整个岩体离散，适合高密度参数扫描（Detournay, 2016）。流体驱动裂缝的尖端存在由断裂韧性、流体黏性和滤失控制的多尺度渐近结构。Peirce和Detournay（2008）提出的隐式水平集算法（ILSA）通过近尖端渐近关系建立开度与前缘位置之间的联系，Dontsov和Peirce（2017）将韧性、黏性与滤失的组合渐近纳入同一前缘处理框架，Zia和Lecampion（2020）开发的PyFrac实现了相应的开源计算框架。

在ILSA中，带状（ribbon）单元的开度用于反演前缘距离，尖端部分充填单元的储液体积又依据渐近开度积分获得，前缘定位与尖端体积闭合相互依赖。经典渐近解假设尖端附近应力均匀，当测量尺度跨越应力跃变界面时，这一假设不再成立。Valov等（2023）将应力层修正渐近引入ILSA，Valov和Dontsov（2023）进一步分析了半无限裂缝的穿层问题，表明层界修正及其适用距离会影响粗网格上的穿层精度。对于二维非均质分层模型，单元中心赋值、真实层界与网格的相对位置以及前缘法向上的层界穿越顺序，会共同改变尖端所感知的应力结构。目前，针对这类数值失效产生机理的系统研究尚不充分；而注入深度正演扫描需要在同一地质场内反复跨越大量应力跃变，对这类非随机失效尤为敏感。

### 1.2.4 斜交水平井多簇裂缝非平面扩展与形态表征研究

多裂缝间的力学相互作用与进液竞争已有较为充分的研究。Wu和Olson（2015）将裂缝力学与井筒、裂缝流动耦合，分析了多簇同时扩展中的非均匀生长与非平面传播。离散晶格方法以弹簧网络表示岩体，通过局部连接的破坏描述裂缝形成，能够处理面外转向与多裂缝相互作用（Damjanac et al., 2016）。针对大角度斜交井，Wang等（2023）研究了水平应力差、注入排量、簇间距和井筒方位对裂缝偏转角与偏转距离的影响；汤继周等（2023）、曹炜等（2024）将诱导应力计算与离散格子压裂用于扇形井网分析；李帅等（2025）通过任意夹角多裂缝诱导应力解析模型和室内试验，揭示了变井距条件下跟端干扰的增强。

离散模型的输出为破坏节点点云，需经处理方能成为可度量的几何对象。从无序点集恢复曲面已有成熟的几何基础（Hoppe et al., 1992）；对于水力裂缝，重构还需保留分支与凹形前缘，并保持局部法向和缝宽属性。结构方程模型能够在预设结构中分解直接效应与中介效应（Rosseel, 2012），可用于组织“控制条件—一阶几何响应—派生形态描述”的层级关系。

已有研究多以偏转角、偏转距离描述斜交井裂缝，且多在单一目标层或给定应力差条件下讨论方位效应。层间应力差与井筒方位如何在同一多簇构型中共同改变裂缝的垂向穿层、面外转向与局部开度，仍缺少基于三维曲面的定量表征与归因。

### 1.2.5 水力压裂诱发微地震及其数值合成研究

微地震监测是观测水力裂缝扩展的主要地球物理手段。事件云的主方向和长短轴比反映裂缝的扩展方位与范围，但定位不确定性会改变事件云的外包络及据此解释的裂缝尺度（Maxwell, 2010）。事件的时空迁移可用触发前缘描述，Shapiro等（2002）据此由诱发微地震估计地层的水力扩散性质。地震矩张量反演表明，压裂诱发事件常含显著的张性与体积分量，不宜简单视为纯剪切破裂（Baig & Urbancic, 2010）。

在数值模型中，可依据颗粒或晶格黏结破坏时周围接触力的变化计算模拟事件的矩张量与矩震级（Hazzard & Young, 2002），从而生成合成微地震。Wang等（2023）结合合成与现场微地震分析了斜交井的近井裂缝转向。这种“数值正演—观测对比”的思路使微地震由定性的裂缝成像转变为对数值模型扩展方向、事件空间组织和时空迁移的定量约束。然而，在层间应力差与井筒方位同时变化的条件下，合成事件的空间分布和震源特征如何响应这两种控制量，及其与现场事件目录的系统对比，尚缺少研究。

### 1.2.6 耗竭诱发应力变化与裂缝面应力路径研究

开采引起的应力变化是储层地质力学的经典问题。Segall（1989）基于孔隙弹性理论解释了流体开采诱发的地震活动，Segall和Fitzgerald（1998）分析了储层收缩引起的邻近岩体应力变化，Zoback和Zinke（2002）讨论了Valhall和Ekofisk油田生产诱发的正断层活动及应力变化。Altmann等（2010）指出应力路径具有空间与时间依赖性，与储层几何及边界条件密切相关；Asaei等（2018）通过室内实验研究了孔压变化引起的应力拱及周围材料的承载响应。

应力路径研究已拓展至多段压裂水平井：Xiao等（2017）分析了含多段水力裂缝有界储层的非线性、时变应力路径，Wang和Weijermars（2023）区分了压裂、返排和生产阶段的应力状态及应力各向异性变化，Yin等（2025）研究了水力压裂井中诱导应力的动态演化。复杂裂缝进入孔隙弹性模型亦已有实现：Sangnimnuan等（2021）将两相流、地质力学与嵌入式离散裂缝模型相结合，模拟了多层储层中非平面裂缝周围的应力演化；Cusini等（2021）研究了嵌入式离散裂缝条件下多相流与地质力学的耦合离散；Liao等（2025）将变化的缝高、缝宽纳入非平面裂缝的流动模拟。对于裂缝本身，立方律给出了开度与流动能力之间的近似关系（Witherspoon et al., 1980），有效法向应力的变化通过开度改变裂缝的渗透性。

上述研究多以基质应力场或裂缝面积平均量描述耗竭效应，裂缝导流计算又常令闭合总应力保持不变。对于由层间应力差与井筒方位共同形成的非平面裂缝，耗竭引起的载荷重分布如何沿不同法向的面片转化为总法向应力与有效法向应力的变化，外围承载变化对裂缝闭合的作用方向如何，以及孔压趋于稳定后的应力调整如何描述，仍有待研究。

### 1.2.7 研究现状评述

综合上述研究，目前仍存在以下不足：

（1）甜点评价多以逐深度属性或综合指数为依据，缺少在单井资料条件下以裂缝扩展与支撑剂铺置正演刻画工程甜点、并与多种地质甜点分布情景配对的匹配方法，不同裂缝形态与地质甜点分布之间的有效匹配关系尚不清楚。

（2）上述正演扫描要求平面三维模型在密集应力跃变界面处稳定求解，但现有研究对层界附近数值失效的产生机理缺少系统分析，二维非均质层状模型中的求解稳定性缺少评价。

（3）斜交井多簇裂缝研究多在单一应力差或单一方位条件下开展，层间应力差与井筒方位的耦合作用缺少三维曲面尺度的定量表征与归因。

（4）合成微地震多用于定性验证裂缝方向，其空间分布和震源特征对层间应力差与井筒方位的响应，以及与现场事件目录的系统对比尚不充分。

（5）耗竭应力路径研究多采用均质或单一梯度的初始应力场，较少考虑层间应力非连续对衰减期载荷传递的影响，且多停留在基质应力或面积平均尺度，非平面裂缝面上逐面、分阶段的应力路径及其来源尚不明确，应力拱效应对裂缝闭合的作用方向缺少等孔隙压力条件下的定量检验，裂缝导流评价中总应力不变的假设亦缺少检验。

层间应力非连续贯穿上述五方面问题：它决定裂缝形态并影响两类甜点的匹配，是数值失效发生的位置，是多簇裂缝形态与微地震分布的两个控制量之一，并通过所形成的裂缝几何调制开采期的应力路径。本文以此为主线组织研究问题。

## 1.3 拟解决的关键科学问题

本文的总体科学问题为：**层状非均质地应力场中，层间应力非连续如何控制水力裂缝的扩展、诱发微地震响应及储层衰减过程中裂缝面的应力演化？**

本文从应力结构、扰动响应与观测约束三个层面组织这一问题：层间应力非连续构成地层的应力结构，流体注入与开采降压是作用于该结构的两类扰动，诱发微地震是注入扰动的地震学观测。据此提出以下三个科学问题。

### 1.3.1 二维层状非均质地层中PL3D数值失效机理与工程—地质甜点有效匹配机制

科学问题一：在层间应力非连续的二维非均质层状地层中，PL3D注入深度扫描在应力跃变界面处的数值失效如何产生，如何保证求解稳定？不同层间应力配置下形成的裂缝形态如何与可能的地质甜点分布有效匹配？

该问题依次包含两个环节，分别对应第二章和第三章。第一个环节是正演求解的稳定性：识别数值失效事件的空间分布，分析其与层界邻近程度和跨层方向的关系，结合尖端渐近关系在应力跃变处的适用条件分析可能的数值来源，并以解析基准和诊断标记评价扫描结果的稳定性与可信范围。只有完成这一环节，沿深度扫描得到的裂缝差异才能归因于地质力学条件，而不受非随机求解失败的干扰。第二个环节是工程甜点与地质甜点的匹配：由扫描结果归纳层间应力差控制下的裂缝形态，包括椭圆形、近圆形、长条形等基础扩展型以及上T型、下T型和工字型，结合支撑剂铺置确定单井的工程甜点位置；由于工程甜点与地质甜点之间映射关系较弱，研究不预设唯一的地质甜点分布，而是将不同裂缝形态与多种地质甜点分布情景配对开展产能模拟，阐明裂缝形态与地质甜点分布之间的有效匹配关系，得到不同甜点分布条件下的选层优选结果。

### 1.3.2 层间应力差与井筒方位共同控制下非平面多簇裂缝的扩展及其微地震响应

科学问题二：井筒偏离最小水平主应力方向时，层间应力差与井筒方位如何通过缝高约束和簇间应力干扰共同控制多簇裂缝的三维形态？这一扩展过程在诱发微地震的时空分布与震源特征上如何表现，能否与现场观测相互印证？

该问题在垂向约束之上引入水平应力方位，对应第四章和第五章。在观测层面，由离散破裂过程正演合成微地震，检验其空间分布、时空迁移和震源特征对两种控制量的响应及其与现场事件的对应关系；在几何层面，以重构的三维裂缝曲面为对象，区分外部控制量、直接力学响应与派生几何描述，阐明两种控制量的相对作用与传递路径。

### 1.3.3 储层衰减下非平面裂缝面的应力路径与导流能力演化机制

科学问题三：在层间应力非连续的分层应力场中，由层间约束与井筒方位共同形成的非平面裂缝在储层衰减引起的应力重分布中经历怎样的总法向应力与有效闭合应力路径？应力拱效应下外围岩体承载的变化加剧还是缓解裂缝面闭合，这种路径又如何改变裂缝的导流能力？

该问题对应开采扰动，即第六章。研究在固定裂缝面集与面积权重的条件下，沿面片分解总法向应力变化与孔压下降的贡献，并按衰减阶段区分应力路径；在等孔隙压力条件下置换子模型边界载荷，判定外围载荷演化对局部闭合的作用方向；以总法向应力恒定假设下的对比计算为参照，评价总法向卸载对导流能力衰减的影响，进而检验第三章导流计算中总应力不变的闭合假设。

## 1.4 主要研究内容

### 1.4.1 二维层状非均质储层PL3D数值失效机理与稳定性研究

本部分对应第二章。建立两类二维层状非均质地质—应力模型：一类为煤系太原组—本溪组区域综合模型，由57个分层单元组成，保留分层滤失，层界大多与网格中心行对齐，作为数值失效分析的主要对象；另一类为B106井长7段模型，由Petrel角点属性模型沿裂缝面截取二维剖面，以分层闭合应力为确定性部分，叠加一次生成并冻结的各向异性高斯相关扰动，以表征地震分辨率和原生网格以下的横向非均质性，作为不同地质输入下的核查对象，并直接为第三章提供裂缝几何。两类模型均采用统一弹性核，层状闭合应力作为空间载荷进入求解。

阐述PL3D模型的控制方程、普适尖端渐近关系、带状单元反演、尖端体积积分与前缘内外迭代。在注入深度扫描中按失效事件、试算步、起始状态和注入位置逐级统计数值失效，分析失效位置与层界邻近程度、前缘跨层方向之间的关系，并检验统计结论对首次出现及尖端方向、速度分层的稳定性；结合尖端渐近关系在应力跃变处的适用条件，解释层界附近数值失效的可能来源。此处求解稳定性指扫描过程的可重复性及非物理失效控制，不涉及时间离散格式的误差放大证明；不同数值机制的因果区分仍需受控检验。以均质径向裂缝的黏性主导与韧性主导解析解检验基础弹性—流动—前缘耦合的精度与质量守恒，并将压力异常等诊断标记随裂缝几何传递至第三章，以剔除标记算例的对照评价扫描结果的稳定性与甜点匹配结论的可靠性。

### 1.4.2 分层储层工程甜点与地质甜点的有效匹配机制研究

本部分对应第三章。以第二章B106二维应力场及PL3D注入深度扫描结果为基础，分析长7段砂体高应力、泥质层低应力的层间应力配置，以砂体—邻层应力差表征各砂体的垂向约束。工程侧，统计不同注入位置的裂缝面积与形态，归纳层间应力差控制下的基础扩展型（椭圆形、近圆形、长条形）、上T型、下T型和工字型裂缝，并在冻结末态几何中计算支撑剂输运，按有效支撑、部分支撑和无支撑分区统计逐层接触，确定单井的工程甜点位置。地质侧，以测井解释的孔隙度、渗透率和含油饱和度划分地质甜点，并以尺寸、导流能力和生产制度统一的标准缝沿深度正演分层孔隙介质流动，刻画各层的供液能力。

在匹配环节，以有效支撑区的逐层接触产能势作为连续匹配指标，并以实际缝形的三维有限导流流动计算检验其排序。考虑到工程甜点与地质甜点之间映射关系较弱、单井资料难以约束区域地质甜点分布，固定代表性裂缝形态与支撑分布，构建地质参数重排、均值化等多种地质甜点分布情景，开展裂缝形态—地质情景配对的产能模拟；同时通过层间应力差缩放与反向配置、冻结闭合应力及无支撑残余导流等敏感性分析，分离裂缝形态、支撑接触与闭合导流的作用，阐明不同裂缝形态与地质甜点分布之间的有效匹配关系，形成不同甜点分布条件下的选层优选图版。

### 1.4.3 受限井场下的多簇压裂裂缝弯曲扩展行为与合成微地震响应研究

本部分对应第四章。依据第三章得到的层间应力差对裂缝形态的控制规律，以目标层和上下隔层构成的三层模型表征斜交水平井的局部改造段，层间参数仅保留层间应力差。层间应力差的取值与第三章相衔接：B106主要砂体的砂体—邻层应力差为负，对应在高应力砂体内着陆的情形；在砂间低应力夹层着陆时，邻层为高应力砂体，对应正应力差的情形。据此在XSite离散晶格平台上设置0°、15°、30°、45°、60°和75°六个井筒方位角与−5、0、+5、+10 MPa四个层间应力差，开展五簇裂缝扩展模拟；后续拟在井筒方位角为0°的平面极限下，以经第二章基准检验的PL3D模型计算相同三层设置下的缝高与展布，进一步检验两类模型的对应关系。

接触力驱动的合成微地震正演作为后续研究内容，拟在现有几何与统计目录基线的基础上补充离散破裂信息：将晶格弹簧破坏按时空邻近关系聚合为震源事件，依据事件范围内接触力的变化计算地震矩张量与矩震级，并考虑观测几何下的检测阈值与定位误差，生成可与现场监测比较的合成事件目录。分析合成事件的空间分布、时空迁移、震级分布和震源类型随井筒方位与层间应力差的变化，后续在取得对应现场事件目录后，拟从事件云方位、长短轴比和近井集中程度等方面开展对比，检验模拟扩展过程与观测的对应性。

### 1.4.4 非平面多簇裂缝曲面重构与形成机制

本部分对应第五章。将第四章24个工况、120条簇尺度裂缝的破坏节点与缝宽数据重构为保留空间坐标的三角网格曲面，建立边界、分支、法向和几何积分的一致描述，并以点云保真度、网格质量和参数敏感性控制重构质量。提取表面积、投影尺度、缝高、缝宽、体积及目标层面积占比等描述量，结合局部诱导应力场解释形态差异。利用形态识别和结构方程模型检验“层间应力差、井筒方位—缝高、缝宽—平面展布”的结构路径，并以工况层面的统计检查约束解释范围；构型对照留作进一步检验。

### 1.4.5 储层衰减下的裂缝应力路径与导流能力研究

本部分对应第六章。建立由目标层与上下隔层组成的分层地质力学模型，各层分别赋予弹性与孔隙弹性参数，初始最小、最大水平主应力按层间应力差分层赋值，使储层衰减计算继承压裂阶段的层间应力非连续，而不采用均质或单一应力梯度的初始应力场。将第五章重构裂缝及其缝宽属性嵌入该模型，以井底降压驱动储层衰减，在统一初始条件下计算24组几何—应力组合的孔隙压力扩散、围岩承载变化及裂缝面应力演化，分析层间应力差通过初始应力配置与所继承的裂缝几何对衰减期载荷传递的影响。裂缝面总法向应力由界面法向接触本构直接恢复，不以基质最小水平主应力代替。在固定储层裂缝面集与面积权重的条件下，沿原生面片建立总法向应力、裂缝流体压力和有效闭合应力的时间序列，计算总法向应力路径系数与有效闭合应力路径系数及其空间分布，并按衰减阶段区分累计路径与分段路径；对孔隙压力已趋于稳定的后期，以有量纲的应力增量和局部总应力回升幅度代替路径系数。

在应力拱效应与载荷传递分析方面，对所选六个代表案例从原模型截取内部子模型，在保持子模型内孔隙压力场相同的条件下，分别施加实际演化的边界载荷与初始参考载荷并重新求解平衡，由二者裂缝面应力之差分离外围载荷演化对裂缝闭合的贡献，并比较不同子模型尺寸下的结果。同一裂缝几何与开度场的方位旋转对照留作后续研究，用于进一步分离井筒方位的独立作用。在导流能力演化方面，依据有效应力—水力开度本构由有效闭合应力增量更新开度，统计导流能力保持率与达到残余开度的面积比例；以总法向应力恒定假设下的对比计算为参照（该假设与第三章导流计算一致），量化总法向卸载对导流能力衰减的缓解作用。导流能力动态演化与保持初值两种条件下的产能对比留作后续研究，现阶段不将导流指标变化直接换算为产量变化。

弯曲非平面裂缝中的支撑剂输运尚难以可靠求解，本章不显式模拟支撑剂，以残余开度下限近似表征支撑作用，其敏感性仍待进一步检验。后续可将有效闭合应力路径代入第三章的产能模型，重算代表位置，进一步检验工程甜点与地质甜点匹配结果在储层衰减条件下的稳定性。

## 1.5 研究思路与技术路线

### 1.5.1 物理量定义与符号约定

全文应力以压缩为正。层间应力差 \(\Delta S\) 定义为

\[
\Delta S=S_{h,\mathrm{barrier}}-S_{h,\mathrm{reservoir}},
\]

正值表示邻层最小水平主应力高于目标层，负值表示目标层为应力高点。第三章的砂体—邻层应力差取砂体上、下邻层差的平均，与此同号；第三章对基础闭合应力偏差的缩放系数 \(\lambda\) 统一换算为 \(\Delta S\) 表述。同一位置的水平主应力差 \(S_H-S_h\) 描述水平转向驱动，与描述跨层约束的 \(\Delta S\) 相区分。井筒与最小水平主应力方向夹角（wellbore–stress direction angle，WSDA）定义为局部井筒轴向与初始最小水平主应力方向的夹角，与裂缝相对于井筒法线的偏转角相区分。

裂缝面片 \(f\) 的有效法向应力按有效应力原理定义为

\[
S'_{n,f}=S_{n,f}-\alpha_f\,p_f ,
\]

其中 \(S_{n,f}\) 为总法向应力，\(p_f\) 为裂缝流体压力，\(\alpha_f\) 为裂缝面的有效应力系数。开采阶段以面片压降 \(D_{p,f}=p_{f,0}-p_f>0\) 为自变量，定义总法向应力路径系数与有效闭合路径系数：

\[
\gamma_{n,f}=\frac{\Delta S_{n,f}}{\Delta p_f},\qquad
\kappa_{n,f}=\frac{\Delta S'_{n,f}}{D_{p,f}}=\alpha_f-\gamma_{n,f},
\]

面积等效值为 \(\kappa_{\mathrm{eq}}=\sum_f A_f\Delta S'_{n,f}\big/\sum_f A_f D_{p,f}\)。当 \(\kappa_{n,f}<\alpha_f\) 时，总法向应力卸载抵消了部分孔压下降的闭合作用；第三章的闭合假设相当于 \(\kappa_{n,f}=\alpha_f\)。上述关系由有效应力定义直接得到，其研究价值在于将应力路径落实到具有不同法向的实际裂缝面上。当面片压降低于设定门槛时，路径系数不再具有可辨识性，改以有量纲的应力增量描述。

为在各章之间以同一口径比较裂缝的垂向约束程度，定义目标层面积占比

\[
\eta_t=\frac{A_t}{A_f},
\]

其中 \(A_t\) 为位于目标层内的裂缝面积，\(A_f\) 为裂缝总面积。第三章由PL3D生产控制体按层交叠厚度计算，第五章由重构曲面按层位切分计算，第六章由储层内裂缝面片统计。

### 1.5.2 模型层级与数据传递

研究采用三个互补的模型层级。PL3D平面三维模型用于二维层状非均质模型中的注入深度正演扫描，是工程甜点求解的核心工具，第二章阐明其在应力跃变界面处的数值失效机理并评价求解稳定性；三维离散晶格模型用于允许面外偏转的多簇裂缝扩展及合成微地震正演；孔隙弹性有限元模型以继承层间应力非连续的分层初始应力场为基础，用于开采期的孔压扩散、承载重分布和裂缝面应力演化。三类模型通过统一的应力定义、共同指标和几何接口衔接：第四章拟通过PL3D平面极限基准和现场微地震对比，分别在模型和观测两个层面进一步约束离散晶格结果；第五章的重构曲面及其缝宽属性直接作为第六章的裂缝输入。支撑剂的作用在第三章的平面裂缝中显式计算，在第六章的非平面裂缝中以残余开度下限近似表征，其敏感性仍待进一步检验。

### 1.5.3 技术路线与章节安排

本文的技术路线如图1.1所示。图中自上而下依次为研究挑战、核心物理问题、科学问题、研究内容和主要创新成果五个层次；三列分别对应三个科学问题，各列自上而下构成“挑战—问题—内容—创新成果”的完整逻辑，并最终汇聚为论文题目。研究内容层中，各章以一句研究目标概括其核心工作，并标明章节之间的输入与输出。

第二章与第三章构成一条有先后顺序的方法链：二维层状非均质地质—应力建模，应力非连续界面处PL3D数值失效机理分析与稳定性评价，注入深度正演扫描与裂缝形态归纳，支撑剂铺置与工程甜点确定，最终与多种地质甜点分布情景配对得到选层优选结果。第二章是该方法链的前提，第三章是其结果。

第三章为第四章提供两项输入：一是层间应力差对裂缝形态的控制规律，使第四章能够将复杂层序简化为以层间应力差为参数的三层模型，而将自由度留给井筒方位；二是B106砂体—邻层应力差的符号与幅度，使第四章的负、正应力差工况分别对应在高应力砂体内与在砂间低应力夹层着陆两种情形。第四章的破坏点云经第五章重构为裂缝曲面，作为第六章的裂缝输入；第六章以总法向应力恒定假设下的对比计算检验第三章的闭合假设；将路径系数回代产能模型的检验留作后续研究。

图1.1 技术路线图

论文共分七章：第一章为绪论；第二章至第六章依次对应上述研究内容；第七章总结主要结论与创新点，并对后续研究进行展望。

## 1.6 论文的主要创新成果

结合现阶段已完成的计算与分析，论文的主要创新成果概括如下：

（1）提出了二维层状非均质地层中基于PL3D注入深度扫描的工程甜点与地质甜点有效匹配方法。针对应力跃变界面处的数值失效，统计识别了失效事件的空间分布，揭示了失效在层界附近集中、在前缘跨入高应力层时富集的特征，结合尖端渐近关系的适用条件解释了可能的数值来源，并以解析基准与诊断标记评价了扫描结果的稳定性；在此基础上，归纳了层间应力差控制下的基础扩展型、上T型、下T型和工字型裂缝形态，以单井工程甜点位置与多种地质甜点分布情景配对开展产能模拟，阐明了裂缝形态与地质甜点分布之间的有效匹配关系，得到了不同甜点分布条件下的选层优选结果，解决了单井资料条件下工程甜点与地质甜点映射关系弱、难以直接匹配的问题。

（2）提出了离散晶格模拟结果的非平面裂缝曲面重构与结构路径分析方法。通过点云过滤、局部参数化与拓扑保持三角剖分，将破坏节点点云重构为保留空间法向和缝宽属性的三维裂缝曲面，结合结构方程模型表征了层间应力差与井筒方位经由缝高约束、缝宽响应和平面展布关联于多簇裂缝形态变化的结构路径，解决了离散模拟结果难以跨工况定量比较与机制归因的问题。

（3）建立了储层衰减下非平面裂缝面应力路径与导流能力分析方法。在继承层间应力非连续的分层地质力学模型中，以接触本构直接恢复的裂缝面总法向应力为基础，在固定面集与面积权重下定义了面积等效有效闭合应力路径系数，并按衰减阶段区分累计路径与分段路径；通过所选六个代表案例的等孔隙压力子模型边界载荷置换分析，分离了外围载荷演化对裂缝闭合的条件贡献，揭示了耗竭期外围承载增强与裂缝面总法向卸载并存的应力重分布特征；以总法向应力恒定假设下的对比计算为参照，检验了注入期导流评价中总应力不变的闭合假设，解决了以基质最小水平主应力代替弯曲裂缝面法向应力、由应力分布图推断应力拱作用方向的问题。

## 参考文献

[1] ZOBACK M D. Reservoir geomechanics[M]. Cambridge: Cambridge University Press, 2007.

[2] ZOBACK M D, KOHLI A H. Unconventional reservoir geomechanics: Shale gas, tight oil, and induced seismicity[M]. Cambridge: Cambridge University Press, 2019.

[3] 付金华, 牛小兵, 淡卫东, 等. 鄂尔多斯盆地中生界延长组长7段页岩油地质特征及勘探开发进展[J]. 中国石油勘探, 2019, 24(5): 601-614.

[4] 郭芪恒, 李士祥, 金振奎, 等. 鄂尔多斯盆地延长组长7₃亚段页岩油特征及勘探方向[J]. 石油勘探与开发, 2023, 50(4): 767-781.

[5] JU W, NIU X B, FENG S B, et al. Predicting the present-day in situ stress distribution within the Yanchang Formation Chang 7 shale oil reservoir of Ordos Basin, central China[J]. Petroleum Science, 2020, 17(4): 912-924.

[6] WANG L J, WANG Y, JIA X R, et al. Thin gravity-flow sands identification based on harmonic spectrum extension: A case study of Chang 7 Member in Xunyi area, southern Ordos Basin[J]. Geophysical Prospecting for Petroleum, 2025, 64(5): 957-969.

[7] 汤继周, 王小华, 杜现飞, 等. 扇形井网体积压裂地质工程一体化参数优化方法[J]. 石油勘探与开发, 2023, 50(4): 845-852.

[8] 曹炜, 齐银, 马兵, 等. 鄂尔多斯盆地页岩油水平井扇形井网地质工程一体化开发实践[J]. 中国石油勘探, 2024, 29(3): 91-103.

[9] 张涛, 陈建文, 张洪军, 等. 页岩油多层系立体开发扇形井网布井方法研究[C]//2024油气田勘探与开发国际会议. 2024: IFEDC202418150.

[10] WANG X H, ZHANG F S, TANG M R, et al. Numerical investigation of hydraulic fracture deflection in large-angle oblique horizontal wells with staged multi-cluster fracturing[J]. Geoenergy Science and Engineering, 2023, 222: 211436.

[11] 李帅, 张广清, 薛小佳. 新型扇形井网体积压裂裂缝扩展规律及风险区划[J]. 中国石油大学学报（自然科学版）, 2025, 49(5): 174-182.

[12] MAXWELL S. Impact of microseismic location uncertainties on interpreted fracture geometries[J]. CSEG Recorder, 2010, 35(1).

[13] BAIG A, URBANCIC T. Microseismic moment tensors: A path to understanding frac growth[J]. The Leading Edge, 2010, 29(3): 320-324.

[14] SHAPIRO S A, ROTHERT E, RATH V, et al. Characterization of fluid transport properties of reservoirs using induced microseismicity[J]. Geophysics, 2002, 67(1): 212-220.

[15] SEGALL P. Earthquakes triggered by fluid extraction[J]. Geology, 1989, 17(10): 942-946.

[16] SEGALL P, FITZGERALD S D. A note on induced stress changes in hydrocarbon and geothermal reservoirs[J]. Tectonophysics, 1998, 289: 117-128.

[17] ZOBACK M D, ZINKE J C. Production-induced normal faulting in the Valhall and Ekofisk oil fields[J]. Pure and Applied Geophysics, 2002, 159: 403-420.

[18] ALTMANN J B, MÜLLER T M, MÜLLER B I R, et al. Poroelastic contribution to the reservoir stress path[J]. International Journal of Rock Mechanics and Mining Sciences, 2010, 47(7): 1104-1113.

[19] WANG L Y, LI S H. Geological modeling of shale oil in Member 7 of the Yanchang Formation, Heshui South Area, Ordos Basin[J]. Applied Sciences, 2024, 14(15): 6602.

[20] BÉRARD T, DESROCHES J. Geological structure, geomechanical perturbations, and variability in hydraulic fracturing performance at the scale of a square mile[J]. Geomechanics for Energy and the Environment, 2021, 26: 100137.

[21] QIAN K R, HE Z L, LIU X W, et al. Intelligent prediction and integral analysis of shale oil and gas sweet spots[J]. Petroleum Science, 2018, 15: 744-755.

[22] 夏宏泉, 赖俊, 李高仁, 等. 基于测井资料的页岩油储层甜点预测[J]. 西南石油大学学报（自然科学版）, 2021, 43(4): 199-207.

[23] HE Y H, XUE T, LI Z, et al. Development technologies for Triassic Chang 7 shale oil in Ordos Basin: A case study of Qingcheng Oilfield, NW China[J]. Petroleum Exploration and Development, 2023, 50(6): 1426-1444.

[24] 袁俊亮, 邓金根, 张定宇, 等. 页岩气储层可压裂性评价技术[J]. 石油学报, 2013, 34(3): 523-527.

[25] BAI M. Why are brittleness and fracability not equivalent in designing hydraulic fracturing in tight shale gas reservoirs[J]. Petroleum, 2016, 2(1): 1-19.

[26] YAN D, ZHAO L, SONG X, et al. Fracability evaluation model for unconventional reservoirs: From the perspective of hydraulic fracturing performance[J]. International Journal of Rock Mechanics and Mining Sciences, 2024, 183: 105912.

[27] SIMONSON E R, ABOU-SAYED A S, CLIFTON R J. Containment of massive hydraulic fractures[J]. Society of Petroleum Engineers Journal, 1978, 18(1): 27-32.

[28] WARPINSKI N R, SCHMIDT R A, NORTHROP D A. In-situ stresses: The predominant influence on hydraulic fracture containment[J]. Journal of Petroleum Technology, 1982, 34(3): 653-664.

[29] 侯冰, 武安安, 常智, 等. 页岩油储层多甜点压裂裂缝垂向扩展试验研究[J]. 岩土工程学报, 2021, 43(7): 1322-1330.

[30] HOU B, CUI Z, DING J H, et al. Perforation optimization of layer-penetration fracturing for commingling gas production in coal measure strata[J]. Petroleum Science, 2022, 19(4): 1718-1734.

[31] 谢锦阳, 侯冰, 何明舫, 等. 苏里格砂泥薄互储层缝控压裂造缝机制及穿层判别准则[J]. 石油勘探与开发, 2024, 51(5): 1150-1159.

[32] FISCHER T, HAINZL S, DAHM T. The creation of an asymmetric hydraulic fracture as a result of driving stress gradients[J]. Geophysical Journal International, 2009, 179(1): 634-639.

[33] DONTSOV E V, PEIRCE A P. Slurry flow, gravitational settling and a proppant transport model for hydraulic fractures[J]. Journal of Fluid Mechanics, 2014, 760: 567-590.

[34] SHIOZAWA S, MCCLURE M. Simulation of proppant transport with gravitational settling and fracture closure in a three-dimensional hydraulic fracturing simulator[J]. Journal of Petroleum Science and Engineering, 2016, 138: 298-314.

[35] WANG J, ELSWORTH D. Role of proppant distribution on the evolution of hydraulic fracture conductivity[J]. Journal of Petroleum Science and Engineering, 2018, 166: 249-262.

[36] CINCO-LEY H, SAMANIEGO-V F, DOMINGUEZ-A N. Transient pressure behavior for a well with a finite-conductivity vertical fracture[J]. Society of Petroleum Engineers Journal, 1978, 18(4): 253-264.

[37] DETOURNAY E. Mechanics of hydraulic fractures[J]. Annual Review of Fluid Mechanics, 2016, 48: 311-339.

[38] PEIRCE A, DETOURNAY E. An implicit level set method for modeling hydraulically driven fractures[J]. Computer Methods in Applied Mechanics and Engineering, 2008, 197(33-40): 2858-2885.

[39] DONTSOV E V, PEIRCE A P. A multiscale implicit level set algorithm (ILSA) to model hydraulic fracture propagation incorporating combined viscous, toughness, and leak-off asymptotics[J]. Computer Methods in Applied Mechanics and Engineering, 2017, 313: 53-84.

[40] ZIA H, LECAMPION B. PyFrac: A planar 3D hydraulic fracture simulator[J]. Computer Physics Communications, 2020, 255: 107368.

[41] VALOV A V, DONTSOV E V, BAYKIN A N, et al. An implicit level set algorithm for hydraulic fracturing with a stress-layer asymptote[J]. Engineering Fracture Mechanics, 2023, 292: 109662.

[42] VALOV A V, DONTSOV E V. On the layer crossing problem for a semi-infinite hydraulic fracture[J]. Engineering Fracture Mechanics, 2023, 293: 109730.

[43] WU K, OLSON J E. Simultaneous multifracture treatments: Fully coupled fluid flow and fracture mechanics for horizontal wells[J]. SPE Journal, 2015, 20(2): 337-346.

[44] DAMJANAC B, DETOURNAY C, CUNDALL P A. Application of particle and lattice codes to simulation of hydraulic fracturing[J]. Computational Particle Mechanics, 2016, 3: 249-261.

[45] HOPPE H, DEROSE T, DUCHAMP T, et al. Surface reconstruction from unorganized points[C]//Proceedings of the 19th Annual Conference on Computer Graphics and Interactive Techniques. New York: ACM, 1992: 71-78.

[46] ROSSEEL Y. lavaan: An R package for structural equation modeling[J]. Journal of Statistical Software, 2012, 48(2): 1-36.

[47] HAZZARD J F, YOUNG R P. Moment tensors and micromechanical models[J]. Tectonophysics, 2002, 356(1-3): 181-197.

[48] ASAEI H, MOOSAVI M, AGHIGHI M A. A laboratory study of stress arching around an inclusion due to pore pressure changes[J]. Journal of Rock Mechanics and Geotechnical Engineering, 2018, 10(4): 678-693.

[49] XIAO L, ZHAO G, QING H. Depletion-induced stress change in a hydraulically bounded reservoir with multistage fractured horizontal wells[J]. Journal of Natural Gas Science and Engineering, 2017, 45: 272-290.

[50] WANG J, WEIJERMARS R. Production-induced pressure-depletion and stress anisotropy changes near hydraulically fractured wells: Implications for intra-well fracture interference and fracturing treatment efficacy[J]. Geoenergy Science and Engineering, 2023, 222: 211450.

[51] YIN Z, ZHANG Y, ZHANG F, et al. Dynamic evolution mechanisms of induced stresses in hydraulically fractured wells: Incorporating real gas characteristics[J]. International Journal of Rock Mechanics and Mining Sciences, 2025, 195: 106298.

[52] SANGNIMNUAN A, LI J, WU K. Development of coupled two phase flow and geomechanics model to predict stress evolution in unconventional reservoirs with complex fracture geometry[J]. Journal of Petroleum Science and Engineering, 2021, 196: 108072.

[53] CUSINI M, WHITE J A, CASTELLETTO N, et al. Simulation of coupled multiphase flow and geomechanics in porous media with embedded discrete fractures[J]. International Journal for Numerical and Analytical Methods in Geomechanics, 2021, 45(5): 563-584.

[54] LIAO S, ZHANG Z, GUO D, et al. An integrated workflow for production simulation of non-planar complex fracture networks in fractured shale oil reservoirs[J]. Engineering Analysis with Boundary Elements, 2025, 178: 106296.

[55] WITHERSPOON P A, WANG J S Y, IWAI K, et al. Validity of cubic law for fluid flow in a deformable rock fracture[J]. Water Resources Research, 1980, 16(6): 1016-1024.
