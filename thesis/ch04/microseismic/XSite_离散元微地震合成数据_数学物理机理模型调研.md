# XSite 与离散元微地震合成数据的数学物理机理模型调研

## 1 问题背景

在水力压裂数值模拟中，微地震合成数据通常用于表征裂缝扩展、天然裂缝激活、应力扰动传播以及压裂改造体积的空间演化特征。对于 XSite、离散元方法（Discrete Element Method, DEM）、颗粒流方法（Particle Flow Code, PFC）以及有限—离散元方法（Finite-Discrete Element Method, FDEM）而言，微地震事件并不是简单随机生成的点，而是由离散介质内部的键断裂、弹簧破坏、节理滑移和局部能量释放过程转化而来。

因此，XSite 或 DEM 中的合成微地震模型可以理解为一种“离散破裂—能量释放—震源事件”的转换框架。其基本思想是：首先通过力学计算或流固耦合计算获得岩体中微裂纹或节理面的失稳过程，随后根据断裂释放能量、滑移面积、滑移量或矩张量等参数计算事件震级，最后将空间和时间上接近的多个微裂纹聚类为一个合成微地震事件。

---

## 2 XSite 中合成微地震事件的物理来源

### 2.1 XSite 的离散格子与 SRM 模型基础

XSite 基于 lattice method 和 Synthetic Rock Mass（SRM）思想建立岩体破裂模型。其 lattice 方法源于离散元方法，但与传统颗粒接触模型不同，XSite 将岩体表示为由节点和弹簧组成的离散系统。节点具有质量，节点之间通过法向和切向弹簧相互连接。当弹簧中的应力达到强度阈值时，弹簧发生脆性破坏，从而形成微裂纹。

对于已有天然裂缝或节理，XSite 采用 smooth-joint model 进行描述。该模型允许节理面发生滑移、张开和闭合，因此可以模拟天然裂缝在压裂过程中的再激活行为。由此，XSite 中的合成微地震事件主要来自两类破裂过程：一类是新生微裂纹事件，另一类是已有节理面的滑移事件。

### 2.2 新生微裂纹事件

新生微裂纹事件通常对应 tensile bond break，即拉伸键断裂或弹簧破坏。当水力压裂过程中流体压力升高、有效应力降低或局部拉应力超过岩石抗拉强度时，连接节点的弹簧发生脆性断裂。弹簧断裂导致局部应力重新分布，并释放一部分储存在系统中的弹性能量。

该过程可概括为：

\[
\text{fluid pressure increase}
\Rightarrow
\text{effective stress reduction}
\Rightarrow
\text{bond breakage}
\Rightarrow
\text{microcrack}
\Rightarrow
\text{synthetic microseismic event}
\]

在能量计算上，新生微裂纹事件通常可由断裂弹簧附近的瞬态应变能变化或动能变化估计其辐射能量。若用 \(\Delta U\) 表示局部应变能释放，则事件震级可采用能量型关系表示为：

\[
M \propto \log_{10}(\Delta U)
\]

其中，\(\Delta U\) 越大，表示弹簧断裂释放的能量越高，相应合成事件震级越大。

### 2.3 已有节理滑移事件

除新生微裂纹外，XSite 还将已有天然裂缝或节理面滑移视为微地震事件的重要来源。在压裂流体作用下，节理面上的有效法向应力降低，同时裂缝诱导应力会改变节理面剪应力状态。当节理面满足剪切滑移条件时，已有天然裂缝被激活，并产生微地震事件。

节理滑移可用 Mohr-Coulomb 型准则描述：

\[
\tau \geq c+\sigma_n'\tan\varphi
\]

式中，\(\tau\) 为节理面剪应力，\(c\) 为黏聚力，\(\sigma_n'\) 为有效法向应力，\(\varphi\) 为内摩擦角。由于流体压力升高会降低有效法向应力，因此节理更容易发生滑移失稳。

对于已有节理滑移事件，其释放能量可由滑移面积、滑移量和介质弹性性质估计：

\[
M_0=\mu A D
\]

式中，\(M_0\) 为地震矩，\(\mu\) 为剪切模量，\(A\) 为滑移面积，\(D\) 为平均滑移距离。进一步可由矩震级公式计算事件震级：

\[
M_w=\frac{2}{3}\left(\log_{10}M_0-9.1\right)
\]

其中，\(M_0\) 的单位为 N·m。

---

## 3 XSite 中流固耦合对微地震事件的控制

XSite 中的微地震事件生成嵌入在流固耦合裂缝扩展过程中。流体并非在固定裂缝网络中流动，而是通过由破裂弹簧中心或已有节理交切位置组成的动态管网流动。当新的微裂纹形成后，流动管网随之更新，并与已有流动路径连通。

该耦合过程可概括为：

\[
\text{solid deformation}
\leftrightarrow
\text{fracture aperture}
\leftrightarrow
\text{fluid pressure}
\leftrightarrow
\text{effective stress}
\leftrightarrow
\text{bond breakage or joint slip}
\]

在离散力学层面，节点运动方程可抽象表示为：

\[
m_i\ddot{\mathbf{u}}_i
=
\sum_j
\left(
\mathbf{F}_{ij}^{n}
+
\mathbf{F}_{ij}^{s}
\right)
+
\mathbf{F}_{i}^{p}
+
\mathbf{F}_{i}^{ext}
\]

式中，\(m_i\) 为节点质量，\(\mathbf{u}_i\) 为节点位移，\(\mathbf{F}_{ij}^{n}\) 和 \(\mathbf{F}_{ij}^{s}\) 分别为法向弹簧力和切向弹簧力，\(\mathbf{F}_{i}^{p}\) 为流体压力作用，\(\mathbf{F}_{i}^{ext}\) 为外部载荷。

在流体流动层面，裂缝或管网流量可用立方律形式近似表示：

\[
q_{ij}
=
-\frac{b_{ij}^{3}}{12\mu}
\frac{p_i-p_j}{l_{ij}}
\]

式中，\(q_{ij}\) 为节点 \(i\) 与节点 \(j\) 之间的流量，\(b_{ij}\) 为裂缝开度，\(\mu\) 为流体黏度，\(p_i-p_j\) 为压力差，\(l_{ij}\) 为流动路径长度。该表达说明，裂缝开度对流体传导能力具有三次方控制作用，因此局部裂缝张开会显著增强流体流动，并进一步促进远端裂纹扩展和节理激活。

---

## 4 DEM/PFC 中声发射与微地震合成模型

### 4.1 键断裂与微裂纹事件

在 DEM/PFC 的 bonded-particle model 中，岩石通常由颗粒及颗粒间胶结键组成。当颗粒间键达到强度准则并发生断裂时，该断裂被视为一个微裂纹。若在压裂模拟或岩石加载模拟中记录每一次键断裂的位置、时间和释放能量，则可以生成声发射或微地震事件目录。

其基本过程为：

\[
\text{bonded particle system}
\Rightarrow
\text{bond force reaches strength criterion}
\Rightarrow
\text{bond breakage}
\Rightarrow
\text{microcrack}
\Rightarrow
\text{AE or MS event}
\]

常见的键断裂准则包括拉伸破坏和剪切破坏。拉伸破坏可写为：

\[
\sigma_n \geq \sigma_t
\]

剪切破坏可写为：

\[
\tau \geq c+\sigma_n\tan\varphi
\]

其中，\(\sigma_n\) 为法向应力，\(\sigma_t\) 为抗拉强度，\(\tau\) 为剪应力，\(c\) 为黏聚力，\(\varphi\) 为内摩擦角。

### 4.2 基于能量释放的震级计算

Hazzard and Young 关于 bonded-particle model 声发射模拟的经典思想是：每一次键断裂都会造成局部能量重新分配，破裂后的颗粒动能变化或局部应变能释放可以作为声发射事件能量的估计。若多个键断裂在空间和时间上接近，则可以将它们聚类为同一个声发射或微地震事件。

能量型震级计算可表示为：

\[
M = a\log_{10}E+b
\]

式中，\(E\) 为释放能量或辐射能量，\(a\) 和 \(b\) 为经验系数。若采用类似地震学的能量—震级关系，则震级随能量对数增加。

### 4.3 微裂纹聚类

离散元计算中，单个键断裂往往尺度较小，不能完全对应现场监测到的一个微地震事件。因此，通常需要对空间和时间上相邻的多个微裂纹进行聚类。设多个微裂纹满足：

\[
|\mathbf{x}_i-\mathbf{x}_j| \leq r_c
\]

且

\[
|t_i-t_j| \leq t_c
\]

则可将其归并为同一个声发射或微地震事件。其中，\(r_c\) 为空间聚类半径，\(t_c\) 为时间聚类窗口。聚类后事件的位置可取多个微裂纹位置的能量加权中心：

\[
\mathbf{x}_{event}
=
\frac{\sum_i E_i\mathbf{x}_i}{\sum_i E_i}
\]

事件总能量可写为：

\[
E_{event}=\sum_i E_i
\]

---

## 5 基于矩张量的微地震合成模型

### 5.1 矩张量计算

能量型模型能够描述事件强弱，但难以识别震源破裂类型。为了进一步区分拉伸、剪切和混合型破裂，DEM/PFC/FDEM 中常引入矩张量模型。其基本思想是：微裂纹形成时，接触力或节点力发生突变，力变化与力臂的乘积可以用于构造震源矩张量。

对于单个微裂纹事件，矩张量可表示为：

\[
M_{ij}=\Delta F_i L_j
\]

其中，\(\Delta F_i\) 为第 \(i\) 个方向上的力变化，\(L_j\) 为力臂向量分量。对于由多个微裂纹聚类形成的事件，矩张量可叠加为：

\[
M_{ij}=\sum_k \Delta F_{ik}L_{kj}
\]

其中，\(k\) 表示事件内第 \(k\) 个微裂纹或破裂节点。

### 5.2 标量地震矩与矩震级

由矩张量可进一步计算标量地震矩 \(M_0\)。对于矩张量特征值为 \(m_1\)、\(m_2\)、\(m_3\) 的情况，标量地震矩可通过特征值组合计算。随后可采用标准矩震级公式：

\[
M_w=\frac{2}{3}\left(\log_{10}M_0-9.1\right)
\]

这种方法能够把离散元中的局部力学破裂与地震学中的震源参数建立联系，从而使合成微地震结果更接近真实监测数据的解释体系。

### 5.3 矩张量分解与破裂类型识别

矩张量可以分解为各向同性成分、双力偶成分和补偿线性矢量偶极成分：

\[
\mathbf{M}
=
\mathbf{M}_{ISO}
+
\mathbf{M}_{DC}
+
\mathbf{M}_{CLVD}
\]

其中，\(\mathbf{M}_{ISO}\) 表示体积张开或闭合成分，通常与张裂或压密有关；\(\mathbf{M}_{DC}\) 表示双力偶剪切成分，通常对应剪切滑移；\(\mathbf{M}_{CLVD}\) 表示补偿线性矢量偶极成分，常用于描述非双力偶型复杂破裂。

基于矩张量分解，可以进一步判断事件是拉伸型、剪切型、压剪型还是拉剪混合型。这对于水力压裂微地震解释尤为重要，因为水力裂缝扩展过程中既包含张开型破裂，也包含天然裂缝面的剪切滑移。

---

## 6 XSite/DEM 机制模型与统计型微地震分布模型的关系

已有的统计型微地震分布模型通常通过近井筒、中间区和远场区的概率分配来生成事件位置，并通过滑移面积和滑移量估计震级。这类模型具有实现简单、参数可控、便于生成多情景对比结果的优点，但其事件并不直接来源于逐个弹簧断裂或节理滑移过程。

相比之下，XSite、DEM、PFC 和 FDEM 中的合成微地震属于机制型模型。其事件生成逻辑是先求解离散介质破裂、节理滑移和流固耦合响应，再由能量释放或矩张量计算得到事件震级和震源机制。

两类模型之间可以建立如下对应关系：

| 统计型微地震模型 | XSite/DEM 机制模型 | 物理含义 |
|---|---|---|
| 近井筒事件概率高 | 近井筒弹簧断裂和节理滑移密集 | 高净压力和强应力扰动导致破裂集中 |
| 远场事件概率高 | 裂缝尖端推进和远场天然裂缝激活 | 低应力差或高连通性条件下裂缝网络向远场扩展 |
| 震级由滑移面积和滑移量计算 | 节理滑移事件由滑移面积、滑移量和弹性性质计算 | 与地震矩模型一致 |
| 随机事件聚集 | 空间—时间邻近微裂纹聚类 | 与 DEM/PFC 中 AE clustering 思想一致 |
| 事件沿趋势线推进 | 裂缝尖端扩展和动态管网更新 | 与流固耦合裂缝扩展过程对应 |

因此，统计型模型可被视为对 XSite/DEM 机制模型的降阶近似。若用于论文或报告，应明确说明其并未直接求解每一次键断裂，而是借鉴离散元微地震合成思想，将微裂纹形成、天然裂缝滑移和能量释放过程简化为区域概率分布、前缘扩展速率和震级计算函数。

---

## 7 推荐论文表述

水力压裂过程中，流体压力升高和有效应力降低会诱导岩体内部微裂纹扩展及天然裂缝滑移。离散元或格子模型通常将岩体表示为由节点、颗粒或弹簧连接构成的离散系统，当法向或切向连接达到强度准则时发生脆性破坏，破坏单元被视为微裂纹。基于 XSite 的合成微地震思想，新生微裂纹事件可由弹簧断裂附近的瞬态应变能变化估计其辐射能量，而已有天然裂缝滑移事件则可由滑移面积、滑移量及周围介质弹性性质计算其能量释放。进一步地，空间和时间上相邻的多个微裂纹可聚类为一个微地震事件，并通过能量型或矩张量型模型计算事件震级及震源机制。由此，微地震合成数据本质上是离散破裂过程、流固耦合响应和震源能量转换共同作用的结果，而非单纯的随机点过程。

---

## 8 参考资料与文献

[1] Itasca Consulting Group. XSite Background[EB/OL]. Itasca Consulting Group.  
https://www.itascacg.com/software/xsite-background

[2] Itasca Consulting Group. Hydro-mechanical Coupling and Flow in XSite[EB/OL]. Itasca Consulting Group.  
https://www.itascacg.com/software/hydro-mechanical-coupling-and-flow-in-xsite

[3] Itasca Consulting Group. Microseismicity in XSite[EB/OL]. Itasca Consulting Group.  
https://www.itascacg.com/software/microseismicity-in-xsite

[4] Environmental Expert / Itasca Software. XSite 3.0: Three-Dimensional Hydraulic Fracturing Numerical Simulation Program Software[EB/OL].  
https://www.environmental-expert.com/software/xsite-version-30-three-dimensional-hydraulic-fracturing-numerical-simulation-program-software-685948

[5] Hazzard J F, Young R P. Simulating acoustic emissions in bonded-particle models of rock[J]. International Journal of Rock Mechanics and Mining Sciences, 2000, 37(5): 867–872.

[6] Hazzard J F, Young R P. Moment tensors and micromechanical models[J]. Tectonophysics, 2002, 356: 181–197.

[7] Hazzard J F, Young R P. Dynamic modelling of induced seismicity[J]. International Journal of Rock Mechanics and Mining Sciences, 2004, 41(8): 1365–1376.

[8] Potyondy D O, Cundall P A. A bonded-particle model for rock[J]. International Journal of Rock Mechanics and Mining Sciences, 2004, 41(8): 1329–1364.

[9] Caulk R A. Modeling acoustic emissions in heterogeneous rocks during tensile fracture with the Discrete Element Method[J]. Open Geomechanics, 2020, 2: 1–19. DOI: 10.5802/ogeo.5.

[10] Cai W B, Gao K, Wu S, Long W. Moment Tensor-Based Approach for Acoustic Emission Simulation in Brittle Rocks Using Combined Finite-Discrete Element Method (FDEM)[J]. Rock Mechanics and Rock Engineering, 2023. DOI: 10.1007/s00603-023-03261-y.

[11] Hanks T C, Kanamori H. A moment magnitude scale[J]. Journal of Geophysical Research, 1979, 84(B5): 2348–2350.

---

## 9 可进一步拓展的检索关键词

- XSite microseismicity synthetic events
- XSite hydro-mechanical coupling lattice model
- DEM synthetic microseismicity hydraulic fracturing
- PFC acoustic emission bonded particle model
- bond breakage acoustic emission simulation
- moment tensor acoustic emission DEM
- FDEM acoustic emission moment tensor
- hydraulic fracturing induced microseismicity DEM
