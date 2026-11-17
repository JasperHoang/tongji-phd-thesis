"""产能模型参数。内部一律 SI；字段名带工程单位的在这里换算。

取值来源见《B106长7产能模拟参数清单》第 4 节：
【文献】有出处；【估算】经验关联式；【占位】无长7数据，必须做敏感性。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

MD_TO_M2 = 9.869233e-16          # 1 mD
UM2CM_TO_M3 = 1e-12 * 1e-2       # 1 μm²·cm（导流能力）
MPA = 1e6
DAY = 86400.0
G = 9.81


@dataclass(frozen=True)
class Fluid:
    mu_mPa_s: float = 1.35           # 地层原油黏度【文献1】
    B_o: float = 1.28                # 体积系数【估算】
    c_o_per_MPa: float = 1.5e-3      # 原油压缩系数【估算】
    rho_sc_kg_m3: float = 840.0      # 地面原油密度【文献10】，只用于 t/d 换算
    p_b_MPa: float = 11.0            # 饱和压力【估算 10–12】，p_wf 低于它时只告警


@dataclass(frozen=True)
class Rock:
    K_s_GPa: float = 40.0            # 颗粒体积模量【文献3】；S_m 按它重算，不直接读 CSV 列


@dataclass(frozen=True)
class Fracture:
    """导流三区。C = max(C_p, C_u)：C_p = C0·e^{-βp σ'}·w_p/w_lab，C_u = Cu0·e^{-βu σ'}。"""
    C0_um2cm: float = 15.0           # 40/70+70/140 混合砂拟合值【文献14】；单一 70/140 更低，取上限
    beta_p_per_MPa: float = 0.029    # 同上
    lab_conc_kg_m2: float = 10.0     # 实验铺砂浓度【占位】，SY/T 6302 常用 10 kg/m²；甲方提供后替换
    rho_s_kg_m3: float = 2650.0      # 石英砂密度，与支撑剂运移一致
    phi_m: float = 0.585             # 最大堆积浓度，与运移包 PHI_M 一致
    Cu0_um2cm: float = 1e-3          # 无支撑缝【占位】，文献区间 1e-4–3e-2
    beta_u_per_MPa: float = 0.10     # 无支撑缝应力敏感【占位】
    n_d: float = 1.0                 # 有效支撑判据 w_p ≥ n_d·d_p（构思稿取 1–2）
    trace_frac: float = 0.1          # w_p < trace_frac·d_p 视为无支撑（零散颗粒撑不住缝面）
    partial: str = "linear"          # 部分单层区：linear=按 w_p 线性缩放；unpropped=按无支撑；monolayer=按一层颗粒
    phi_f_pack: float = 0.415        # 充填层孔隙度 = 1 − phi_m，只用于缝内储集
    C_inf_um2cm: float = 1e4         # mode=infinite 时的导流能力（F_CD > 10³）

    def __post_init__(self) -> None:
        if self.partial not in ("linear", "unpropped", "monolayer"):
            raise ValueError(f"partial 只能是 linear/unpropped/monolayer：{self.partial}")
        if not 0.0 < self.trace_frac < self.n_d:
            raise ValueError("需要 0 < trace_frac < n_d")
        if self.Cu0_um2cm <= 0 or self.C0_um2cm < 0 or self.C_inf_um2cm <= 0:
            raise ValueError("Cu0、C_inf 须为正（C=0 会使缝—基质传导系数出现 0/0），C0 不能为负")


@dataclass(frozen=True)
class Grid:
    dy1_m: float = 0.05              # 法向首层厚度（构思稿 0.02–0.05；V1：减到 0.01 误差不变）
    ry: float = 1.3                  # 法向几何比。构思稿 1.4–1.6；V1 平板：1.6 累产误差 2.4%，1.3 为 1.2%
    rx: float = 1.3                  # 缝长方向足迹外几何比
    rz: float = 1.3                  # 深度方向足迹外几何比
    margin_x_m: float = 4.0          # 细网格比缝足迹宽出的距离
    margin_z_m: float = 4.0
    ext_factor: float = 1.5          # 外延长度 = ext_factor·2√(η_max t_end)。取 1 时最高 η 层边界处压降可达
                                     # erfc(1)=16% Δp；1.5 时 erfc(1.5)=3.4%，几何网格只多 2–3 层
    perf_half_m: float = 0.5         # 射孔段半长（注入列内 |u−u_s| ≤ 此值的缝面单元）


@dataclass(frozen=True)
class Schedule:
    dp_MPa: float = 3.0              # 生产压差，p_wf ≈ 12 MPa【建议值】
    days: float = 30.0
    report_days: tuple = (1.0, 3.0, 7.0, 15.0, 30.0)
    dt0_s: float = 60.0
    dt_growth: float = 1.1           # 构思稿 1.2；V1：1.2 使产量误差 3.5%，1.1 为 1.9%（30 天约 100 步）
    dt_max_s: float = DAY
    picard_tol: float = 2e-3         # 系数相对变化上限（k 与 C 的 max|Δln|）
    picard_max: int = 10
    max_cuts: int = 6


@dataclass(frozen=True)
class Config:
    mode: str = "actual"             # actual=三区导流；infinite=足迹内 C→∞
    coupling: bool = True            # False：k、C 固定在初始应力，即常系数
    matrix_stress_dependence: bool = True
    fracture_stress_dependence: bool = True
    beyond_table: str = "nearest"    # 层表以外：nearest=复制端层；seal=端层 k×1e-3
    fluid: Fluid = field(default_factory=Fluid)
    rock: Rock = field(default_factory=Rock)
    fracture: Fracture = field(default_factory=Fracture)
    grid: Grid = field(default_factory=Grid)
    schedule: Schedule = field(default_factory=Schedule)

    def __post_init__(self) -> None:
        if self.mode not in ("actual", "infinite"):
            raise ValueError(f"mode 只能是 actual/infinite：{self.mode}")
        if self.beyond_table not in ("nearest", "seal"):
            raise ValueError(f"beyond_table 只能是 nearest/seal：{self.beyond_table}")
        s = self.schedule
        if s.dp_MPa <= 0 or s.days <= 0 or s.dt0_s <= 0 or s.dt_growth < 1.0:
            raise ValueError("schedule 中压差、天数、步长需为正，增长比 ≥ 1")


def to_dict(cfg: Config) -> dict:
    return asdict(cfg)


def with_section(cfg: Config, section: str, **kw) -> Config:
    """返回把 cfg.<section> 的若干字段替换后的新 Config。"""
    return replace(cfg, **{section: replace(getattr(cfg, section), **kw)})
