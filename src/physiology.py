"""
人体呼吸与肺循环生理常数 —— 全部为【文献常数】, 非本项目实测。
用于呼吸与血流模拟的边界条件。每项标注出处与测量条件。

与 morphgen-lung-3d 的小鼠常数(潮气量 200uL、呼吸 180/min)严格区分:
本模块只放人类成年静息值, 不混用。
"""

HUMAN_VENTILATION = {
    "tidal_volume_ml":        {"value": 500,  "range": (400, 600),
        "src": "West JB, Respiratory Physiology: The Essentials, 10th ed. 成年静息"},
    "respiratory_rate_per_min": {"value": 13, "range": (12, 16),
        "src": "West JB, 同上. 成年静息"},
    "total_lung_capacity_ml": {"value": 6000, "range": (4500, 7000),
        "src": "成年男性典型值; Horsfield 1968 铸型标本充气至 5000 mL"},
    "functional_residual_capacity_ml": {"value": 3000, "range": (2400, 3400),
        "src": "West JB, 同上"},
    "anatomical_dead_space_ml": {"value": 150, "range": (130, 180),
        "src": "Horsfield & Cumming 1968 自铸型推算: 气管隆嵴至小叶支气管 71 mL "
               "+ 上气道约 80 mL = 约 150 mL; 与单次呼吸法实测解剖死腔相符"},
    "lung_compliance_ml_per_cmH2O": {"value": 200, "range": (150, 250),
        "src": "West JB, 同上. 静态顺应性"},
    "airway_resistance_cmH2O_per_L_per_s": {"value": 1.5, "range": (1.0, 2.0),
        "src": "West JB, 同上. 自口至肺泡总气道阻力, 静息潮式呼吸"},
    "resistance_fraction_in_airways_over_2mm": {"value": 0.80,
        "src": "Macklem PT, Mead J. J Appl Physiol 22:395-401, 1967 "
               "(逆行导管实测: 大于约 2mm 的气道承担大部分阻力)"},
    "evidence": "LITERATURE_CONSTANT",
}

HUMAN_PERFUSION = {
    "cardiac_output_L_per_min": {"value": 5.0, "range": (4.5, 6.0),
        "src": "West JB, 同上. 成年静息; 肺血流量等于心输出量"},
    "mean_pulmonary_artery_pressure_mmHg": {"value": 15, "range": (12, 16),
        "src": "West JB, 同上"},
    "pulmonary_capillary_wedge_pressure_mmHg": {"value": 8, "range": (5, 10),
        "src": "West JB, 同上"},
    "pulmonary_vascular_resistance_mmHg_per_L_per_min": {"value": 1.4,
        "src": "由上两项推导: (15-8)/5.0 = 1.4"},
    "capillary_transit_time_s": {"value": 0.75, "range": (0.3, 1.0),
        "src": "West JB, 同上. 静息"},
    "evidence": "LITERATURE_CONSTANT",
}

# 气体与血液物性 (37 摄氏度)
FLUID_PROPERTIES = {
    "air_dynamic_viscosity_Pa_s": {"value": 1.90e-5,
        "src": "空气 37C 动力黏度标准值"},
    "air_density_kg_per_m3": {"value": 1.14,
        "src": "空气 37C, 1 atm, 饱和水汽"},
    "blood_dynamic_viscosity_Pa_s": {"value": 3.5e-3, "range": (3.0e-3, 4.0e-3),
        "src": "全血 37C, 正常红细胞压积"},
    "evidence": "LITERATURE_CONSTANT",
}

# 肺泡层定量 (供多尺度一致性交叉核验)
ALVEOLAR = {
    "n_alveoli_total": {"value": 480e6, "range": (274e6, 790e6),
        "src": "Ochs M et al. Am J Respir Crit Care Med 169:120-124, 2004 "
               "(体视学, 6 例人肺)"},
    "mean_alveolar_volume_um3": {"value": 4.2e6,
        "src": "Ochs M et al. 2004, 同上"},
    "alveolar_surface_area_m2": {"value": 143, "range": (120, 160),
        "src": "Gehr P, Bachofen M, Weibel ER. Respir Physiol 32:121-140, 1978"},
    "evidence": "MEASURED_LIT",
}

# 右上叶前段 (RB3) 的体积占比 —— 标注为待 CT 核验的先验
RB3_PRIOR = {
    "rul_fraction_of_total_lung": {"value": 0.20, "range": (0.17, 0.23),
        "src": "右上叶占全肺容积的常见报告范围; 本项目将以 CT 分割实测替换"},
    "b3_fraction_of_rul": {"value": 1/3.0,
        "src": "右上叶含尖段 B1、后段 B2、前段 B3 三个肺段的均分先验; "
               "实际分段体积差异大, 本项目将以 CT 分割实测替换"},
    "evidence": "PRIOR_TO_BE_REPLACED_BY_CT",
}


def rb3_volume_prior_ml():
    """RB3 体积先验 (mL)。DERIVED, CT 到位后作废。"""
    tlc = HUMAN_VENTILATION["total_lung_capacity_ml"]["value"]
    return tlc * RB3_PRIOR["rul_fraction_of_total_lung"]["value"] * RB3_PRIOR["b3_fraction_of_rul"]["value"]
