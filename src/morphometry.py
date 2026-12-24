"""
人肺形态学文献常数 —— 每一项都标注出处、测量条件与适用边界。
本模块不含任何本项目生成或推断的数值；生成值一律在别处计算。

证据分级（沿用 morphgen-lung-3d 规范）:
  MEASURED_LIT : 文献实测值
  FITTED_LIT   : 文献对实测数据的回归式
  DERIVED      : 由上述两类推导（在本文件中出现时注明推导链）
"""

# ---------------------------------------------------------------------------
# [1] Horsfield K, Cumming G. Morphology of the bronchial tree in man.
#     J Appl Physiol 24(3):373-383, 1968.
#     标本: 25岁男性尸检双肺, 肾衰竭死亡, 无肺病史; 树脂铸型;
#           充气至 5 L 吸气位, 4% 福尔马林固定。
#     计数方式: Horsfield order, 自末端向上数 (order 向上递增)。
# ---------------------------------------------------------------------------

HORSFIELD_SOURCE = {
    "citation": "Horsfield K, Cumming G. J Appl Physiol 24(3):373-383, 1968",
    "specimen": "单例 25 岁男性, 双肺树脂铸型, 充气 5 L",
    "n_specimens": 1,
    "limitation": "单一个体; 固定与充气状态非在体; 不代表人群变异",
}

# Table 2: 自铸型实测导出的非对称气道模型
# order_up -> (branch_count_whole_lung, diameter_mm, length_mm)
# 注: 气管(order 25)的直径与长度为实测值, 其余直径由三段回归式计算,
#     长度由 L = 1.10 + 2.57*D 计算 (D<=4mm), 见原文 Table 2 脚注。
HORSFIELD_TABLE2 = {
    25: (1,     16.0, 100.0),
    24: (1,     12.0,  40.0),
    23: (2,     10.3,  26.0),
    22: (2,      8.9,  18.0),
    21: (2,      7.7,  14.0),
    20: (3,      6.6,  11.0),
    19: (6,      5.7,  10.0),
    18: (8,      4.9,  10.0),
    17: (12,     4.2,  10.0),
    16: (14,     3.5,  10.0),
    15: (20,     3.3,   9.6),
    14: (30,     3.1,   9.1),
    13: (37,     2.9,   8.6),
    12: (46,     2.8,   8.2),
    11: (64,     2.6,   7.8),
    10: (85,     2.4,   7.4),
     9: (114,    2.3,   7.0),
     8: (150,    2.2,   6.7),
     7: (221,    2.0,   6.3),
     6: (341,    1.78,  5.7),
     5: (499,    1.51,  5.0),
     4: (760,    1.29,  4.4),
     3: (1104,   1.10,  3.9),
     2: (1675,   0.93,  3.5),
     1: (2843,   0.79,  3.1),
}
HORSFIELD_TABLE2_EVIDENCE = "MEASURED_LIT"

# 末端结构 (Table 2 下半部, order 以负值示意其在小叶内的相对位置)
TERMINAL_BRONCHIOLE = {
    "count_whole_lung": 27992,
    "diameter_mm": 0.60,
    "evidence": "MEASURED_LIT",
}
DISTAL_RESPIRATORY_BRONCHIOLE = {
    "count_whole_lung": 223941,   # Table 2 气管行 E 值
    "diameter_mm": 0.40,
    "evidence": "MEASURED_LIT",
}

# 三段直径回归: D_u = a * b^u  (mm), u = Horsfield order up
HORSFIELD_DIAMETER_REGRESSION = [
    {"order_min": 1,  "order_max": 6,  "a": 0.676, "b": 1.175},
    {"order_min": 7,  "order_max": 16, "a": 1.340, "b": 1.062},
    {"order_min": 17, "order_max": 25, "a": 0.330, "b": 1.161},
]
HORSFIELD_DIAMETER_REGRESSION_EVIDENCE = "FITTED_LIT"

# 长度-直径回归 (Fig. 14), 适用 D <= 4.0 mm
HORSFIELD_LENGTH_FROM_DIAMETER = {"intercept_mm": 1.10, "slope": 2.57, "d_max_mm": 4.0}
HORSFIELD_LENGTH_EVIDENCE = "FITTED_LIT"

# 末端呼吸性细支气管数 E 与 order 的关系 (Fig. 18)
HORSFIELD_E_FROM_ORDER = {"a": 45.7, "b": 1.39}   # E_u = 45.7 * 1.39^u
# 各 order 分支数 (Fig. 7)
HORSFIELD_N_FROM_ORDER = {"base": 1.38, "top_order": 25}   # N_u = 1.38^(25-u)

# 整体量
HORSFIELD_TOTALS = {
    "airway_volume_carina_to_lobular_ml": 71.0,
    "path_length_carina_to_distal_resp_bronchiole_cm": (7.7, 22.4),
    "divisions_carina_to_lobular_branch": {"min": 8, "max": 25, "mode": 14, "mean": 14.6},
    "divisions_within_lobule": {"min": 2, "max": 7},
    "evidence": "MEASURED_LIT",
}

# ---------------------------------------------------------------------------
# [2] Haefeli-Bleuer B, Weibel ER. Morphometry of the human pulmonary acinus.
#     Anat Rec 220:401-414, 1988.
#     标本: 2 例成人尸肺的【右上叶】硅橡胶铸型 (本项目目标区域所在肺叶)。
#     充气状态: 作者估计接近总肺容量, 保守估计约 90% TLC。
# ---------------------------------------------------------------------------

ACINUS_SOURCE = {
    "citation": "Haefeli-Bleuer B, Weibel ER. Anat Rec 220:401-414, 1988",
    "specimen": "2 例成人【右上叶】硅橡胶铸型; 福尔马林灌注固定尸肺",
    "n_specimens": 2,
    "n_acini_sampled": 209,
    "inflation": "约 90% TLC (作者保守估计)",
    "limitation": "2 个体; 固定尸肺; 腺泡定义自第一级呼吸性(移行)细支气管起算",
}

ACINUS = {
    "volume_mm3_mean": 187.0,
    "volume_mm3_sd": 79.0,
    "volume_mm3_range": (51.0, 459.0),
    "n_generations_mean": 9,
    "n_generations_range": (6, 12),
    "branching_factor": 1.96,          # N_end^(1/z), 范围 1.93-1.99
    "inner_diameter_um_gen0": 500.0,
    "inner_diameter_um_gen10": 270.0,
    "outer_diameter_um_const": 700.0,  # 含肺泡套筒, 各级近似恒定
    "sac_inner_diameter_um": 250.0,
    "duct_length_um_gen1": 1330.0,
    "duct_length_um_gen10": 640.0,
    "sac_length_um_gen6": 1500.0,
    "sac_length_um_gen11": 780.0,
    "terminal_alveolar_cluster_depth_um": 250.0,
    "path_length_mm_mean": 8.25,
    "path_length_mm_sd": 1.41,
    "transitional_bronchiole_alveolated_length_um": 824.0,
    "evidence": "MEASURED_LIT",
}

# Table 4: 纵向路径长度随终止代数变化 (mm)
# 终止代数 -> (自第1代起均值, SD, 自第4代起均值, SD)
ACINUS_PATH_LENGTH_BY_END_GEN = {
    6:  (5.34, None, 2.71, None),
    7:  (6.86, 0.95, 3.55, 0.90),
    8:  (7.45, 0.88, 4.10, 0.68),
    9:  (7.85, 1.04, 4.49, 0.62),
    10: (8.99, 1.35, 5.20, 0.70),
    11: (9.96, 1.45, 5.84, 0.77),
    12: (12.33, 0.34, 7.15, 0.34),
}

# 回归式
ACINUS_REGRESSIONS = {
    # 肺泡囊数 vs 腺泡体积(mm3), r=0.99
    "n_alveolar_sacs": {"intercept": 13.6, "slope": 2.33, "r": 0.99},
    # 移行细支气管直径(um) vs 腺泡体积(mm3), r=0.61
    "transitional_bronchiole_diameter_um": {"intercept": 389.0, "slope": 0.54, "r": 0.61},
    # 呼吸性细支气管直径(um) vs 亚腺泡体积(mm3), r=0.58
    "respiratory_bronchiole_diameter_um": {"intercept": 405.0, "slope": 0.63, "r": 0.58},
    # 自第4代起路径长度(mm) vs 亚腺泡体积(mm3), r=0.97
    "path_length_from_gen4_mm": {"coef": 1.7, "exponent": 0.32, "r": 0.97},
}
ACINUS_REGRESSIONS_EVIDENCE = "FITTED_LIT"


def horsfield_diameter_mm(order_up: int) -> float:
    """按 Horsfield 三段回归式给出某 order 的直径 (mm)。"""
    for seg in HORSFIELD_DIAMETER_REGRESSION:
        if seg["order_min"] <= order_up <= seg["order_max"]:
            return seg["a"] * (seg["b"] ** order_up)
    raise ValueError(f"order {order_up} 超出 Horsfield 回归适用范围 1-25")


def horsfield_length_mm(diameter_mm: float) -> float:
    """按 L = 1.10 + 2.57*D 给出长度 (mm)。D>4mm 时回归式不适用。"""
    r = HORSFIELD_LENGTH_FROM_DIAMETER
    return r["intercept_mm"] + r["slope"] * diameter_mm


def acinus_count_from_volume(volume_ml: float) -> float:
    """由肺实质体积估算腺泡数。推导链: 体积 / 腺泡均体积(187mm3)。DERIVED。"""
    return volume_ml * 1000.0 / ACINUS["volume_mm3_mean"]
