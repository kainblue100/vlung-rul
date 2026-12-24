"""
人肺腺泡模型 —— 全部几何参数取自 Haefeli-Bleuer & Weibel 1988 的
【人右上叶】硅橡胶铸型实测值 (与本项目目标肺段同一肺叶)。

本模块只做一件事: 按实测的代际尺寸与终止代数分布, 生成腺泡内气道树,
然后把生成结果反过来与原文 Table 4 的实测路径长度比对。
生成算法是本项目实现; 所有尺寸常数来自文献。
"""
import numpy as np
import morphometry as M

A = M.ACINUS

# 终止风险率 h(g) = 到达第 g 代的气道中成为肺泡囊的比例。
# 标定目标 (均为原文实测): 终止代数落在 6-12 代; 每腺泡肺泡囊数约 449
# (由 Nas = 13.6 + 2.33*V, V=187mm3 得出); 平均约 9 代。
# 注意: 不能直接用"终止代数频数"做权重 —— 二分树各代气道数按 2^g 增长,
# 必须用风险率才能同时满足总囊数与代数分布, 这一点在实现时验证过。
END_HAZARD = {6: 0.09, 7: 0.24, 8: 0.44, 9: 0.64, 10: 0.80, 11: 0.90, 12: 1.00}

# 长度标定系数: 见 docs 说明。
# 原文 Table 2 的逐代长度累加后, 路径长度比同文 Table 4 的实测路径长度长约 18%。
# 路径长度是该文的主测量量(全文目的即测它), 故以 Table 4 为准做单一比例标定。
# 该系数是【本项目标定值】, 不是文献值。
LENGTH_CALIBRATION = 0.845
# 段长变异: 原文各终止代路径长度 SD 约 0.6-1.5mm; 以逐段对数正态抖动再现。
LENGTH_CV = 0.18


def duct_length_um(gen: int) -> float:
    """导管段长度: 第1代 1330um -> 第10代 640um, 线性内插 (原文 Table 2/Fig 12)。"""
    g = np.clip(gen, 1, 10)
    return A["duct_length_um_gen1"] + (A["duct_length_um_gen10"] - A["duct_length_um_gen1"]) * (g - 1) / 9.0


def sac_length_um(gen: int) -> float:
    """肺泡囊长度: 第6代 1500um -> 第11代 780um, 线性内插 (含终末肺泡簇)。"""
    g = np.clip(gen, 6, 11)
    return A["sac_length_um_gen6"] + (A["sac_length_um_gen11"] - A["sac_length_um_gen6"]) * (g - 6) / 5.0


def duct_inner_diameter_um(gen: int) -> float:
    """导管内径: 第0代 500um -> 第10代 270um, 线性内插。"""
    g = np.clip(gen, 0, 10)
    return A["inner_diameter_um_gen0"] + (A["inner_diameter_um_gen10"] - A["inner_diameter_um_gen0"]) * g / 10.0


def draw_acinar_volume(rng):
    """按实测分布抽取腺泡体积 (mm3): 均值 187, SD 79, 近似对数正态, 截断到实测范围 51-459。"""
    m, sd = A["volume_mm3_mean"], A["volume_mm3_sd"]
    mu = np.log(m**2 / np.sqrt(sd**2 + m**2))
    sg = np.sqrt(np.log(1 + (sd / m) ** 2))
    lo, hi = A["volume_mm3_range"]
    for _ in range(100):
        v = float(rng.lognormal(mu, sg))
        if lo <= v <= hi:
            return v
    return float(np.clip(v, lo, hi))


def generate(rng=None, max_gen=14, calibrate_length=True, jitter=True, volume_mm3=None):
    """
    生成一个腺泡的分支表。返回 list of dict:
      {id, parent, gen, kind('duct'|'sac'), length_um, d_in_um, d_out_um}
    第 0 代为移行细支气管的【已肺泡化】部分 (实测均长 824um)。
    """
    rng = rng or np.random.default_rng(0)
    k = LENGTH_CALIBRATION if calibrate_length else 1.0

    # 腺泡体积 -> 段长与分支深度。两条关系均为原文实测回归:
    #   (4) Lp = 1.7 * Vsa^0.32     -> 段长随所供应单元体积按 0.32 次幂变化
    #   (1) Nas = 13.6 + 2.33 * Vac -> 肺泡囊数随体积线性增加, 折合分支深度 log2
    V = draw_acinar_volume(rng) if volume_mm3 is None else float(volume_mm3)
    Vref = A["volume_mm3_mean"]
    r = M.ACINUS_REGRESSIONS
    k *= (V / Vref) ** r["path_length_from_gen4_mm"]["exponent"]
    nas = r["n_alveolar_sacs"]
    depth_shift = np.log2(max(nas["intercept"] + nas["slope"] * V, 1.0) /
                          (nas["intercept"] + nas["slope"] * Vref))

    def _L(x):
        if jitter:
            x = x * float(rng.lognormal(-0.5 * LENGTH_CV**2, LENGTH_CV))
        return x * k

    segs = []
    meta = dict(volume_mm3=V, length_scale=k, depth_shift=float(depth_shift))
    # 第 0 代: 移行细支气管肺泡化段
    segs.append(dict(id=0, parent=-1, gen=0, kind='duct',
                     length_um=_L(A["transitional_bronchiole_alveolated_length_um"]),
                     d_in_um=duct_inner_diameter_um(0),
                     d_out_um=A["outer_diameter_um_const"]))
    frontier = [(0, 0)]   # (seg_id, gen)

    while frontier:
        sid, g = frontier.pop()
        if g >= max_gen:
            continue
        for _ in range(2):               # 实测分支因子 1.96, 按二分生成
            ng = g + 1
            # 体积越大, 终止越晚: 把风险率曲线整体右移 depth_shift 代
            hg = ng - depth_shift
            lo_g, hi_g = min(END_HAZARD), max(END_HAZARD)
            if hg <= lo_g:
                h = 0.0
            elif hg >= hi_g:
                h = 1.0
            else:
                g0 = int(np.floor(hg)); f = hg - g0
                h = (1 - f) * END_HAZARD.get(g0, 0.0) + f * END_HAZARD.get(g0 + 1, 1.0)
            is_sac = (rng.random() < h) or (ng >= max_gen)
            if is_sac:
                seg = dict(id=len(segs), parent=sid, gen=ng, kind='sac',
                           length_um=_L(sac_length_um(ng)),
                           d_in_um=A["sac_inner_diameter_um"],
                           d_out_um=A["outer_diameter_um_const"])
                segs.append(seg)
            else:
                seg = dict(id=len(segs), parent=sid, gen=ng, kind='duct',
                           length_um=_L(duct_length_um(ng)),
                           d_in_um=duct_inner_diameter_um(ng),
                           d_out_um=A["outer_diameter_um_const"])
                segs.append(seg)
                frontier.append((seg['id'], ng))
    segs[0]['_meta'] = meta
    return segs


def path_lengths_mm(segs, from_gen=1, subtract_terminal_cluster=True):
    """
    自 from_gen 起算到各肺泡囊末端的纵向路径长度 (mm), 与原文 Table 4 可比。
    原文路径长度【含】末端肺泡簇深度; 如需换算到"第一个肺泡->末端肺泡簇入口",
    需减去约 250um (原文说明)。
    """
    by_id = {s['id']: s for s in segs}
    out = {}
    res = []
    for s in segs:
        if s['kind'] != 'sac':
            continue
        total, cur = 0.0, s
        while cur is not None and cur['gen'] >= from_gen:
            total += cur['length_um']
            cur = by_id.get(cur['parent']) if cur['parent'] >= 0 else None
        if subtract_terminal_cluster:
            pass   # 原文 Table 4 本身含终末肺泡簇, 这里保持可比, 不减
        res.append((s['gen'], total / 1000.0))
    return res
