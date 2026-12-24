"""
气道树上的通气分配与阻力计算。

阻力模型:
  层流段用 Poiseuille: R = 8*eta*L / (pi*r^4)
  大气道按 Pedley 修正考虑入口效应与非完全发展流:
    Z = R_poiseuille * gamma * sqrt(Re * d / L) / 4,  gamma = 1.85
    取 max(1, 该修正因子) 作为乘子。
  出处: Pedley TJ, Schroter RC, Sudlow MF. Respir Physiol 9:387-405, 1970.
  实现为本项目代码; 系数取自原文。
"""
import numpy as np
import physiology as P

ETA_AIR = P.FLUID_PROPERTIES["air_dynamic_viscosity_Pa_s"]["value"]
RHO_AIR = P.FLUID_PROPERTIES["air_density_kg_per_m3"]["value"]
PEDLEY_GAMMA = 1.85


def poiseuille_resistance(length_mm, diameter_mm, eta=ETA_AIR):
    """Pa / (m^3/s)"""
    L = length_mm * 1e-3
    r = diameter_mm * 1e-3 / 2.0
    return 8.0 * eta * L / (np.pi * r**4)


def pedley_multiplier(flow_m3_s, length_mm, diameter_mm,
                      rho=RHO_AIR, eta=ETA_AIR, gamma=PEDLEY_GAMMA):
    """Pedley 入口效应修正倍数 (>=1)。"""
    d = diameter_mm * 1e-3
    L = length_mm * 1e-3
    A = np.pi * (d / 2.0) ** 2
    v = np.abs(flow_m3_s) / np.maximum(A, 1e-18)
    Re = rho * v * d / eta
    z = gamma * np.sqrt(np.maximum(Re * d / np.maximum(L, 1e-9), 0.0)) / 4.0
    return np.maximum(z, 1.0), Re


def distribute_flow(branches, total_flow_m3_s):
    """
    按各支供应的终末单元数分配流量 (均匀通气假设)。
    【假设, 非实测】真实肺因重力与区域顺应性差异存在通气不均;
    本函数不模拟该不均匀性, 使用时必须标注。
    """
    root_terms = max(sum(b['n_terminals'] for b in branches if b['parent'] == -1), 1)
    for b in branches:
        b['flow_m3_s'] = total_flow_m3_s * b['n_terminals'] / root_terms
    return branches


def tree_resistance(branches, use_pedley=True):
    """
    计算自根到各终末的阻力, 返回 (等效总阻力 Pa/(m^3/s), 逐支明细)。
    串并联: 用电阻网络自下而上合并。
    """
    children = {b['id']: [] for b in branches}
    for b in branches:
        if b['parent'] >= 0:
            children[b['parent']].append(b['id'])

    for b in branches:
        Rp = poiseuille_resistance(b['length_mm'], b['diameter_mm'])
        if use_pedley and b.get('flow_m3_s', 0) > 0:
            m, Re = pedley_multiplier(b['flow_m3_s'], b['length_mm'], b['diameter_mm'])
            b['reynolds'] = float(Re)
        else:
            m, b['reynolds'] = 1.0, 0.0
        b['R_own'] = float(Rp * m)
        b['R_poiseuille'] = float(Rp)

    for b in sorted(branches, key=lambda x: x['id'], reverse=True):
        ch = children[b['id']]
        if not ch:
            b['R_sub'] = b['R_own']
        else:
            inv = sum(1.0 / branches[c]['R_sub'] for c in ch)
            b['R_sub'] = b['R_own'] + 1.0 / inv

    root = [b for b in branches if b['parent'] == -1]
    inv = sum(1.0 / r['R_sub'] for r in root)
    return 1.0 / inv, branches


def pa_per_m3s_to_cmH2O_per_L_s(R):
    """Pa/(m^3/s) -> cmH2O/(L/s)。1 cmH2O = 98.0665 Pa; 1 L/s = 1e-3 m^3/s。"""
    return R * 1e-3 / 98.0665
