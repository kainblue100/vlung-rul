"""
体积填充分支算法 (volume-filling branching) 生成肺段内传导气道树。

方法出处:
  Tawhai MH, Pullan AJ, Hunter PJ. Generation of an anatomically based
  three-dimensional model of the conducting airways. Ann Biomed Eng 28:793-802, 2000.
  Tawhai MH et al. J Appl Physiol 97:2310-2321, 2004.
算法本身是【本项目实现】; 其几何参数(分支比例 0.4、最大分支角)取自上述文献默认值。
直径与长度一律由 morphometry.py 中的 Horsfield 实测/回归值赋予, 不自行发明。

终端定义: 本树生长到【小叶支气管】(Horsfield order 1, D=0.79mm) 为止。
  这是 Horsfield 铸型逐支实测的下界, 再往下 (小叶内->终末细支气管->腺泡)
  改用统计与腺泡模型表示, 不在此几何树中编造。
"""
import numpy as np

BRANCH_FRACTION = 0.4      # 新支长度 = 0.4 x 到子点云质心距离 (Tawhai 默认)
MAX_BRANCH_ANGLE_DEG = 60.0
MIN_BRANCH_LENGTH_MM = 1.2
MAX_LENGTH_RATIO = 1.0     # 新支不超过父支长度

# --- 不对称分割参数 (本项目标定值, 非文献值) ---
# 问题: 体积填充算法在近似凸的均匀点云上必然生成近平衡二叉树
#       (相邻 Horsfield order 分支数比 Rb 约 1.81), 而人气道强烈不对称。
# 标定: 把分割面沿法向平移, 使次支点数占比 r ~ 0.5*Beta(a,b)。
#       以 Horsfield & Cumming 1968 实测 Rb = 1.38 为目标做网格搜索,
#       得 Beta(1.1, 1.0); 此时 Rb 约 1.37, 树干 Horsfield order 约 16。
#       交叉核验: Horsfield Table 2 中分支数约 20 条的一档为 order 15-16
#       (D = 3.3-3.5mm), 而人体恰有约 19-20 个支气管肺段, 二者自洽。
# 边界: 该参数标定自合成椭球占位体积; 换用 CT 实测肺段掩膜后需重新核验。
ASYMMETRY_BETA_A = 1.1
ASYMMETRY_BETA_B = 1.0


def default_asymmetry(rng):
    """次支点数占比采样器, 参数见上。"""
    return 0.5 * rng.beta(ASYMMETRY_BETA_A, ASYMMETRY_BETA_B)


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def _limit_angle(new_dir, parent_dir, max_deg):
    """把新方向限制在相对父方向 max_deg 以内 (在二者张成的平面内旋转)。"""
    c = float(np.clip(np.dot(new_dir, parent_dir), -1.0, 1.0))
    ang = np.degrees(np.arccos(c))
    if ang <= max_deg:
        return new_dir
    # 在 parent_dir 与 new_dir 张成平面内, 从 parent_dir 旋转 max_deg
    perp = new_dir - c * parent_dir
    pn = np.linalg.norm(perp)
    if pn < 1e-12:
        return parent_dir
    perp = perp / pn
    t = np.radians(max_deg)
    return _unit(np.cos(t) * parent_dir + np.sin(t) * perp)


def grow(seed_points, start_point, start_dir,
         branch_fraction=BRANCH_FRACTION,
         max_angle_deg=MAX_BRANCH_ANGLE_DEG,
         min_length_mm=MIN_BRANCH_LENGTH_MM,
         max_length_ratio=MAX_LENGTH_RATIO,
         asymmetry=None,
         stem_length_mm=None,
         rng=None):
    """
    返回 branches: 每支一个 dict
      {id, parent, p0(3,), p1(3,), length_mm, n_terminals, is_terminal}
    坐标单位 mm。
    """
    rng = rng or np.random.default_rng(0)
    branches = []
    p0 = np.asarray(start_point, float)
    d0 = _unit(np.asarray(start_dir, float))

    # 显式树干: 代表肺段支气管本身, 自入口沿给定方向延伸一段后再开始分叉。
    # 没有它, 根部会直接产生两条 parent=-1 的支, 无法定义"树干"。
    if stem_length_mm is None:
        com0 = seed_points.mean(axis=0)
        stem_length_mm = float(0.25 * np.linalg.norm(com0 - p0))
    p1 = p0 + stem_length_mm * d0
    branches.append(dict(id=0, parent=-1, p0=p0.copy(), p1=p1.copy(),
                         length_mm=float(stem_length_mm), n_terminals=0,
                         is_terminal=False))
    stack = [(np.arange(len(seed_points)), p1, d0, 0, float(stem_length_mm))]

    while stack:
        idx, origin, pdir, parent_id, plen = stack.pop()
        pts = seed_points[idx]

        if len(idx) == 0:
            continue

        if len(idx) == 1:
            # 直接连到该点, 成为终末支 (小叶支气管)
            p1 = pts[0]
            L = float(np.linalg.norm(p1 - origin))
            if L < 1e-6:
                continue
            branches.append(dict(id=len(branches), parent=parent_id,
                                 p0=origin.copy(), p1=p1.copy(),
                                 length_mm=L, n_terminals=1, is_terminal=True))
            continue

        com = pts.mean(axis=0)
        v = com - origin
        if np.linalg.norm(v) < 1e-9:
            v = pdir
        # 分割平面: 包含父方向与 (质心-起点), 法向为二者叉积
        n = np.cross(pdir, v)
        if np.linalg.norm(n) < 1e-9:
            # 共线时任取一个与 pdir 垂直的法向
            tmp = np.array([1.0, 0.0, 0.0])
            if abs(np.dot(tmp, pdir)) > 0.9:
                tmp = np.array([0.0, 1.0, 0.0])
            n = np.cross(pdir, tmp)
        n = _unit(n)

        side = (pts - origin) @ n
        if asymmetry is None:
            left_idx, right_idx = idx[side >= 0], idx[side < 0]
        else:
            # 不对称分割: 把分割面沿法向平移, 使次支点数占比 = r
            # r 由 asymmetry(rng) 给出, 标定自 Horsfield 1968 实测分支比与分级数分布。
            r = float(asymmetry(rng))
            r = min(max(r, 1.0 / max(len(idx), 2)), 0.5)
            k = int(round(r * len(idx)))
            k = min(max(k, 1), len(idx) - 1)
            order_s = np.argsort(side)
            if rng.random() < 0.5:
                minor, major = order_s[:k], order_s[k:]
            else:
                minor, major = order_s[-k:], order_s[:-k]
            left_idx, right_idx = idx[minor], idx[major]
        if len(left_idx) == 0 or len(right_idx) == 0:
            # 退化: 沿法向中位数硬分
            order = np.argsort(side)
            half = len(order) // 2
            left_idx, right_idx = idx[order[:half]], idx[order[half:]]
            if len(left_idx) == 0 or len(right_idx) == 0:
                p1 = com
                L = float(np.linalg.norm(p1 - origin))
                branches.append(dict(id=len(branches), parent=parent_id,
                                     p0=origin.copy(), p1=p1.copy(),
                                     length_mm=max(L, 1e-6),
                                     n_terminals=len(idx), is_terminal=True))
                continue

        for sub in (left_idx, right_idx):
            sub_pts = seed_points[sub]
            sub_com = sub_pts.mean(axis=0)
            d = sub_com - origin
            dist = float(np.linalg.norm(d))
            if dist < 1e-9:
                continue
            ndir = _limit_angle(_unit(d), pdir, max_angle_deg)
            L = branch_fraction * dist
            L = min(L, plen * max_length_ratio)
            if L < min_length_mm:
                L = min(min_length_mm, dist)
            p1 = origin + L * ndir
            bid = len(branches)
            branches.append(dict(id=bid, parent=parent_id,
                                 p0=origin.copy(), p1=p1.copy(),
                                 length_mm=float(L),
                                 n_terminals=0, is_terminal=False))
            if len(sub) == 1:
                # 子云只剩一点 -> 该支即终末支, 端点拉到该点
                branches[bid]['p1'] = sub_pts[0].copy()
                branches[bid]['length_mm'] = float(np.linalg.norm(sub_pts[0] - origin))
                branches[bid]['n_terminals'] = 1
                branches[bid]['is_terminal'] = True
            else:
                stack.append((sub, p1, ndir, bid, L))

    _accumulate_terminals(branches)
    return branches


def _accumulate_terminals(branches):
    """自下而上累计每支供应的终末支数。"""
    children = {b['id']: [] for b in branches}
    for b in branches:
        if b['parent'] >= 0:
            children[b['parent']].append(b['id'])
    order = sorted(branches, key=lambda b: b['id'], reverse=True)
    for b in order:
        if children[b['id']]:
            b['n_terminals'] = sum(branches[c]['n_terminals'] for c in children[b['id']])
    return branches


def horsfield_order(branches):
    """Horsfield order: 终末支为 1, 父支 = max(子支 order) + 1。"""
    children = {b['id']: [] for b in branches}
    for b in branches:
        if b['parent'] >= 0:
            children[b['parent']].append(b['id'])
    for b in sorted(branches, key=lambda b: b['id'], reverse=True):
        ch = children[b['id']]
        b['order'] = 1 if not ch else max(branches[c]['order'] for c in ch) + 1
    return branches


def strahler_order(branches):
    """Strahler order: 终末 1; 两子同阶 n -> 父 n+1, 否则父 = max(子)。"""
    children = {b['id']: [] for b in branches}
    for b in branches:
        if b['parent'] >= 0:
            children[b['parent']].append(b['id'])
    for b in sorted(branches, key=lambda b: b['id'], reverse=True):
        ch = children[b['id']]
        if not ch:
            b['strahler'] = 1
        else:
            o = [branches[c]['strahler'] for c in ch]
            m = max(o)
            b['strahler'] = m + 1 if o.count(m) > 1 else m
    return branches


def assign_diameters(branches, morphometry):
    """
    按 Horsfield order 赋直径: 终末支(order 1)即【小叶支气管】, D=0.79mm,
    与 Horsfield 1968 Table 2 的 order 1 对应。再往上逐 order 用三段回归式。
    order > 25 时(本树不应出现)截断在 25 并记录标记。
    """
    for b in branches:
        o = int(b['order'])
        b['order_clipped'] = min(o, 25)
        b['diameter_mm'] = float(morphometry.horsfield_diameter_mm(b['order_clipped']))
        b['diameter_source'] = 'HORSFIELD_1968_REGRESSION'
        if o > 25:
            b['diameter_source'] = 'HORSFIELD_1968_REGRESSION_CLIPPED'
    return branches


def airway_volume_ml(branches):
    """树内腔体积 (mL), 按圆柱累加。"""
    import numpy as _np
    v = sum(_np.pi * (b['diameter_mm'] / 2.0) ** 2 * b['length_mm'] for b in branches)
    return v / 1000.0
