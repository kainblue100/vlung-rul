"""
自 CT 提取气道腔: 自适应阈值区域生长 + 漏出检测, 再骨架化成图。

区域生长与漏出检测的思路出自:
  Mori K et al. 以及 EXACT'09 气道分割挑战中的经典自适应阈值做法;
  本实现为本项目代码。
漏出判据: 阈值每提高一档, 若新增体素量相对上一档暴增 (超过 growth_ratio),
  判为漏入肺实质, 回退到上一档阈值。
"""
import numpy as np
from scipy import ndimage as ndi


def region_grow_airway(hu, seed_zyx, thresholds=None, growth_ratio=2.5,
                       max_volume_voxels=None, min_voxels_for_ratio=None):
    """
    hu: (Z,Y,X) HU 体数据; seed_zyx: 气管内种子点。
    返回 (mask, 选用阈值, 各档体积记录)
    """
    from skimage.segmentation import flood
    if thresholds is None:
        thresholds = list(range(-1000, -700, 20))
    prev_mask, prev_t, hist = None, None, []
    prev_v = 0
    for t in thresholds:
        binm = hu <= t
        if not binm[seed_zyx[0], seed_zyx[1], seed_zyx[2]]:
            hist.append((t, 0)); continue
        # flood fill 只探索与种子连通的区域, 比对全体做连通域标记快得多
        m = flood(binm, tuple(seed_zyx), connectivity=1)
        v = int(m.sum())
        hist.append((t, v))
        if max_volume_voxels and v > max_volume_voxels:
            return (prev_mask if prev_mask is not None else m), \
                   (prev_t if prev_t is not None else t), hist
        # 比例判据只在树已成规模后生效:
        # 低阈值时气管腔尚未连通, 一旦接通体积会正常地跳一个量级,
        # 那不是漏出。本项目实测: 1.0 mL -> 34.8 mL 即为"接通", 非漏出。
        ratio_active = (min_voxels_for_ratio is None) or (prev_v >= min_voxels_for_ratio)
        if prev_mask is not None and prev_v > 0 and ratio_active \
           and v > growth_ratio * prev_v:
            return prev_mask, prev_t, hist      # 判为漏出, 回退
        prev_mask, prev_t, prev_v = m, t, v
    return prev_mask, prev_t, hist


def find_trachea_seed(hu, lung_mask=None, top_frac=0.12):
    """在体数据上部若干层里找气管腔: 空气阈值下最接近中线、面积合适的连通域。"""
    Z, Y, X = hu.shape
    z0 = int(Z * (1 - top_frac))
    best = None
    for z in range(Z - 1, z0, -1):
        sl = hu[z] <= -900
        lab, n = ndi.label(sl)
        for i in range(1, n + 1):
            m = lab == i
            a = int(m.sum())
            if not (30 <= a <= 1800):
                continue
            cy, cx = ndi.center_of_mass(m)
            d = abs(cx - X / 2.0) / (X / 2.0)
            if d > 0.25:
                continue
            score = d + abs(a - 400) / 400.0 * 0.3
            if best is None or score < best[0]:
                best = (score, (z, int(round(cy)), int(round(cx))))
        if best is not None and z < Z - 6:
            break
    return best[1] if best else None


def skeleton_graph(mask, spacing_zyx):
    """骨架化并建图。返回 (节点坐标 mm, 边列表, 度数)。"""
    from skimage.morphology import skeletonize
    sk = skeletonize(mask.astype(bool))
    pts = np.array(np.nonzero(sk)).T            # (N,3) z,y,x
    if len(pts) == 0:
        return None
    idx = {tuple(p): i for i, p in enumerate(pts)}
    edges = []
    off = [(dz, dy, dx) for dz in (-1,0,1) for dy in (-1,0,1) for dx in (-1,0,1)
           if (dz, dy, dx) != (0,0,0)]
    for i, p in enumerate(pts):
        for o in off:
            q = (p[0]+o[0], p[1]+o[1], p[2]+o[2])
            j = idx.get(q)
            if j is not None and j > i:
                edges.append((i, j))
    sp = np.asarray(spacing_zyx, float)
    coords_mm = pts * sp                         # z,y,x 顺序的 mm
    deg = np.zeros(len(pts), int)
    for i, j in edges:
        deg[i] += 1; deg[j] += 1
    return dict(points_vox=pts, coords_mm=coords_mm, edges=edges, degree=deg)


def radius_map(mask, spacing_zyx):
    """每个前景体素到背景的距离 (mm), 骨架上取值即局部半径。"""
    return ndi.distance_transform_edt(mask, sampling=spacing_zyx)


def airway_by_radius_pruning(hu, seed_zyx, spacing_zyx, air_thr=-900,
                             min_radius_mm=1.2, smooth_sigma_mm=0.7):
    """
    半径剪枝法提取中央气道树 (气管 -> 叶支气管 -> 段支气管)。

    为什么不用纯阈值区域生长: 深吸气 CT 的肺实质可低至 -900 ~ -1000 HU,
    与气道腔 HU 大量重叠 (本项目实测该例肺实质中位 -902, p5 -1001),
    任何能完整包住气道腔的阈值都会立刻漏进肺实质。

    做法: 先用足以包住全部腔体的阈值取气腔(接受漏出), 再按局部半径剪枝 ——
    漏入肺实质的是弥散的细结构, 大气道是粗管, 二者按 EDT 半径可分。
    代价: 只保留直径 >= 2*min_radius_mm 的气道, 更细的分支拿不到,
          这正是 CT 分辨率下本就无法可靠分割的部分。
    """
    from skimage.segmentation import flood
    sp = np.asarray(spacing_zyx, float)
    sig = np.asarray(smooth_sigma_mm, float) / sp
    sm = ndi.gaussian_filter(hu, sigma=sig)
    air = sm <= air_thr
    # 粗管 = 半径足够大的气腔
    dist = ndi.distance_transform_edt(air, sampling=tuple(sp))
    thick = dist >= min_radius_mm
    if not thick[tuple(seed_zyx)]:
        # 种子不在粗管内: 取其邻域内半径最大的点
        z, y, x = seed_zyx
        r = 6
        sub = dist[max(z-r,0):z+r, max(y-r,0):y+r, max(x-r,0):x+r]
        if sub.size == 0 or sub.max() < min_radius_mm:
            raise ValueError(f"种子邻域内最大半径仅 {float(sub.max()):.2f}mm, 低于阈值")
        o = np.unravel_index(np.argmax(sub), sub.shape)
        seed_zyx = (max(z-r,0)+o[0], max(y-r,0)+o[1], max(x-r,0)+o[2])
    core = flood(thick, tuple(seed_zyx), connectivity=1)
    # 把粗管沿气腔恢复到管壁 (条件膨胀, 只在 air 内扩张, 限定扩张距离)
    grow = core.copy()
    for _ in range(int(np.ceil(min_radius_mm / sp.min()))):
        grow = ndi.binary_dilation(grow, structure=np.ones((3,3,3))) & air
    info = dict(air_threshold_hu=float(air_thr), min_radius_mm=float(min_radius_mm),
                smooth_sigma_mm=float(smooth_sigma_mm),
                core_voxels=int(core.sum()), final_voxels=int(grow.sum()),
                seed=[int(v) for v in seed_zyx])
    return grow, dist, info
