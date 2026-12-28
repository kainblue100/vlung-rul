"""
自 CT 分割肺血管, 并按"伴行气道与否"区分动脉与静脉。

解剖依据 (Mescher, Junqueira's Basic Histology, 呼吸系统章):
  "呼吸性细支气管沿着肺动脉的薄壁分支走行, 而肺静脉的分支在实质中另行走行"
  即: 肺动脉与气道【伴行】, 肺静脉走【小叶间隔】, 不与气道伴行。
这是教材明确写出的解剖事实, 不是本项目的发明。

分离判据: 每条血管分支到最近气道中心线的距离。
  伴行者判为动脉, 远离者判为静脉。
  该判据是【启发式】, 不是实测标注; 交叉核验用"动脉:支气管直径比约 1.0"。
"""
import numpy as np
from scipy import ndimage as ndi


def segment_vessels(hu, lung_mask, spacing_zyx, hu_thr=-500,
                    min_component_ml=0.5, airway_mask=None, dilate_airway=2):
    """
    肺内血管 = 肺掩膜内高于阈值的连通结构。
    若给出 airway_mask, 先把气道壁附近排除, 避免把支气管壁当成血管。
    """
    vox_ml = float(np.prod(spacing_zyx)) / 1000.0
    v = lung_mask & (hu > hu_thr)
    if airway_mask is not None:
        wall = ndi.binary_dilation(airway_mask, iterations=dilate_airway)
        v = v & ~wall
    lab, n = ndi.label(v, structure=np.ones((3, 3, 3)))
    if n == 0:
        return v, dict(n_components=0, volume_ml=0.0)
    cnt = np.bincount(lab.ravel())
    keep = np.nonzero(cnt * vox_ml >= min_component_ml)[0]
    keep = keep[keep > 0]
    lut = np.zeros(n + 1, bool); lut[keep] = True
    out = lut[lab]
    return out, dict(n_components=int(len(keep)), volume_ml=float(out.sum() * vox_ml),
                     hu_threshold=float(hu_thr))


def vessel_radius(mask, spacing_zyx):
    return ndi.distance_transform_edt(mask, sampling=tuple(spacing_zyx))


def split_artery_vein(vessel_mask, airway_centerline_pts_mm, spacing_zyx,
                      radius_map=None, min_radius_mm=0.6):
    """
    按到最近气道中心线的距离把血管体素分为动脉/静脉候选。
    返回 (距离场 mm, 动脉掩膜, 静脉掩膜, 阈值, 诊断)
    阈值由距离分布的双峰间谷自动取, 失败时回退到中位数。
    """
    from scipy.spatial import cKDTree
    sp = np.asarray(spacing_zyx, float)
    m = vessel_mask
    if radius_map is not None and min_radius_mm > 0:
        m = m & (radius_map >= min_radius_mm)
    idx = np.array(np.nonzero(m)).T
    if len(idx) == 0 or len(airway_centerline_pts_mm) == 0:
        return None, None, None, None, dict(error="空掩膜")
    t = cKDTree(np.asarray(airway_centerline_pts_mm, float))
    d, _ = t.query(idx * sp, workers=-1)
    # 自动阈值: 距离直方图的谷
    hist, edges = np.histogram(d, bins=60, range=(0, np.percentile(d, 99)))
    c = (edges[:-1] + edges[1:]) / 2
    sm = ndi.uniform_filter1d(hist.astype(float), 5)
    lo, hi = 3, len(sm) - 3
    valley = lo + int(np.argmin(sm[lo:hi])) if hi > lo else len(sm) // 2
    thr = float(c[valley])
    art = np.zeros(vessel_mask.shape, bool); ven = np.zeros(vessel_mask.shape, bool)
    a = d <= thr
    art[idx[a, 0], idx[a, 1], idx[a, 2]] = True
    ven[idx[~a, 0], idx[~a, 1], idx[~a, 2]] = True
    dist = np.zeros(vessel_mask.shape, np.float32)
    dist[idx[:, 0], idx[:, 1], idx[:, 2]] = d
    return dist, art, ven, thr, dict(threshold_mm=thr,
                                     frac_artery=float(a.mean()),
                                     d_median=float(np.median(d)),
                                     d_p10=float(np.percentile(d, 10)),
                                     d_p90=float(np.percentile(d, 90)))
