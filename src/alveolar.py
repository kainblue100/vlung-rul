"""
肺泡层几何与虚拟切片。

依据 (全部文献实测):
  肺泡直径约 200 um                         Mescher, Junqueira's Basic Histology
  平均肺泡体积 4.2e6 um^3                   Ochs M et al. AJRCCM 169:120-124, 2004
     -> 等效球直径 (6V/pi)^(1/3) = 200 um, 与上一条自洽
  肺泡管外径恒定约 700 um, 内径 500->270 um  Haefeli-Bleuer & Weibel 1988
  肺泡囊内径约 250 um                        同上
  终末细支气管直径 600 um                    Horsfield & Cumming 1968
  气血屏障 0.1-1.5 um; 含毛细血管的肺泡隔更厚 Mescher, 同上
  Kohn 孔 10-15 um                           Mescher, 同上

切片原理: 三维 Voronoi 与平面的交 = 平面上以 (投影点, 权重 -h^2) 的二维幂图,
  等价于"对平面上每个像素, 在三维中找最近的肺泡中心"。
  隔膜 = 最近与次近距离之差小于阈值处。此法精确, 无需构造三维多面体。
"""
import numpy as np
from scipy.spatial import cKDTree

# --- 肺泡尺寸: 文献存在 4.3 倍的直接冲突, 两组都保留 ---
# A) Ochs M et al. AJRCCM 169:120-124, 2004 (体视学, 6 例人肺)
#    肺泡数 480e6 (双肺), 平均肺泡体积 4.2e6 um^3 -> 等效直径 200 um
# B) 正常供体肺多分辨率微 CT 立体学 (13 例), PMC7311688
#    肺泡数 106e6 /肺, 数量加权平均肺泡体积 18e6 um^3 -> 等效直径 325 um
#    同文实测 Lm 348+-45 um, 隔膜厚 12+-3 um, 组织分数 16+-4%
# 本项目默认采用 B: 因为同一篇同时给出 Lm、组织分数与隔膜厚度, 可做三项联合核验;
# 用 A 时模型 Lm 仅 108/175 um, 远低于实测的 216 (Thurlbeck) 与 348 (微CT)。
ALVEOLAR_VOLUME_UM3_OCHS2004 = 4.2e6
ALVEOLAR_VOLUME_UM3_MICROCT  = 18.0e6
ALVEOLAR_VOLUME_UM3 = ALVEOLAR_VOLUME_UM3_MICROCT
ALVEOLAR_DIAMETER_UM = (6*ALVEOLAR_VOLUME_UM3/np.pi)**(1/3)
SEPTUM_THICKNESS_UM = 12.0         # 微CT 实测 12+-3 um (曾用 8.0)
DUCT_OUTER_UM = 700.0
DUCT_INNER_GEN0_UM = 500.0
DUCT_INNER_GEN10_UM = 270.0
SAC_INNER_UM = 250.0


def pack_alveolar_centers(bbox_mm, spacing_um=None, rng=None, jitter=0.30):
    """在 bbox 内按等效间距抖动堆积肺泡中心。
    间距由平均肺泡体积定: s = V^(1/3), 使密度与实测一致。"""
    rng = rng or np.random.default_rng(0)
    s = (spacing_um or ALVEOLAR_VOLUME_UM3 ** (1/3)) / 1000.0     # mm
    lo, hi = np.asarray(bbox_mm[0], float), np.asarray(bbox_mm[1], float)
    g = np.mgrid[lo[0]:hi[0]:s, lo[1]:hi[1]:s, lo[2]:hi[2]:s].reshape(3, -1).T
    g = g + rng.uniform(-s * jitter, s * jitter, g.shape)
    return g, s


def duct_inner_radius_mm(gen):
    g = np.clip(gen, 0, 10)
    d = DUCT_INNER_GEN0_UM + (DUCT_INNER_GEN10_UM - DUCT_INNER_GEN0_UM) * g / 10.0
    return d / 2000.0


def carve_ducts(centers, duct_segs, rng=None):
    """删除落在气道/肺泡管腔内的肺泡中心, 使管腔在切片上表现为通畅的气道。
    duct_segs: [(p0(3,), p1(3,), r_mm)]"""
    if len(duct_segs) == 0:
        return centers, np.zeros(len(centers), bool)
    keep = np.ones(len(centers), bool)
    for p0, p1, r in duct_segs:
        p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
        v = p1 - p0; L2 = float(v @ v)
        if L2 < 1e-12:
            continue
        t = np.clip(((centers - p0) @ v) / L2, 0, 1)
        proj = p0 + t[:, None] * v
        d = np.linalg.norm(centers - proj, axis=1)
        keep &= d > r
    return centers[keep], keep


def slice_labels(centers, origin_mm, e1, e2, n1, n2, px_mm, chunk=2_000_000):
    """
    在平面上栅格化: 返回 (最近肺泡编号 lab, 最近距离 d1, 次近距离 d2)。
    平面点 = origin + i*px*e1 + j*px*e2
    """
    e1 = np.asarray(e1, float); e2 = np.asarray(e2, float)
    tree = cKDTree(centers)
    lab = np.empty((n1, n2), np.int32)
    d1 = np.empty((n1, n2), np.float32)
    d2 = np.empty((n1, n2), np.float32)
    jj = np.arange(n2)
    rows_per = max(1, chunk // n2)
    for i0 in range(0, n1, rows_per):
        i1 = min(i0 + rows_per, n1)
        ii = np.arange(i0, i1)
        P = (np.asarray(origin_mm, float)
             + ii[:, None, None] * px_mm * e1
             + jj[None, :, None] * px_mm * e2).reshape(-1, 3)
        dd, kk = tree.query(P, k=2, workers=-1)
        lab[i0:i1] = kk[:, 0].reshape(i1 - i0, n2)
        d1[i0:i1] = dd[:, 0].reshape(i1 - i0, n2)
        d2[i0:i1] = dd[:, 1].reshape(i1 - i0, n2)
    return lab, d1, d2


def mean_linear_intercept_um(air_mask, px_um, n_lines=400, rng=None):
    """平均线性截距 Lm: 测试线穿过气腔的平均弦长。
    人正常肺文献值约 200-250 um。"""
    rng = rng or np.random.default_rng(0)
    H, W = air_mask.shape
    chords = []
    for _ in range(n_lines):
        if rng.random() < 0.5:
            r = int(rng.integers(0, H)); line = air_mask[r]
        else:
            c = int(rng.integers(0, W)); line = air_mask[:, c]
        d = np.diff(line.astype(np.int8))
        starts = np.nonzero(d == 1)[0]; ends = np.nonzero(d == -1)[0]
        if len(starts) and len(ends):
            if ends[0] < starts[0]: ends = ends[1:]
            n = min(len(starts), len(ends))
            if n:
                chords.append((ends[:n] - starts[:n]) * px_um)
    if not chords:
        return np.nan, 0
    c = np.concatenate(chords)
    return float(c.mean()), int(len(c))


def sleeve_alveolar_centers(duct_segs, bbox_mm, rng=None,
                            r_outer_mm=DUCT_OUTER_UM/2000.0,
                            alv_mm=ALVEOLAR_DIAMETER_UM/1000.0, jitter=0.22):
    """
    把肺泡中心排成【围绕肺泡管的套筒】, 而不是均匀填满空间。

    依据 Haefeli-Bleuer & Weibel 1988: 腺泡内气道外径(含肺泡套筒)恒定约 700 um,
    内径 500->270 um。即每条肺泡管外面裹着约一层肺泡。
    均匀堆积会抹掉腺泡的放射状架构 —— 本项目第一版即如此, 切片上呈均匀泡沫,
    一眼即可证伪。

    每段管沿轴向每 alv_mm 取一圈, 圈上按周长布 n=max(4, round(2*pi*r/alv)) 个中心,
    半径取 (r_inner + r_outer)/2, 使肺泡恰好坐在管壁上。
    """
    rng = rng or np.random.default_rng(0)
    lo = np.asarray(bbox_mm[0], float); hi = np.asarray(bbox_mm[1], float)
    out = []
    for p0, p1, r_in in duct_segs:
        p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
        v = p1 - p0; L = float(np.linalg.norm(v))
        if L < 1e-9:
            continue
        # 粗筛: 整段都在 bbox 外就跳过
        if (np.maximum(p0, p1) < lo - r_outer_mm).any() or \
           (np.minimum(p0, p1) > hi + r_outer_mm).any():
            continue
        v = v / L
        a = np.array([1.0, 0, 0])
        if abs(a @ v) > 0.9:
            a = np.array([0, 1.0, 0])
        e1 = np.cross(v, a); e1 /= np.linalg.norm(e1)
        e2 = np.cross(v, e1)
        r_mid = 0.5 * (min(r_in, r_outer_mm * 0.9) + r_outer_mm)
        n_ax = max(int(round(L / alv_mm)), 1)
        n_ci = max(int(round(2 * np.pi * r_mid / alv_mm)), 4)
        t = (np.arange(n_ax) + 0.5) / n_ax
        ph = (np.arange(n_ci) / n_ci) * 2 * np.pi
        ph = ph[None, :] + rng.uniform(0, 2 * np.pi)      # 每段随机起相, 避免人工对齐
        base = p0[None, :] + (t * L)[:, None] * v[None, :]
        ring = (np.cos(ph)[:, :, None] * e1[None, None, :] +
                np.sin(ph)[:, :, None] * e2[None, None, :]) * r_mid
        pts = (base[:, None, :] + ring).reshape(-1, 3)
        pts = pts + rng.uniform(-alv_mm * jitter, alv_mm * jitter, pts.shape)
        out.append(pts)
    if not out:
        return np.zeros((0, 3))
    P = np.vstack(out)
    m = ((P >= lo) & (P <= hi)).all(1)
    return P[m]
