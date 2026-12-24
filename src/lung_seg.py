"""
自包含的肺与方位分割 (不依赖外部预训练模型)。

肺分割: 阈值 + 连通域 + 形态学, 是 CT 肺分割的经典做法。
方位判定: 用 CT 自身解剖证据 (椎体为最靠后的致密骨, 肺尖窄于肺底),
          不假设方向矩阵, 避免前后/上下弄反。
"""
import numpy as np
from scipy import ndimage as ndi


def segment_lungs(hu, spacing_zyx, air_thr=-400, min_ml=150):
    """返回 (肺掩膜, 诊断信息)。"""
    vox_ml = float(np.prod(spacing_zyx)) / 1000.0
    air = hu < air_thr
    lab, n = ndi.label(air)
    # 只按 x/y 四个侧面判定体外空气。
    # 不能把 z 的顶/底面算进去: 气管在扫描顶层被截断, 肺+气道连通域会接触 z 边界,
    # 若按 z 面剔除会把整个肺一起删掉 (本项目实际踩过这个坑)。
    border = np.unique(np.concatenate([
        lab[:, 0, :].ravel(), lab[:, -1, :].ravel(),
        lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    counts = np.bincount(lab.ravel(), minlength=n + 1)
    lut = np.zeros(n + 1, bool)
    big = np.nonzero(counts * vox_ml >= min_ml)[0]
    lut[big] = True
    lut[0] = False
    lut[border[border > 0]] = False
    lung = lut[lab]
    keep = [int(i) for i in np.nonzero(lut)[0]]
    del lab
    # 逐层填洞补上血管造成的空洞; 全三维闭运算在 1.6e8 体素上过慢且非必需。
    for z in range(lung.shape[0]):
        if lung[z].any():
            lung[z] = ndi.binary_fill_holes(lung[z])
    info = dict(n_components_kept=len(keep), volume_ml=float(lung.sum() * vox_ml),
                threshold_hu=air_thr)
    return lung, info


def split_left_right(lung, hu):
    """
    左右肺分离。先试连通域; 若粘连(前/后联合), 则按纵隔最窄处的 x 切开。
    返回 (左肺, 右肺) —— "左右"指患者左右, 由 which_side_is_patient_left 判定。
    """
    lab, n = ndi.label(lung)
    if n >= 2:
        sizes = ndi.sum(np.ones_like(lab), lab, range(1, n + 1))
        top2 = np.argsort(sizes)[::-1][:2] + 1
        if sizes[top2[1] - 1] > 0.25 * sizes[top2[0] - 1]:
            a, b = lab == top2[0], lab == top2[1]
            # 按 x 质心排序
            xa = np.nonzero(a)[2].mean(); xb = np.nonzero(b)[2].mean()
            return (a, b) if xa < xb else (b, a)
    # 粘连: 在中线附近找逐 x 的体素数最小处切开
    counts = lung.sum(axis=(0, 1))
    X = lung.shape[2]
    lo, hi = int(X * 0.35), int(X * 0.65)
    xcut = lo + int(np.argmin(counts[lo:hi]))
    left = lung.copy(); left[:, :, xcut:] = False
    right = lung.copy(); right[:, :, :xcut] = False
    return left, right


def spine_is_at_high_y(hu, lung, bone_thr=300):
    """
    判定"后方"是否对应 y 索引增大。
    依据: 椎体是胸腔内最靠后的大块致密骨, 且位于中线。
    返回 True 表示 y 增大 = 患者后方。
    """
    zs = np.nonzero(lung.any(axis=(1, 2)))[0]
    z0, z1 = zs.min(), zs.max()
    sl = slice(z0 + (z1 - z0) // 3, z0 + 2 * (z1 - z0) // 3)
    bone = hu[sl] > bone_thr
    X = hu.shape[2]
    mid = bone[:, :, int(X * 0.42):int(X * 0.58)]      # 中线带
    if mid.sum() < 100:
        raise ValueError("中线带未找到足够骨性结构, 无法判定方位")
    y_bone = np.nonzero(mid)[1].mean()
    y_lung = np.nonzero(lung[sl])[1].mean()
    return bool(y_bone > y_lung)


def apex_is_at_high_z(lung, n_end=6):
    """
    判定头端(上方)是否在 z 索引大的一端。
    依据: 最末端若干层若只剩单一近中线的小截面, 那是【气管】, 即头端。
    不要比较"上下各四分之一的平均面积": 中胸部很宽会把结果带偏
    (本项目实际踩过这个坑, 一度把头脚方向判反)。
    """
    from scipy import ndimage as _ndi
    area = (lung > 0).sum(axis=(1, 2)).astype(float)
    nz = np.nonzero(area)[0]
    lo, hi = int(nz[0]), int(nz[-1])
    X = lung.shape[2]

    def end_score(zs):
        """该端是否像气管: 单连通域、截面小、近中线。返回 (是否像, 平均面积)"""
        ok, ar = 0, []
        for z in zs:
            m = lung[z]
            if not m.any():
                continue
            lab, n = _ndi.label(m)
            a = float(m.sum())
            ar.append(a)
            if n <= 2:
                cy, cx = _ndi.center_of_mass(m)
                if abs(cx - X / 2.0) / (X / 2.0) < 0.12:
                    ok += 1
        return ok, (np.mean(ar) if ar else np.inf)

    ok_hi, a_hi = end_score(range(hi - n_end + 1, hi + 1))
    ok_lo, a_lo = end_score(range(lo, lo + n_end))
    if ok_hi != ok_lo:
        return bool(ok_hi > ok_lo)
    return bool(a_hi < a_lo)


def trachea_seed(lung, apex_high_z, inset=5, hu=None):
    """
    取头端第 inset 层上近中线连通域作为气管截面。
    若给出 hu, 则在该截面内取 HU 最低的体素作种子 ——
    质心点常因部分容积效应 HU 偏高(实测 -957), 会让阈值扫描起点失真。
    """
    from scipy import ndimage as _ndi
    area = (lung > 0).sum(axis=(1, 2))
    nz = np.nonzero(area)[0]
    z = int(nz[-1] - inset) if apex_high_z else int(nz[0] + inset)
    m = lung[z]
    lab, n = _ndi.label(m)
    X = lung.shape[2]
    best = None
    for i in range(1, n + 1):
        mm = lab == i
        cy, cx = _ndi.center_of_mass(mm)
        d = abs(cx - X / 2.0)
        if best is None or d < best[0]:
            best = (d, z, int(round(cy)), int(round(cx)), mm)
    if hu is None:
        return (best[1], best[2], best[3])
    comp = best[4]
    sub = np.where(comp, hu[best[1]], np.inf)
    iy, ix = np.unravel_index(np.argmin(sub), sub.shape)
    return (best[1], int(iy), int(ix))
