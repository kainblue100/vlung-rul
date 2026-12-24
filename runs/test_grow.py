"""算法自测: 在合成肺段体积内生长, 验证实现正确性。
CT 到位后同一算法改用真实右上叶前段掩膜, 本脚本只验证算法本身。"""
import sys, numpy as np
sys.path.insert(0, '/mnt/storage/bzhang/vlung_rb3/src')
import morphometry as M
from airway_tree import grow, horsfield_order, strahler_order

rng = np.random.default_rng(42)

# --- 合成肺段体积: 椭球, 目标约 350 mL (右上叶前段 TLC 量级) ---
a, b, c = 55.0, 45.0, 55.0           # 半轴 mm
vol_ml = 4/3*np.pi*a*b*c/1000.0
# --- 种子点 = 次级肺小叶中心, 抖动网格, 间距约 12mm ---
SPACING = 12.0
g = np.mgrid[-a:a:SPACING, -b:b:SPACING, -c:c:SPACING].reshape(3, -1).T
g = g + rng.uniform(-SPACING*0.25, SPACING*0.25, g.shape)
inside = ((g[:,0]/a)**2 + (g[:,1]/b)**2 + (g[:,2]/c)**2) <= 1.0
seeds = g[inside]

start = np.array([0.0, -b*1.25, 0.0])       # 段支气管入口(合成)
sdir  = np.array([0.0, 1.0, 0.0])

br = grow(seeds, start, sdir, rng=rng)
horsfield_order(br); strahler_order(br)

n_term = sum(b_['is_terminal'] for b_ in br)
stem = [b_ for b_ in br if b_['parent'] == -1][0]

print(f"合成段体积          {vol_ml:7.1f} mL")
print(f"小叶种子点(终末目标) {len(seeds):7d}")
print(f"生成分支总数        {len(br):7d}")
print(f"终末支(小叶支气管)  {n_term:7d}")
print(f"树干 Horsfield order{stem['order']:7d}   -> D = {M.horsfield_diameter_mm(min(stem['order'],25)):.2f} mm")
print(f"树干 Strahler order {stem['strahler']:7d}")
print(f"每小叶体积          {vol_ml/max(n_term,1)*1000:7.0f} mm3  (文献次级肺小叶 1-2.5cm 跨度)")

# 各 order 分支数 -> 分支比 (Horsfield 实测 1.38)
from collections import Counter
cnt = Counter(b_['order'] for b_ in br)
print("\norder  n_branches")
ratios = []
for o in sorted(cnt, reverse=True):
    print(f"{o:5d} {cnt[o]:11d}")
for o in sorted(cnt):
    if o+1 in cnt and cnt[o+1] > 0:
        ratios.append(cnt[o]/cnt[o+1])
print(f"\n相邻 order 分支数比 中位数 = {np.median(ratios):.3f}  (Horsfield 实测 1.38)")

lens = np.array([b_['length_mm'] for b_ in br])
print(f"分支长度 中位数 {np.median(lens):.2f} mm, 范围 {lens.min():.2f}-{lens.max():.2f} mm")
