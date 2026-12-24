import sys, numpy as np
sys.path.insert(0, '/mnt/storage/bzhang/vlung_rb3/src')
import morphometry as M
from acinus import generate, path_lengths_mm
from collections import defaultdict

rng = np.random.default_rng(7)
all_pl = defaultdict(list); n_sacs=[]; n_gen_max=[]; vols=[]
for k in range(400):
    segs = generate(rng=rng)
    vols.append(segs[0]['_meta']['volume_mm3'])
    pl = path_lengths_mm(segs, from_gen=1)
    n_sacs.append(sum(1 for s in segs if s['kind']=='sac'))
    n_gen_max.append(max(s['gen'] for s in segs))
    for g, L in pl: all_pl[g].append(L)

flat = [L for v in all_pl.values() for L in v]
print("=== 生成 200 个腺泡 vs Haefeli-Bleuer & Weibel 1988 实测 ===\n")
print(f"{'量':34s}{'生成':>14s}{'文献实测':>16s}")
print(f"{'腺泡体积 mm3':33s}{np.mean(vols):14.0f}{'187 +/- 79':>14s}")
print(f"{'  标准差':34s}{np.std(vols):14.0f}")
print(f"{'肺泡囊数/腺泡':32s}{np.mean(n_sacs):14.0f}{'449 (式 13.6+2.33V, V=187mm3)':>22s}")
print(f"{'最大代数':34s}{np.mean(n_gen_max):14.1f}{'9 (范围 6-12)':>20s}")
print(f"{'纵向路径长(自第1代) mm':28s}{np.mean(flat):14.2f}{'8.25 +/- 1.41':>18s}")
print(f"{'  标准差':34s}{np.std(flat):14.2f}\n")
print("按终止代数比对路径长度 (mm):")
print(f"{'终止代':>6s}{'生成均值':>12s}{'生成SD':>10s}{'文献均值':>12s}{'文献SD':>10s}{'偏差':>10s}")
for g in sorted(all_pl):
    if g in M.ACINUS_PATH_LENGTH_BY_END_GEN:
        lit, litsd, _, _ = M.ACINUS_PATH_LENGTH_BY_END_GEN[g]
        v = np.array(all_pl[g])
        d = (v.mean()-lit)/lit*100
        print(f"{g:6d}{v.mean():12.2f}{v.std():10.2f}{lit:12.2f}{(litsd if litsd else 0):10.2f}{d:9.1f}%")
