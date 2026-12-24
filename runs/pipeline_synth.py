"""合成体积上的全链路自测: 生长 -> 定阶 -> 定径 -> 通气分配 -> 阻力。
CT 到位后同一脚本换成真实 RB3 掩膜。"""
import sys, numpy as np
sys.path.insert(0, '/mnt/storage/bzhang/vlung_rb3/src')
import morphometry as M, physiology as P, flow as F
from airway_tree import grow, horsfield_order, strahler_order, assign_diameters, airway_volume_ml, default_asymmetry

rng = np.random.default_rng(42)
VOL_ML = P.rb3_volume_prior_ml()
print(f"RB3 体积先验 {VOL_ML:.0f} mL  (TLC 6000 x RUL 0.20 x B3 1/3)  [CT 到位后替换]")

# 椭球近似, 体积匹配先验
scale = (VOL_ML*1000 / (4/3*np.pi))**(1/3)
a, b_, c = scale*1.25, scale*0.85, scale*0.95
SPACING = 12.0
g = np.mgrid[-a:a:SPACING, -b_:b_:SPACING, -c:c:SPACING].reshape(3,-1).T
g += rng.uniform(-SPACING*0.25, SPACING*0.25, g.shape)
seeds = g[((g[:,0]/a)**2+(g[:,1]/b_)**2+(g[:,2]/c)**2) <= 1.0]

br = grow(seeds, np.array([0.,-b_*1.3,0.]), np.array([0.,1.,0.]), asymmetry=default_asymmetry, rng=rng)
horsfield_order(br); strahler_order(br); assign_diameters(br, M)
n_term = sum(x['is_terminal'] for x in br)
stem = [x for x in br if x['parent']==-1][0]
assert stem['order'] == max(x['order'] for x in br), "树干必须是最高 order"
N_TERM = stem['n_terminals']

print(f"\n小叶支气管(终末支)  {n_term}")
print(f"分支总数            {len(br)}")
print(f"树干 order {stem['order']}  D={stem['diameter_mm']:.2f} mm")
print(f"  [Horsfield Table2 中分支数约20条的一档为 order 15-16, D=3.3-3.5mm; 人体约19-20个肺段]")
print(f"树内腔体积          {airway_volume_ml(br):.2f} mL")

# --- 通气: 静息潮式呼吸, 峰值流量 ---
V = P.HUMAN_VENTILATION
VT, RR = V["tidal_volume_ml"]["value"], V["respiratory_rate_per_min"]["value"]
T = 60.0/RR
# 正弦流量, 峰值 = VT * pi / T  (吸气半周期)
peak_whole_lung = VT*1e-6*np.pi/T          # m3/s
frac = VOL_ML/ V["total_lung_capacity_ml"]["value"]
peak_rb3 = peak_whole_lung*frac
print(f"\n静息潮式呼吸 VT={VT}mL RR={RR}/min -> 全肺峰值流量 {peak_whole_lung*1e3:.3f} L/s")
print(f"RB3 按体积占比 {frac*100:.1f}% 分得峰值流量 {peak_rb3*1e3:.4f} L/s  [均匀通气假设]")

F.distribute_flow(br, peak_rb3)
R, br = F.tree_resistance(br, use_pedley=True)
Rp,_ = F.tree_resistance([dict(x) for x in br], use_pedley=False)
print(f"\nRB3 子树等效阻力  {F.pa_per_m3s_to_cmH2O_per_L_s(R):8.3f} cmH2O/(L/s)  (含 Pedley 修正)")
print(f"               纯 Poiseuille {F.pa_per_m3s_to_cmH2O_per_L_s(Rp):8.3f}")
print(f"折算全肺(按并联 1/{frac:.3f}) {F.pa_per_m3s_to_cmH2O_per_L_s(R)*frac:8.3f} cmH2O/(L/s)")
print(f"  文献全气道阻力(口->肺泡) {V['airway_resistance_cmH2O_per_L_per_s']['value']} "
      f"范围 {V['airway_resistance_cmH2O_per_L_per_s']['range']}")
print(f"  注: 本子树只含 B3->小叶支气管, 不含上气道/气管/主支气管, 也不含小叶内气道")

big = [x for x in br if x['diameter_mm'] > 2.0]
Rbig = sum(x['R_own']*(x['n_terminals']/N_TERM)**2 for x in big)
Rall = sum(x['R_own']*(x['n_terminals']/N_TERM)**2 for x in br)
print(f"\n>2mm 气道占本子树阻力 {Rbig/Rall*100:.1f}%   [Macklem&Mead 1967 全肺实测 ~80%]")
Re = np.array([x['reynolds'] for x in br])
print(f"Reynolds 数 中位 {np.median(Re):.0f}, 最大 {Re.max():.0f}  (>2000 提示非层流)")

from collections import Counter
cnt = Counter(x['order'] for x in br)
ratios=[cnt[o]/cnt[o+1] for o in sorted(cnt) if o+1 in cnt and cnt[o+1]>0]
print(f"\n相邻 order 分支数比 Rb = {np.median(ratios):.3f}   [Horsfield 实测 1.38]")
par={x['id']:x['parent'] for x in br}
ds=[]
for x in br:
    if x['is_terminal']:
        d,cur=0,x['id']
        while par[cur]>=0: cur=par[cur]; d+=1
        ds.append(d)
ds=np.array(ds)
print(f"段支气管->小叶支气管 分级数 均值 {ds.mean():.1f} 众数 {np.bincount(ds).argmax()} 范围 {ds.min()}-{ds.max()}")
print(f"  [Horsfield 自隆嵴起实测 均值14.6 众数14 范围8-25; 隆嵴->段支气管约4级]")
rA = F.pa_per_m3s_to_cmH2O_per_L_s(Rall); rB = F.pa_per_m3s_to_cmH2O_per_L_s(R)
print(f"\n两种流量分配下的等效阻力 (不是互相校验, 是两个不同模型):")
print(f"  均匀通气假设 (流量按所供小叶数分配)  R_eq = sum(R_i*f_i^2) = {rA:7.3f} cmH2O/(L/s)")
print(f"  末端等压假设 (流量由阻力网络自洽解出) 串并联合并      = {rB:7.3f} cmH2O/(L/s)")
print(f"  二者之比 {rA/rB:.3f} -> 反映树的几何不对称带来的通气不均匀程度")
