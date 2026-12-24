"""标定不对称分割参数, 使生成树的 Horsfield 分支比与分级数分布贴近实测。
实测目标 (Horsfield & Cumming 1968):
  相邻 order 分支数比 Rb = 1.38
  自气管隆嵴到小叶支气管的分级数: 范围 8-25, 众数 14, 均值 14.6
  (本树自段支气管起算, 故目标分级数 = 14.6 - 约4 (隆嵴->段支气管) = 约 10.6)
"""
import sys, numpy as np
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
import morphometry as M, physiology as P
import morphometry
from airway_tree import grow, horsfield_order, assign_diameters
from collections import Counter

VOL_ML = P.rb3_volume_prior_ml()
scale = (VOL_ML*1000/(4/3*np.pi))**(1/3)
a,b_,c = scale*1.25, scale*0.85, scale*0.95

def make_seeds(rng, spacing=12.0):
    g = np.mgrid[-a:a:spacing,-b_:b_:spacing,-c:c:spacing].reshape(3,-1).T
    g += rng.uniform(-spacing*0.25, spacing*0.25, g.shape)
    return g[((g[:,0]/a)**2+(g[:,1]/b_)**2+(g[:,2]/c)**2)<=1.0]

def depth_stats(br):
    """每个终末支自树干的分级数。"""
    par = {x['id']: x['parent'] for x in br}
    ds=[]
    for x in br:
        if x['is_terminal']:
            d, cur = 0, x['id']
            while par[cur] >= 0: cur = par[cur]; d += 1
            ds.append(d)
    return np.array(ds)

def evaluate(alpha, beta, seed=1, n_rep=3):
    rbs, stems, depths = [], [], []
    for s in range(n_rep):
        rng = np.random.default_rng(100+s)
        seeds = make_seeds(rng)
        samp = (lambda r: 0.5*r.beta(alpha,beta)) if alpha else None
        br = grow(seeds, np.array([0.,-b_*1.3,0.]), np.array([0.,1.,0.]),
                  asymmetry=samp, rng=rng)
        horsfield_order(br)
        cnt = Counter(x['order'] for x in br)
        ratios=[cnt[o]/cnt[o+1] for o in sorted(cnt) if o+1 in cnt and cnt[o+1]>0]
        rbs.append(np.median(ratios))
        stems.append(max(cnt))
        depths.append(depth_stats(br).mean())
    return np.mean(rbs), np.mean(stems), np.mean(depths)

print(f"{'alpha':>6}{'beta':>6}{'Rb':>8}{'树干order':>10}{'均值分级数':>12}")
print(f"{'对称(基线)':>12}", end='')
rb,st,dp = evaluate(None,None); print(f"{rb:8.3f}{st:10.1f}{dp:12.1f}")
best=None
for alpha,beta in [(1,1),(1.2,1),(1.5,1),(2,1),(2.5,1),(3,1),(1.5,1.2),(2,1.5),(1.3,0.9),(1.8,1.1)]:
    rb,st,dp = evaluate(alpha,beta)
    flag=''
    sc = abs(rb-1.38)/1.38 + abs(dp-10.6)/10.6
    if best is None or sc<best[0]: best=(sc,alpha,beta,rb,st,dp); flag=' <--'
    print(f"{alpha:6.2f}{beta:6.2f}{rb:8.3f}{st:10.1f}{dp:12.1f}{flag}")
print(f"\n最优: alpha={best[1]} beta={best[2]}  Rb={best[3]:.3f}(目标1.38) 树干order={best[4]:.0f} 分级数={best[5]:.1f}(目标10.6)")
print(f"  -> 该 order 对应直径 {morphometry.horsfield_diameter_mm(int(round(best[4]))):.2f} mm  [段支气管文献 4.5-6.5mm]")
