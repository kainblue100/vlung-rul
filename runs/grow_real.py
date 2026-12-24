"""在 CT 实测 RB3 掩膜内生成气道树, 并重做一致性检查。"""
import numpy as np, json, sys
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
import morphometry as M, physiology as P, flow as F
from airway_tree import grow, horsfield_order, strahler_order, assign_diameters, airway_volume_ml, default_asymmetry
from collections import Counter
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
info=json.load(open(W+'/info.json')); terr=json.load(open(W+'/territory.json'))
ids=json.load(open(W+'/rb3_ids.json')) if __import__('os').path.exists(W+'/rb3_ids.json') else {}
sp=np.array(info['spacing_zyx']); vox=float(np.prod(sp))/1000
m=np.load(W+'/rb3_mask.npy')
VOL=float(m.sum()*vox); print(f"RB3 实测体积 {VOL:.0f} mL  (全肺 {VOL/info['lung_ml']*100:.1f}%)")

# 小叶中心种子: 在掩膜内按 ~12mm 抖动网格取点
rng=np.random.default_rng(42); SPACING=12.0
idx=np.array(np.nonzero(m)).T.astype(float)*sp          # (N,3) mm, z,y,x
lo,hi=idx.min(0),idx.max(0)
grid=np.mgrid[lo[0]:hi[0]:SPACING, lo[1]:hi[1]:SPACING, lo[2]:hi[2]:SPACING].reshape(3,-1).T
grid=grid+rng.uniform(-SPACING*0.25,SPACING*0.25,grid.shape)
gi=np.round(grid/sp).astype(int)
ok=((gi>=0).all(1) & (gi[:,0]<m.shape[0]) & (gi[:,1]<m.shape[1]) & (gi[:,2]<m.shape[2]))
gi=gi[ok]; grid=grid[ok]
inside=m[gi[:,0],gi[:,1],gi[:,2]]
seeds=grid[inside]
print(f"小叶种子 {len(seeds)} 个  -> 每小叶 {VOL*1000/len(seeds):.0f} mm3 (次级肺小叶 1-2.5cm 跨度)")
print(f"  [Horsfield 全肺小叶支气管 2843 条 x RB3 占比 {VOL/info['lung_ml']:.3f} = {2843*VOL/info['lung_ml']:.0f} 条]")

# 起点/方向: CT 实测 B3 段支气管的末端与走向
p0=np.array(ids['B3_p0']); p1=np.array(ids['B3_p1'])
d0=(p1-p0); d0=d0/np.linalg.norm(d0)
print(f"起点取自 CT 实测 B3: z{p1[0]:.0f} y{p1[1]:.0f} x{p1[2]:.0f}  方向 {np.round(d0,2)}")
br=grow(seeds,p1,d0,asymmetry=default_asymmetry,rng=rng)
horsfield_order(br); strahler_order(br); assign_diameters(br,M)
stem=[b for b in br if b['parent']==-1][0]; N=stem['n_terminals']
nt=sum(b['is_terminal'] for b in br)
print(f"\n生成: 分支 {len(br)} 条, 终末(小叶支气管) {nt} 条")
print(f"树干 Horsfield order {stem['order']}  D {stem['diameter_mm']:.2f} mm")
print(f"  [CT 实测 B3 直径 {ids['B3_d_mm']:.1f} mm; CT 实测气管 12.1mm vs 文献 15-20mm, 系统性偏低]")
print(f"树内腔体积 {airway_volume_ml(br):.2f} mL")
cnt=Counter(b['order'] for b in br)
rat=[cnt[o]/cnt[o+1] for o in sorted(cnt) if o+1 in cnt and cnt[o+1]>0]
print(f"\n相邻 order 分支数比 Rb = {np.median(rat):.3f}   [Horsfield 实测 1.38]")
par={b['id']:b['parent'] for b in br}; ds=[]
for b in br:
    if b['is_terminal']:
        d,c=0,b['id']
        while par[c]>=0: c=par[c]; d+=1
        ds.append(d)
ds=np.array(ds)
print(f"段支气管->小叶支气管 分级数 均值 {ds.mean():.1f} 众数 {np.bincount(ds).argmax()} 范围 {ds.min()}-{ds.max()}")
print(f"  [Horsfield 自隆嵴实测 均值14.6 众数14 范围8-25; 隆嵴->段支气管约4级 -> 目标约10.6]")
V=P.HUMAN_VENTILATION
VT,RR=V['tidal_volume_ml']['value'],V['respiratory_rate_per_min']['value']
T=60.0/RR; peak=VT*1e-6*np.pi/T; frac=VOL/info['lung_ml']
F.distribute_flow(br,peak*frac); R,br=F.tree_resistance(br,use_pedley=True)
print(f"\nRB3 子树阻力 {F.pa_per_m3s_to_cmH2O_per_L_s(R):.2f} cmH2O/(L/s); 折算全肺 {F.pa_per_m3s_to_cmH2O_per_L_s(R)*frac:.2f}")
print(f"  [文献全气道 1.0-2.0; 本子树缺上气道/气管/主支气管与小叶内气道, 只能作部分值]")
Rb_all=sum(b['R_own']*(b['n_terminals']/N)**2 for b in br)
Rb_big=sum(b['R_own']*(b['n_terminals']/N)**2 for b in br if b['diameter_mm']>2.0)
print(f">2mm 占本子树阻力 {Rb_big/Rb_all*100:.1f}%  [Macklem&Mead 1967 全肺 ~80%]")
n_ac=M.acinus_count_from_volume(VOL)
print(f"\n腺泡数估计 {n_ac:.0f} 个 (体积/187mm3); 终末细支气管 {2843*VOL/info['lung_ml']*9.85:.0f} 条")
print(f"  [Horsfield 全肺终末细支气管 27992 x {VOL/info['lung_ml']:.3f} = {27992*VOL/info['lung_ml']:.0f} 条]")
out=[dict(id=b['id'],parent=b['parent'],p0=b['p0'].tolist(),p1=b['p1'].tolist(),
          d=b['diameter_mm'],L=b['length_mm'],order=b['order'],n_term=b['n_terminals']) for b in br]
json.dump(dict(rb3_volume_ml=VOL,n_branches=len(br),n_terminal=int(nt),
               stem_order=int(stem['order']),stem_d_mm=float(stem['diameter_mm']),
               Rb=float(np.median(rat)),divisions_mean=float(ds.mean()),
               branches=out), open(W+'/generated_tree.json','w'))
print("\n已保存 generated_tree.json")
