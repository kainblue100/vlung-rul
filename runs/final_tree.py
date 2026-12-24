"""最终生成: 10 次重复给出均值+-SD, 并保存一个代表性实现。
生成器是随机的, 单次实现不可靠(实测 Rb 在 1.17-1.41 间波动), 故必须报告离散度。"""
import numpy as np, json, sys
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
import morphometry as M, physiology as P, flow as F
from airway_tree import grow, horsfield_order, assign_diameters, airway_volume_ml, default_asymmetry
from collections import Counter
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
info=json.load(open(W+'/info.json')); ids=json.load(open(W+'/rb3_ids.json'))
sp=np.array(info['spacing_zyx']); vox=float(np.prod(sp))/1000
m=np.load(W+'/rb3_mask.npy'); VOL=float(m.sum()*vox)
p1=np.array(ids['B3_p1']); p0=np.array(ids['B3_p0']); d0=(p1-p0)/np.linalg.norm(p1-p0)
idx=np.array(np.nonzero(m)).T.astype(float)*sp; lo,hi=idx.min(0),idx.max(0)
def seeds_of(rng,S=12.0):
    g=np.mgrid[lo[0]:hi[0]:S, lo[1]:hi[1]:S, lo[2]:hi[2]:S].reshape(3,-1).T
    g=g+rng.uniform(-S*.25,S*.25,g.shape); gi=np.round(g/sp).astype(int)
    ok=((gi>=0).all(1)&(gi[:,0]<m.shape[0])&(gi[:,1]<m.shape[1])&(gi[:,2]<m.shape[2]))
    gi=gi[ok]; g=g[ok]; return g[m[gi[:,0],gi[:,1],gi[:,2]]]
res=[]; keep=None
for s in range(10):
    rng=np.random.default_rng(1000+s); sd=seeds_of(rng)
    br=grow(sd,p1,d0,asymmetry=default_asymmetry,rng=rng)
    horsfield_order(br); assign_diameters(br,M)
    cnt=Counter(x['order'] for x in br)
    Rb=np.median([cnt[o]/cnt[o+1] for o in sorted(cnt) if o+1 in cnt and cnt[o+1]>0])
    stem=[x for x in br if x['parent']==-1][0]; N=stem['n_terminals']
    par={x['id']:x['parent'] for x in br}; dv=[]
    for x in br:
        if x['is_terminal']:
            k,c=0,x['id']
            while par[c]>=0: c=par[c]; k+=1
            dv.append(k)
    T=60.0/P.HUMAN_VENTILATION['respiratory_rate_per_min']['value']
    peak=P.HUMAN_VENTILATION['tidal_volume_ml']['value']*1e-6*np.pi/T
    frac=VOL/info['lung_ml']
    F.distribute_flow(br,peak*frac); R,br=F.tree_resistance(br,use_pedley=True)
    Ra=sum(x['R_own']*(x['n_terminals']/N)**2 for x in br)
    Rbig=sum(x['R_own']*(x['n_terminals']/N)**2 for x in br if x['diameter_mm']>2.0)
    res.append(dict(Rb=Rb,stem_order=stem['order'],stem_d=stem['diameter_mm'],
                    nterm=sum(x['is_terminal'] for x in br),nbr=len(br),
                    div=np.mean(dv),vol=airway_volume_ml(br),
                    Rlung=F.pa_per_m3s_to_cmH2O_per_L_s(R)*frac,big=Rbig/Ra*100))
    if abs(Rb-1.38)<(abs(keep[0]-1.38) if keep else 9): keep=(Rb,br,sd)
def ms(k): 
    v=np.array([r[k] for r in res]); return v.mean(),v.std(ddof=1)
print(f"RB3 实测体积 {VOL:.0f} mL (全肺 {VOL/info['lung_ml']*100:.1f}%)")
print(f"\n{'量':34s}{'生成(10次 均值±SD)':>22s}{'实测/目标':>22s}")
rows=[('小叶支气管(终末支)条数','nterm',f"{2843*VOL/info['lung_ml']:.0f} (Horsfield 2843 x 占比)"),
      ('相邻order分支数比 Rb','Rb','1.38 (Horsfield)'),
      ('段支气管->小叶支气管 分级数','div','约10.6 (14.6 减隆嵴->段约4级)'),
      ('树干 Horsfield order','stem_order','-'),
      ('树干直径 mm','stem_d',f"{ids['B3_d_mm']:.1f} (CT实测B3)"),
      ('分支总数','nbr','-'),
      ('树内腔体积 mL','vol','-'),
      ('折算全肺气道阻力','Rlung','1.0-2.0 (文献, 本子树两头缺)'),
      ('>2mm占子树阻力 %','big','约80 (Macklem&Mead 全肺)')]
for name,k,tgt in rows:
    mu,sd=ms(k); print(f"{name:32s}{mu:10.2f} ± {sd:<8.2f}{tgt:>22s}")
Rb,br,sd_pts=keep
print(f"\n保存代表性实现 (Rb={Rb:.3f}, 最接近 1.38)")
out=[dict(id=b['id'],parent=b['parent'],p0=[float(v) for v in b['p0']],p1=[float(v) for v in b['p1']],
          d=float(b['diameter_mm']),L=float(b['length_mm']),order=int(b['order']),
          n_term=int(b['n_terminals'])) for b in br]
json.dump(dict(rb3_volume_ml=VOL,rb3_fraction=VOL/info['lung_ml'],
               n_branches=len(br),n_terminal=int(sum(b['is_terminal'] for b in br)),
               Rb=float(Rb),repeats=res,
               ct_b3_diameter_mm=ids['B3_d_mm'],
               spacing_zyx=sp.tolist(),branches=out),
          open(W+'/final_tree.json','w'),indent=None)
np.save(W+'/lobule_seeds.npy',sd_pts)
print("已保存 final_tree.json, lobule_seeds.npy")
