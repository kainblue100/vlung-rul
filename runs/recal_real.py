"""在 CT 实测 RB3 掩膜上重新标定不对称参数。
目标: Horsfield Rb=1.38; 交叉核验: 树干直径应接近 CT 实测 B3 直径。"""
import numpy as np, json, sys
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
import morphometry as M
from airway_tree import grow, horsfield_order, assign_diameters
from collections import Counter
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
info=json.load(open(W+'/info.json')); ids=json.load(open(W+'/rb3_ids.json'))
sp=np.array(info['spacing_zyx']); m=np.load(W+'/rb3_mask.npy')
p1=np.array(ids['B3_p1']); p0=np.array(ids['B3_p0']); d0=(p1-p0)/np.linalg.norm(p1-p0)
def seeds_of(rng,SPACING=12.0):
    idx=np.array(np.nonzero(m)).T.astype(float)*sp
    lo,hi=idx.min(0),idx.max(0)
    g=np.mgrid[lo[0]:hi[0]:SPACING, lo[1]:hi[1]:SPACING, lo[2]:hi[2]:SPACING].reshape(3,-1).T
    g=g+rng.uniform(-SPACING*.25,SPACING*.25,g.shape)
    gi=np.round(g/sp).astype(int)
    ok=((gi>=0).all(1)&(gi[:,0]<m.shape[0])&(gi[:,1]<m.shape[1])&(gi[:,2]<m.shape[2]))
    gi=gi[ok]; g=g[ok]
    return g[m[gi[:,0],gi[:,1],gi[:,2]]]
def ev(a,b,n=3):
    rbs,sts,dps,dia=[],[],[],[]
    for s in range(n):
        rng=np.random.default_rng(200+s); sd=seeds_of(rng)
        samp=(lambda r: 0.5*r.beta(a,b)) if a else None
        br=grow(sd,p1,d0,asymmetry=samp,rng=rng); horsfield_order(br); assign_diameters(br,M)
        cnt=Counter(x['order'] for x in br)
        rbs.append(np.median([cnt[o]/cnt[o+1] for o in sorted(cnt) if o+1 in cnt and cnt[o+1]>0]))
        stem=[x for x in br if x['parent']==-1][0]
        sts.append(stem['order']); dia.append(stem['diameter_mm'])
        par={x['id']:x['parent'] for x in br}; d=[]
        for x in br:
            if x['is_terminal']:
                k,c=0,x['id']
                while par[c]>=0: c=par[c]; k+=1
                d.append(k)
        dps.append(np.mean(d))
    return np.mean(rbs),np.mean(sts),np.mean(dps),np.mean(dia)
print(f"CT 实测 B3 直径 {ids['B3_d_mm']:.1f} mm (EDT中位); CT 气管 12.1mm vs 文献 15-20mm -> CT 系统性偏低约 25%")
print(f"按同比例修正后 B3 约 {ids['B3_d_mm']/0.75:.1f} mm\n")
print(f"{'alpha':>6}{'beta':>6}{'Rb':>8}{'树干order':>10}{'树干D':>8}{'分级数':>8}")
print(f"{'对称基线':>10}", end=''); r=ev(None,None); print(f"{r[0]:8.3f}{r[1]:10.1f}{r[3]:8.2f}{r[2]:8.1f}")
best=None
for a,b in [(1.1,1.0),(2,1),(3,1),(4,1),(6,1),(8,1),(12,1),(20,1)]:
    r=ev(a,b); sc=abs(r[0]-1.38)
    f=''
    if best is None or sc<best[0]: best=(sc,a,b,r); f=' <--'
    print(f"{a:6.1f}{b:6.1f}{r[0]:8.3f}{r[1]:10.1f}{r[3]:8.2f}{r[2]:8.1f}{f}")
print(f"\n最优 Beta({best[1]},{best[2]}): Rb={best[3][0]:.3f} 树干order={best[3][1]:.0f} D={best[3][3]:.2f}mm 分级数={best[3][2]:.1f}")
json.dump(dict(alpha=best[1],beta=best[2],Rb=float(best[3][0]),stem_order=float(best[3][1]),
               stem_d=float(best[3][3]),divisions=float(best[3][2])),
          open(W+'/asym_calib.json','w'),indent=1)
