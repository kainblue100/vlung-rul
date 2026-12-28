"""随机取右上叶内一块做虚拟切片, 并做定量形态学比对。"""
import numpy as np, json, sys, time
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
import morphometry as M, alveolar as A
from airway_tree import grow, horsfield_order
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
info=json.load(open(W+'/info.json')); sp=np.array(info['spacing_zyx'])
rt=json.load(open(W+'/rul_tree.json'))
TB=rt['terminal_bronchioles']
tbp=np.array([t['p1'] for t in TB])            # (N,3) z,y,x mm
print(f"右上叶终末细支气管 {len(TB)} 条")
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 7)

# --- 随机取一个终末细支气管作为切片中心 ---
c=int(rng.integers(len(TB))); ctr=tbp[c]
print(f"随机选中第 {c} 条, 中心 z{ctr[0]:.0f} y{ctr[1]:.0f} x{ctr[2]:.0f} mm, 所属段 {TB[c]['seg']}")

FOV=10.0        # mm, 常规切片视野
PX=0.002        # mm/px = 2 um
SLAB=0.6        # mm, 需要参与 Voronoi 的厚板
N=int(FOV/PX)
print(f"切片 {FOV}x{FOV} mm, {PX*1000:.0f} um/px -> {N}x{N} = {N*N/1e6:.1f}M 像素")

# 平面基: 随机朝向
u=rng.normal(size=3); u/=np.linalg.norm(u)
e1=np.cross(u,[1.,0,0]); 
if np.linalg.norm(e1)<1e-6: e1=np.cross(u,[0,1.,0])
e1/=np.linalg.norm(e1); e2=np.cross(u,e1)
origin=ctr-(FOV/2)*e1-(FOV/2)*e2

# --- 该区域内的腺泡: 取中心附近的终末细支气管 ---
d=np.linalg.norm(tbp-ctr,axis=1)
near=np.nonzero(d<8.0)[0]
print(f"视野附近终末细支气管 {len(near)} 条")

# --- 每条终末细支气管生成腺泡内导管树 ---
t0=time.time()
VAC=M.ACINUS['volume_mm3_mean']
Rac=(VAC*3/(4*np.pi))**(1/3)
print(f"腺泡等效半径 {Rac:.2f} mm (体积 {VAC} mm3)")
duct_segs=[]; sac_pts=[]
for i in near:
    base=tbp[i]
    nsac=int(M.ACINUS_REGRESSIONS['n_alveolar_sacs']['intercept']
             +M.ACINUS_REGRESSIONS['n_alveolar_sacs']['slope']*VAC)
    # 肺泡囊位置: 腺泡球内均匀散布
    p=rng.normal(size=(nsac,3)); p/=np.linalg.norm(p,axis=1,keepdims=True)
    r=Rac*rng.random(nsac)**(1/3)
    sacs=base+p*r[:,None]
    dirv=np.array(TB[i]['p1'])-np.array(TB[i]['p0']); dirv/=max(np.linalg.norm(dirv),1e-9)
    br=grow(sacs,base,dirv,min_length_mm=0.25,rng=rng)
    horsfield_order(br)
    gmax=max(b['order'] for b in br)
    for b in br:
        gen=gmax-b['order']
        rr=A.duct_inner_radius_mm(gen) if not b['is_terminal'] else A.SAC_INNER_UM/2000.
        duct_segs.append((b['p0'],b['p1'],rr))
    sac_pts.append(sacs)
print(f"腺泡导管段 {len(duct_segs)} 条, 生成耗时 {time.time()-t0:.0f}s")

# --- 肺泡中心: 均匀堆积 (尺寸与密度正确) ---
# 第二版改成围绕肺泡管的套筒, Lm 虽升到 255um 但肺泡轮廓掉到 123um、密度掉到 14/mm2:
# 套筒之间出现大块不规则空腔, Lm 的改善是假象, 故退回均匀堆积。
# 架构的可辨识性改由渲染解决(管腔开口的平滑肌结节、细支气管壁、伴行动脉)。
lo=origin+np.minimum(0,FOV*e1)+np.minimum(0,FOV*e2)-SLAB*u
hi=origin+np.maximum(0,FOV*e1)+np.maximum(0,FOV*e2)+SLAB*u
bb=(np.minimum(lo,hi)-0.1, np.maximum(lo,hi)+0.1)
cen,sstep=A.pack_alveolar_centers(bb,rng=rng)
cen2,_=A.carve_ducts(cen,duct_segs,rng=rng)
print(f"均匀堆积间距 {sstep*1000:.0f} um; 挖去管腔后肺泡中心 {len(cen2)} 个")

# --- 栅格化 ---
t0=time.time()
lab,d1,d2=A.slice_labels(cen2,origin,e1,e2,N,N,PX)
print(f"栅格化 {time.time()-t0:.0f}s")
sept=(d2-d1) < (A.SEPTUM_THICKNESS_UM/1000.)
# 管腔: 沿导管轴采样成点集, 用 KD 树一次查询
# (逐段对全部像素做包围盒测试是 O(段数 x 像素数), 本项目实测会卡死)
t0=time.time()
from scipy.spatial import cKDTree as _KD
STEP=0.02   # mm, 轴向采样间距
ax=[]; axr=[]
for p0,p1,r in duct_segs:
    p0=np.asarray(p0,float); p1=np.asarray(p1,float)
    L=float(np.linalg.norm(p1-p0))
    k=max(int(L/STEP),2)
    t=np.linspace(0,1,k)[:,None]
    ax.append(p0+(p1-p0)*t); axr.append(np.full(k,r))
ax=np.vstack(ax); axr=np.concatenate(axr)
print(f"导管轴采样 {len(ax)} 点")
_t=_KD(ax)
lum=np.zeros((N,N),bool)
ROWS=max(1, 2_000_000//N)
jj=np.arange(N)
for i0 in range(0,N,ROWS):
    i1=min(i0+ROWS,N); ii=np.arange(i0,i1)
    Q=(origin + ii[:,None,None]*PX*e1 + jj[None,:,None]*PX*e2).reshape(-1,3)
    dd,kk=_t.query(Q,workers=-1)
    lum[i0:i1]=(dd<axr[kk]).reshape(i1-i0,N)
print(f"管腔计算 {time.time()-t0:.0f}s")
air=~sept; air[lum]=True
print(f"气腔占比 {air.mean()*100:.1f}%  (含管腔 {lum.mean()*100:.1f}%)")
np.savez_compressed(W+'/slice_raw.npz',sept=sept,lum=lum,air=air,
                    duct_p0=np.array([d[0] for d in duct_segs]),duct_p1=np.array([d[1] for d in duct_segs]),duct_r=np.array([d[2] for d in duct_segs]),
                    near_tb=np.array([tbp[i] for i in near]),near_tb0=np.array([TB[i]['p0'] for i in near]),
                    origin=origin,e1=e1,e2=e2,px=PX,n=N,center=ctr,seg=TB[c]['seg'])
# --- 定量指标 ---
Lm,nch=A.mean_linear_intercept_um(air,PX*1000)
from scipy import ndimage as ndi
l2,na=ndi.label(air & ~lum)
sizes=ndi.sum(np.ones_like(l2),l2,range(1,na+1))*(PX*1000)**2   # um^2
big=sizes[sizes>5000]
print(f"\n=== 定量形态学 ===")
print(f"{'指标':28s}{'本切片':>14s}{'人正常肺文献值':>22s}")
print(f"{'平均线性截距 Lm':26s}{Lm:10.0f} um{'200-250 um':>20s}")
print(f"{'气腔面积占比':28s}{air.mean()*100:10.1f} %{'约 80-85%':>19s}")
print(f"{'肺泡轮廓数':29s}{len(big):10d} 个{'-':>19s}")
print(f"{'单位面积肺泡数':27s}{len(big)/(FOV*FOV):10.1f} /mm2{'约 25 /mm2 (200um径推算)':>16s}")
print(f"{'肺泡等效直径':28s}{2*np.sqrt(np.median(big)/np.pi):10.0f} um{'约 200 um':>19s}")
print(f"{'隔膜厚度(设定)':27s}{A.SEPTUM_THICKNESS_UM:10.0f} um{'含毛细血管 5-10 um':>18s}")
json.dump(dict(Lm_um=float(Lm),air_frac=float(air.mean()),lumen_frac=float(lum.mean()),
               n_profiles=int(len(big)),per_mm2=float(len(big)/(FOV*FOV)),
               median_diam_um=float(2*np.sqrt(np.median(big)/np.pi)),
               fov_mm=FOV,px_um=PX*1000,center=ctr.tolist(),seg=TB[c]['seg'],
               n_acini=int(len(near)),n_duct_segs=len(duct_segs),n_alveoli=int(len(cen2))),
          open(W+'/slice_metrics.json','w'),indent=1)
print("\n已保存 slice_raw.npz, slice_metrics.json")
