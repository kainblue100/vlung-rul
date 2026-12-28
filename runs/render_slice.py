"""渲染 H&E 外观 + 用正确的立体学关系重做定量比对。

关键更正: 教材的"肺泡直径 200um"是【三维】直径; 切片上量到的是【随机截面轮廓】。
随机平面切过直径 D 的球, 平均轮廓直径 = (pi/4)*D = 0.785*D。
拿三维值直接比二维轮廓是方法错误 (本项目一度犯过)。
"""
import numpy as np, json, sys, time
from scipy import ndimage as ndi
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
import alveolar as A
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
d=np.load(W+'/slice_raw.npz')
sept=d['sept']; lum=d['lum']; air=d['air']; PXUM=float(d['px'])*1000; N=int(d['n'])
FOV=N*PXUM/1000.
print(f"切片 {FOV:.0f}x{FOV:.0f} mm, {PXUM:.0f} um/px, {N}x{N}")
rng=np.random.default_rng(11)

# ---------- 渲染 ----------
t0=time.time()
C=dict(air=np.array([252,252,253],np.uint8), septum=np.array([226,150,184],np.uint8),
       nucleus=np.array([82,48,110],np.uint8), rbc=np.array([222,86,86],np.uint8))
img=np.empty((N,N,3),np.uint8); img[:]=C['air']; img[sept]=C['septum']
si=np.nonzero(sept); ns=len(si[0])
area_mm2=ns*(PXUM/1000.)**2
# 核密度: 肺泡隔内细胞核, 按组织面积给密度 (模拟, 非重建)
n_nuc=int(area_mm2*2600)
k=rng.choice(ns,size=min(n_nuc,ns),replace=False)
nuc=np.zeros((N,N),bool); nuc[si[0][k],si[1][k]]=True
nuc=ndi.binary_dilation(nuc,iterations=1)&sept
img[nuc]=C['nucleus']
n_rbc=int(area_mm2*4200)
k2=rng.choice(ns,size=min(n_rbc,ns),replace=False)
rbc=np.zeros((N,N),bool); rbc[si[0][k2],si[1][k2]]=True
rbc=rbc&sept&~nuc
img[rbc]=C['rbc']
print(f"渲染 {time.time()-t0:.0f}s; 核 {nuc.sum()/1e3:.0f}k px, 红细胞 {rbc.sum()/1e3:.0f}k px")
import imageio.v3 as iio
iio.imwrite(W+'/slice_he_full.png', img[::2,::2])          # 全视野降采样
iio.imwrite(W+'/slice_he_zoom.png', img[1800:2800,1800:2800])  # 2x2mm 局部原分辨率
print("已保存 slice_he_full.png (全视野), slice_he_zoom.png (2x2mm 原分辨率)")

# ---------- 定量 ----------
Lm,nch=A.mean_linear_intercept_um(air,PXUM,n_lines=800,rng=rng)
l2,na=ndi.label(air&~lum)
sizes=ndi.sum(np.ones_like(l2),l2,range(1,na+1))*PXUM**2
big=sizes[sizes>5000]
prof=2*np.sqrt(np.median(big)/np.pi)
D3D=prof/(np.pi/4)          # 立体学反推三维直径
m=dict(Lm_um=float(Lm), air_fraction=float(air.mean()), lumen_fraction=float(lum.mean()),
       alveoli_per_mm2=float(len(big)/(FOV*FOV)), profile_diam_um=float(prof),
       inferred_3d_diam_um=float(D3D), n_profiles=int(len(big)), n_chords=int(nch))
print(f"\n{'指标':30s}{'本切片':>12s}{'文献':>16s}{'判定':>8s}")
def row(name,v,unit,lo,hi,src,indep=True):
    ok='吻合' if lo<=v<=hi else ('偏低' if v<lo else '偏高')
    mark='' if indep else '  (非独立)'
    print(f"{name:28s}{v:10.0f} {unit:3s}{lo:5.0f}-{hi:<5.0f}{ok:>8s}{mark}")
    return ok
print("--- 有检验力的指标 (未被直接设定) ---")
row('平均线性截距 Lm',Lm,'um',200,250,'')
row('气腔面积占比',air.mean()*100,'%',80,85,'')
print("--- 由构造决定, 不构成独立检验 ---")
row('肺泡切面轮廓直径',prof,'um',157*0.9,157*1.1,'',False)
row('  反推三维直径',D3D,'um',180,220,'',False)
row('单位面积肺泡数',len(big)/(FOV*FOV),'/mm2',20,30,'',False)
print(f"\n立体学关系: 随机平面切直径 D 的球, 平均轮廓直径 = (pi/4)D = 0.785D")
print(f"  D=200um -> 预期轮廓 157um; 实测 {prof:.0f}um")
print(f"管腔(肺泡管)面积占比 {lum.mean()*100:.1f}%")
print(f"  [Haefeli-Bleuer: 肺泡管内径/外径 = 270-500/700 -> 面积比 15-51%]")
json.dump(m,open(W+'/slice_metrics2.json','w'),indent=1)
