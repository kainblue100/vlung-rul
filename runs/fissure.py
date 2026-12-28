"""叶裂检测: 叶裂是肺实质内密度略高的【薄片状】结构。
用 Hessian 特征值的片状性度量(Frangi 类)挑出薄片, 再看能否分出斜裂与水平裂。
片状: 一个大负特征值(垂直片面方向), 另两个接近 0。"""
import numpy as np, json, SimpleITK as sitk, time
from scipy import ndimage as ndi
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
img=sitk.ReadImage(W+'/ct.nii.gz'); hu=sitk.GetArrayFromImage(img).astype(np.float32)
sp=np.array(json.load(open(W+'/info.json'))['spacing_zyx'])
right=np.load(W+'/right_lung.npy')
# 裁到右肺包围盒
idx=np.array(np.nonzero(right)); lo=idx.min(1); hi=idx.max(1)+1
sl=tuple(slice(a,b) for a,b in zip(lo,hi))
H=hu[sl]; M=right[sl]
print("右肺裁剪后", H.shape, f"{H.size/1e6:.1f}M 体素")
t0=time.time()
sig=np.array([1.0,1.0,1.0])/sp          # 1mm 平滑
S=ndi.gaussian_filter(H,sigma=sig)
# 候选: 肺内, HU 在叶裂密度区间
cand=M & (S>-780) & (S<-350)
print(f"候选体素 {cand.sum()/1e6:.2f}M ({cand.sum()/M.sum()*100:.1f}% 肺内)")
# Hessian (只在候选点取值)
g=np.gradient(S,*sp)
Hs=np.empty((cand.sum(),3,3),np.float32)
ii=np.nonzero(cand)
comp={}
for a in range(3):
    ga=np.gradient(g[a],*sp)
    for b in range(a,3):
        comp[(a,b)]=ga[b][ii]
for a in range(3):
    for b in range(a,3):
        Hs[:,a,b]=comp[(a,b)]; Hs[:,b,a]=comp[(a,b)]
del comp,g
ev=np.linalg.eigvalsh(Hs)               # 升序 l0<=l1<=l2
l0,l1,l2=ev[:,0],ev[:,1],ev[:,2]
print(f"Hessian {time.time()-t0:.0f}s")
# 片状度: l0 很负, |l1|,|l2| 相对小
eps=1e-6
plate=np.where((l0<0), np.abs(l0)*(1-np.abs(l1)/(np.abs(l0)+eps))*(1-np.abs(l2)/(np.abs(l0)+eps)), 0)
plate=np.clip(plate,0,None)
P=np.zeros(H.shape,np.float32); P[ii]=plate
thr=np.percentile(plate[plate>0],98)
sheet=P>thr
print(f"片状阈值 p98={thr:.4f}, 片状体素 {sheet.sum()/1e3:.0f}k")
lab,n=ndi.label(sheet, structure=np.ones((3,3,3)))
sizes=ndi.sum(np.ones_like(lab),lab,range(1,n+1))
order=np.argsort(sizes)[::-1]
print(f"连通片 {n} 个, 最大 5 个体素数: {[int(sizes[o]) for o in order[:5]]}")
print("\n最大 5 个片的空间范围 (裁剪坐标 z,y,x 体素):")
for o in order[:5]:
    m=lab==o+1; pts=np.array(np.nonzero(m))
    ext=pts.max(1)-pts.min(1)
    # 主方向: 看哪个方向最薄
    c=pts-pts.mean(1,keepdims=True)
    cov=np.cov(c); w,v=np.linalg.eigh(cov)
    print(f"  {int(sizes[o]):7d} 体素  范围 z{ext[0]:3d} y{ext[1]:3d} x{ext[2]:3d}  "
          f"最薄方向 {np.round(v[:,0],2)} 厚薄比 {np.sqrt(w[0]/w[2]):.3f}")
np.save(W+'/fissure_plate.npy', P)
np.save(W+'/fissure_crop.npy', np.array([lo,hi]))
print("\n已保存 fissure_plate.npy")
