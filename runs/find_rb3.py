"""自气道骨架定位 右主支气管 -> 右上叶支气管 -> B1/B2/B3。
坐标约定: LIDC/LUNA16 的 .mhd 保留 DICOM LPS, 且两例 direction 均为单位阵。
  x 增大 -> 患者左   y 增大 -> 后方   z 增大 -> 上方
故: 前 = -y, 右 = -x, 上 = +z。
(基于解剖的启发式判据在本项目某一例上三证据不一致, 故以 LPS 约定为准,
 并用 右肺>左肺、肺尖在z大端 两项交叉核验, 二者在两例上均成立。)
"""
import numpy as np, json, sys
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from segment_rb3 import skeleton_to_branches
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
sk=np.load(W+'/skeleton.npz'); info=json.load(open(W+'/info.json'))
sp=np.array(info['spacing_zyx']); rad=np.load(W+'/airway_radius.npy')
pts=sk['points_vox']; deg=sk['degree']; edges=[tuple(e) for e in sk['edges']]
g=dict(points_vox=pts,edges=edges,degree=deg)
br=skeleton_to_branches(g,rad)
print(f"骨架分支段 {len(br)} 条")
def mm(p): return np.asarray(p,float)*sp          # (z,y,x) mm
def seg_info(path):
    P=pts[path]; A,B=mm(P[0]),mm(P[-1])
    r=np.array([rad[tuple(pts[i])] for i in path])
    L=np.sum(np.linalg.norm(np.diff(mm(P),axis=0),axis=1))
    return dict(path=path,p0=A,p1=B,len_mm=float(L),r_med=float(np.median(r)),
                d_med=float(2*np.median(r)))
S=[seg_info(p) for p in br]
S=[s for s in S if s['len_mm']>=3]
print(f"长度>=3mm 的 {len(S)} 条; 直径中位 {np.median([s['d_med'] for s in S]):.1f}mm "
      f"最大 {max(s['d_med'] for s in S):.1f}mm")
seed=np.array(info['seed'],float)*sp
# 气管: 距种子最近且直径最大的段
S.sort(key=lambda s: np.linalg.norm(s['p0']-seed)+np.linalg.norm(s['p1']-seed))
print("\n=== 距气管种子最近的 8 条段 (z,y,x mm) ===")
for s in S[:8]:
    c=(s['p0']+s['p1'])/2
    print(f"  长{s['len_mm']:5.1f}mm 直径{s['d_med']:5.1f}mm 中心 z{c[0]:6.0f} y{c[1]:6.0f} x{c[2]:6.0f}")
print("\n=== 直径最大的 12 条段 ===")
for s in sorted(S,key=lambda s:-s['d_med'])[:12]:
    c=(s['p0']+s['p1'])/2; v=s['p1']-s['p0']
    print(f"  长{s['len_mm']:5.1f} 直径{s['d_med']:5.1f} 中心 z{c[0]:5.0f} y{c[1]:5.0f} x{c[2]:5.0f}  "
          f"方向 dz{v[0]:5.0f} dy{v[1]:5.0f} dx{v[2]:5.0f}")
np.save(W+'/branch_count.npy', np.array([len(S)]))
