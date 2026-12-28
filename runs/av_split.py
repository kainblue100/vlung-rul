"""动静脉分离: 改用连通性 + 近端伴行判据。
依据: 肺动脉与肺静脉是两棵独立的树, 除毛细血管外不吻合。
  用较高阈值打断部分容积造成的伪连接, 得到若干独立树;
  每棵树取其【最粗的近端部分】(那里 CT 气道树仍存在)判断是否伴行气道。
"""
import numpy as np, json, sys, SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from vessel_ct import segment_vessels, vessel_radius
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
img=sitk.ReadImage(W+'/ct.nii.gz'); hu=sitk.GetArrayFromImage(img).astype(np.float32)
info=json.load(open(W+'/info.json')); sp=np.array(info['spacing_zyx']); vox=float(np.prod(sp))/1000
right=np.load(W+'/right_lung.npy'); air=np.load(W+'/airway_mask.npy')
sk=np.load(W+'/skeleton.npz'); cl=sk['points_vox']*sp
tree=cKDTree(cl)
for THR in [-450,-400,-350]:
    ves,inf=segment_vessels(hu,right,sp,hu_thr=THR,airway_mask=air,min_component_ml=0.2)
    rad=vessel_radius(ves,sp)
    lab,n=ndi.label(ves,structure=np.ones((3,3,3)))
    cnt=np.bincount(lab.ravel()); 
    order=[i for i in np.argsort(cnt)[::-1] if i>0][:8]
    print(f"\n=== 阈值 {THR} HU: {inf['volume_ml']:.1f} mL, {n} 连通域 ===")
    print(f"{'#':>3}{'体积mL':>9}{'最大直径mm':>12}{'近端到气道中位mm':>18}{'判定':>8}")
    for i in order:
        m=lab==i
        v=cnt[i]*vox
        r=rad[m]
        idx=np.array(np.nonzero(m)).T
        # 近端 = 半径最大的前 10% 体素
        k=max(int(len(r)*0.10),20)
        sel=np.argsort(r)[::-1][:k]
        d,_=tree.query(idx[sel]*sp, workers=-1)
        md=float(np.median(d))
        verdict='动脉(伴行)' if md<12 else ('静脉(不伴行)' if md>20 else '不确定')
        print(f"{i:>3}{v:9.1f}{2*r.max():12.1f}{md:18.1f}{verdict:>12}")
