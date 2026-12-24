"""选定扫描后的完整 CT 流程: 肺分割 -> 方位 -> 气道区域生长 -> 骨架。"""
import numpy as np, json, sys, time, SimpleITK as sitk
from scipy import ndimage as ndi
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from lung_seg import segment_lungs, split_left_right, apex_is_at_high_z, spine_is_at_high_y, trachea_seed
from airway_ct import region_grow_airway, skeleton_graph, radius_map
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
import os; os.makedirs(W,exist_ok=True)
rows=json.load(open('/mnt/storage/bzhang/vlung_rb3/runs/ct/scan_screen.json'))
cand=[r for r in rows if r['sep']>=140 and 4000<=r['lung_ml']<=6500]
cand.sort(key=lambda r:(r['slice_mm'], -r['sep']))
sel=cand[0]
print("选用:",sel['uid'])
print(f"  层厚 {sel['slice_mm']}mm  肺 {sel['lung_ml']:.0f}mL  腔p25 {sel['lumen_p25']:.0f}  实质 {sel['paren_med']:.0f}  分离度 {sel['sep']:.0f} HU")
img=sitk.ReadImage(sel['path']); sitk.WriteImage(img, W+'/ct.nii.gz')
hu=sitk.GetArrayFromImage(img).astype(np.float32); sp=np.array(img.GetSpacing())[::-1]
vox=float(np.prod(sp))/1000
print("shape",hu.shape,"spacing",np.round(sp,3))
lung,info=segment_lungs(hu,sp); np.save(W+'/lung_mask.npy',lung)
apex_hi=apex_is_at_high_z(lung); post_hi=spine_is_at_high_y(hu,lung)
A,B=split_left_right(lung,hu)
va,vb=A.sum()*vox,B.sum()*vox
# 右肺大于左肺(左肺有心切迹)
right_is_xlow = va>vb
RIGHT,LEFT=(A,B) if right_is_xlow else (B,A)
print(f"肺 {info['volume_ml']:.0f} mL | 头端z大端 {apex_hi} | 后方y增大 {post_hi}")
print(f"x小侧 {va:.0f} mL, x大侧 {vb:.0f} mL -> 右肺在 x{'小' if right_is_xlow else '大'}侧, 右{max(va,vb):.0f} 左{min(va,vb):.0f} mL")
np.save(W+'/right_lung.npy',RIGHT); np.save(W+'/left_lung.npy',LEFT)
seed=trachea_seed(lung,apex_hi,hu=hu); print("气管种子",seed,"HU",float(hu[seed]))
t0=time.time()
mask,thr,hist=region_grow_airway(hu,seed,thresholds=list(range(-1000,-600,5)),
                                 growth_ratio=2.0,max_volume_voxels=int(200/vox),
                                 min_voxels_for_ratio=int(12/vox))
print(f"区域生长 {time.time()-t0:.0f}s 阈值 {thr} HU 体积 {mask.sum()*vox:.1f} mL")
print("轨迹:",[(t,round(v*vox,1)) for t,v in hist][-14:])
zs=np.nonzero(mask.any(axis=(1,2)))[0]
print(f"z跨度 {(zs.max()-zs.min())*sp[0]:.0f} mm")
ncomp=[ndi.label(mask[z])[1] for z in range(zs.min(),zs.max(),30)]
print(f"逐层连通域数 中位 {int(np.median(ncomp))} 最大 {max(ncomp)}  (越小越像一棵完整的树)")
rad=radius_map(mask,sp)
print(f"最大半径 {rad.max():.2f} mm -> 直径 {2*rad.max():.1f} mm  [气管 15-20mm]")
np.save(W+'/airway_mask.npy',mask); np.save(W+'/airway_radius.npy',rad.astype(np.float32))
json.dump(dict(uid=sel['uid'],spacing_zyx=sp.tolist(),apex_at_high_z=bool(apex_hi),
               posterior_at_high_y=bool(post_hi),right_is_xlow=bool(right_is_xlow),
               lung_ml=info['volume_ml'],right_ml=float(max(va,vb)),left_ml=float(min(va,vb)),
               airway_threshold=int(thr),airway_ml=float(mask.sum()*vox),
               max_diameter_mm=float(2*rad.max()),seed=[int(x) for x in seed]),
          open(W+'/info.json','w'),indent=1)
g=skeleton_graph(mask,sp)
print(f"骨架点 {len(g['points_vox'])} 端点 {int((g['degree']==1).sum())} 分叉 {int((g['degree']>2).sum())}")
np.savez_compressed(W+'/skeleton.npz',points_vox=g['points_vox'],edges=np.array(g['edges']),
                    degree=g['degree'],spacing=sp)
print("完成")
