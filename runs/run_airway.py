import numpy as np, json, sys, time, SimpleITK as sitk
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from lung_seg import apex_is_at_high_z, trachea_seed
from airway_ct import region_grow_airway, skeleton_graph, radius_map
W='/mnt/storage/bzhang/vlung_rb3/runs/ct'
img=sitk.ReadImage(W+'/ct.nii.gz'); hu=sitk.GetArrayFromImage(img).astype(np.float32)
lung=np.load(W+'/lung_mask.npy'); ori=json.load(open(W+'/orientation.json'))
sp=np.array(ori['spacing_zyx']); vox=np.prod(sp)/1000
apex_hi=apex_is_at_high_z(lung); print("头端在 z 大端?",apex_hi)
seed=trachea_seed(lung,apex_hi,hu=hu); print("气管种子",seed,"该点 HU",float(hu[seed]))
t0=time.time()
maxv=int(150/vox)
mask,thr,hist=region_grow_airway(hu,seed,thresholds=list(range(-1000,-780,5)),
                                 growth_ratio=2.0,max_volume_voxels=maxv,
                                 min_voxels_for_ratio=int(12/vox))
print(f"耗时 {time.time()-t0:.0f}s  选用阈值 {thr} HU")
print("阈值-体积(mL):",[(t,round(v*vox,1)) for t,v in hist])
print(f"气道腔体积 {mask.sum()*vox:.1f} mL   [Horsfield 隆嵴->小叶支气管 71 mL; 含上气道约150mL]")
zs=np.nonzero(mask.any(axis=(1,2)))[0]; print(f"气道 z 跨度 {(zs.max()-zs.min())*sp[0]:.0f} mm")
np.save(W+'/airway_mask.npy',mask)
rad=radius_map(mask,sp); np.save(W+'/airway_radius.npy',rad.astype(np.float32))
print(f"最大局部半径 {rad.max():.2f} mm -> 直径 {2*rad.max():.1f} mm  [气管 15-20mm]")
g=skeleton_graph(mask,sp)
print(f"骨架点 {len(g['points_vox'])} 端点 {int((g['degree']==1).sum())} 分叉 {int((g['degree']>2).sum())}")
np.savez_compressed(W+'/skeleton.npz',points_vox=g['points_vox'],edges=np.array(g['edges']),
                    degree=g['degree'],spacing=sp)
json.dump(dict(apex_at_high_z=bool(apex_hi),seed=[int(x) for x in seed],threshold_hu=int(thr),
               volume_ml=float(mask.sum()*vox),max_diameter_mm=float(2*rad.max()),
               hist=[(int(t),float(v*vox)) for t,v in hist]),
          open(W+'/airway_info.json','w'),indent=1)
