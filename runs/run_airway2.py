import numpy as np, json, sys, time, SimpleITK as sitk
from scipy import ndimage as ndi
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from lung_seg import apex_is_at_high_z, trachea_seed
from airway_ct import airway_by_radius_pruning
W='/mnt/storage/bzhang/vlung_rb3/runs/ct'
img=sitk.ReadImage(W+'/ct.nii.gz'); hu=sitk.GetArrayFromImage(img).astype(np.float32)
lung=np.load(W+'/lung_mask.npy'); ori=json.load(open(W+'/orientation.json'))
sp=np.array(ori['spacing_zyx']); vox=np.prod(sp)/1000
apex_hi=apex_is_at_high_z(lung); seed=trachea_seed(lung,apex_hi,hu=hu)
print("头端z大端",apex_hi,"种子",seed,"HU",float(hu[seed]))
for rmin in [1.0,1.2,1.5]:
    t0=time.time()
    m,dist,info=airway_by_radius_pruning(hu,seed,sp,air_thr=-900,min_radius_mm=rmin)
    zs=np.nonzero(m.any(axis=(1,2)))[0]
    # 每层连通域数(判断是否碎)
    ncomp=[ndi.label(m[z])[1] for z in range(zs.min(),zs.max(),40)]
    print(f"r>={rmin}mm: 体积 {m.sum()*vox:6.1f} mL  z跨度 {(zs.max()-zs.min())*sp[0]:5.0f} mm  "
          f"层连通域中位 {int(np.median(ncomp))}  最大半径 {dist[m].max():.1f} mm (直径 {2*dist[m].max():.1f})  {time.time()-t0:.0f}s")
    np.save(W+f'/airway_r{rmin}.npy', m)
    if rmin==1.2: np.save(W+'/air_dist.npy', dist.astype(np.float32)); json.dump(info,open(W+'/airway2_info.json','w'),indent=1)
