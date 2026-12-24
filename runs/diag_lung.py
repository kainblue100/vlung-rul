import numpy as np, json, SimpleITK as sitk, sys, time
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from lung_seg import segment_lungs, split_left_right, spine_is_at_high_y, apex_is_at_high_z
W='/mnt/storage/bzhang/vlung_rb3/runs/ct'
img=sitk.ReadImage(W+'/ct.nii.gz'); hu=sitk.GetArrayFromImage(img).astype(np.float32)
sp=np.array(img.GetSpacing())[::-1]
print("shape",hu.shape,"spacing(z,y,x)",np.round(sp,3),"HU",int(hu.min()),int(hu.max()))
print("direction",np.round(img.GetDirection(),2))
t0=time.time(); lung,info=segment_lungs(hu,sp)
print("肺分割:",info,f"耗时{time.time()-t0:.0f}s")
np.save(W+'/lung_mask.npy',lung)
apex_hi=apex_is_at_high_z(lung); post_hi=spine_is_at_high_y(hu,lung)
print("肺尖在 z 大端?",apex_hi)
print("后方 = y 增大?",post_hi)
A,B=split_left_right(lung,hu); vox=np.prod(sp)/1000
print(f"x小侧 {A.sum()*vox:.0f} mL | x大侧 {B.sum()*vox:.0f} mL")
np.save(W+'/lung_xlow.npy',A); np.save(W+'/lung_xhigh.npy',B)
zs=np.nonzero(lung.any(axis=(1,2)))[0]; print("肺 z 范围",int(zs.min()),int(zs.max()))
json.dump(dict(spacing_zyx=sp.tolist(),apex_at_high_z=apex_hi,posterior_at_high_y=post_hi,
               lung_volume_ml=info['volume_ml'],xlow_ml=float(A.sum()*vox),xhigh_ml=float(B.sum()*vox),
               lung_z=[int(zs.min()),int(zs.max())]),
          open(W+'/orientation.json','w'),indent=1)
