import numpy as np, json, SimpleITK as sitk
from scipy import ndimage as ndi
W='/mnt/storage/bzhang/vlung_rb3/runs/ct'
img=sitk.ReadImage(W+'/ct.nii.gz'); hu=sitk.GetArrayFromImage(img).astype(np.float32)
lung=np.load(W+'/lung_mask.npy'); ori=json.load(open(W+'/orientation.json'))
sp=np.array(ori['spacing_zyx'])
# 气管截面 = 头端 lung 掩膜的单连通域
for z in [630,620,610,600]:
    m=lung[z]; lab,n=ndi.label(m)
    sizes=ndi.sum(np.ones_like(lab),lab,range(1,n+1))
    i=int(np.argmax(sizes))+1; comp=lab==i
    v=hu[z][comp]
    print(f"z={z} 最大域 面积{comp.sum()*sp[1]*sp[2]:6.1f}mm2  HU: min{v.min():6.0f} p5{np.percentile(v,5):6.0f} 中位{np.median(v):6.0f} p95{np.percentile(v,95):6.0f}")
print()
# 肺实质 HU
mid=lung[300:340]; hm=hu[300:340][mid]
print(f"肺实质(含血管) HU: p5 {np.percentile(hm,5):.0f} 中位 {np.median(hm):.0f} p95 {np.percentile(hm,95):.0f}")
print()
# 平滑后再看
sm=ndi.gaussian_filter(hu[595:636], sigma=(1.0,0.7,0.7))
for z in [630,620,610]:
    m=lung[z]; lab,n=ndi.label(m); sizes=ndi.sum(np.ones_like(lab),lab,range(1,n+1))
    comp=lab==int(np.argmax(sizes))+1
    v=sm[z-595][comp]
    print(f"平滑后 z={z}: HU min{v.min():6.0f} p5{np.percentile(v,5):6.0f} 中位{np.median(v):6.0f}")
