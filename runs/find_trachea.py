import numpy as np, json, sys
from scipy import ndimage as ndi
W='/mnt/storage/bzhang/vlung_rb3/runs/ct'
lung=np.load(W+'/lung_mask.npy'); ori=json.load(open(W+'/orientation.json'))
sp=np.array(ori['spacing_zyx']); vox=np.prod(sp)/1000
Z,Y,X=lung.shape
print("逐端检查肺掩膜 (面积 mm^2, 连通域数, 距中线 mm):")
for tag,zz in [('z=0 端', range(0,8)), ('z=635 端', range(Z-8,Z))]:
    for z in zz:
        m=lung[z]
        if not m.any(): print(f"  {tag} z={z}: 空"); continue
        lab,n=ndi.label(m)
        areas=ndi.sum(np.ones_like(lab),lab,range(1,n+1))*sp[1]*sp[2]
        cs=ndi.center_of_mass(m,lab,range(1,n+1))
        d=[abs(c[1]-X/2)*sp[2] for c in cs]
        print(f"  {tag} z={z}: n={n} 面积={[int(a) for a in areas][:4]} 距中线={[round(x,1) for x in d][:4]}")
    print()
