import numpy as np, json
from scipy import ndimage as ndi
W='/mnt/storage/bzhang/vlung_rb3/runs/ct'
m=np.load(W+'/airway_mask.npy'); ori=json.load(open(W+'/orientation.json'))
sp=np.array(ori['spacing_zyx']); print("spacing(z,y,x)",sp, "mask dtype",m.dtype,"sum",int(m.sum()))
for z in [620,600,560,500,420,380]:
    a=m[z].sum()*sp[1]*sp[2]
    if m[z].any():
        lab,n=ndi.label(m[z]); 
        print(f"z={z}: 面积 {a:7.1f} mm^2  连通域 {n}  等效直径 {2*np.sqrt(a/np.pi):5.1f} mm")
    else: print(f"z={z}: 空")
d=ndi.distance_transform_edt(m, sampling=tuple(sp))
print("EDT max", round(float(d.max()),2), "mm -> 直径", round(2*float(d.max()),1))
# 只在气管段上看
print("z=600 层内 EDT max", round(float(d[600].max()),2))
d2=ndi.distance_transform_edt(m[600], sampling=(sp[1],sp[2]))
print("单层二维 EDT max", round(float(d2.max()),2), "mm -> 直径", round(2*float(d2.max()),1))
