"""筛选扫描: 气管腔 HU 必须显著低于肺实质。
注意: LUNA16 的 FOV 外填充值为 -3024, 必须先剔除与 x/y 边界相连的体外空气,
      否则端层最大连通域取到的是体外空气而不是气管 (本项目踩过)。"""
import numpy as np, glob, os, sys, json
import SimpleITK as sitk
from scipy import ndimage as ndi
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from lung_seg import segment_lungs, apex_is_at_high_z, trachea_seed
RAW='/mnt/storage/bzhang/vlung_rb3/data/ct/raw'
paths=sorted(glob.glob(os.path.join(RAW,'**','*.mhd'),recursive=True))
rows=[]
for p in paths[:22]:
    try:
        r=sitk.ImageFileReader(); r.SetFileName(p); r.ReadImageInformation()
        sp=np.array(r.GetSpacing())[::-1]; sz=np.array(r.GetSize())[::-1]
        if sp[0]>1.3 or sz[0]*sp[0]<250: continue
        img=sitk.ReadImage(p); hu=sitk.GetArrayFromImage(img).astype(np.float32)
        lung,info=segment_lungs(hu,sp)
        if info['volume_ml']<2000 or info['volume_ml']>9000: 
            print(f"{os.path.basename(p)[:18]}.. 肺体积异常 {info['volume_ml']:.0f} mL, 跳过"); continue
        hi=apex_is_at_high_z(lung); zs=np.nonzero(lung.any(axis=(1,2)))[0]
        z = int(zs[-1]-5) if hi else int(zs[0]+5)
        m=lung[z]; lab,n=ndi.label(m); X=hu.shape[2]
        best=None
        for i in range(1,n+1):
            c=lab==i; a=c.sum()*sp[1]*sp[2]
            if not (40<=a<=900): continue
            cy,cx=ndi.center_of_mass(c); d=abs(cx-X/2)*sp[2]
            if best is None or d<best[0]: best=(d,c,a)
        if best is None: print(f"{os.path.basename(p)[:18]}.. 未找到气管截面, 跳过"); continue
        _,comp,area=best
        lum=hu[z][comp]; lum_p25=float(np.percentile(lum,25)); lum_med=float(np.median(lum))
        zmid=int((zs[0]+zs[-1])//2); pm=lung[zmid]
        par=hu[zmid][pm]; par=par[par>-1100]; par_med=float(np.median(par))
        sep=par_med-lum_p25
        rows.append(dict(path=p,uid=os.path.basename(p)[:-4],slice_mm=float(sp[0]),
                         trachea_area=float(area),lumen_p25=lum_p25,lumen_med=lum_med,
                         paren_med=par_med,sep=float(sep),lung_ml=info['volume_ml']))
        print(f"{os.path.basename(p)[:16]}.. 层厚{sp[0]:.2f} 肺{info['volume_ml']:5.0f}mL 气管{area:5.1f}mm2 "
              f"腔p25{lum_p25:6.0f} 腔中位{lum_med:6.0f} 实质{par_med:6.0f} 分离度{sep:6.0f}")
    except Exception as e:
        print(f"{os.path.basename(p)[:16]}.. 失败 {type(e).__name__}")
rows.sort(key=lambda r:-r['sep'])
print("\n=== 分离度最好的 5 例 ===")
for r in rows[:5]:
    print(f"  层厚{r['slice_mm']:.2f} 分离度{r['sep']:.0f} HU 腔p25{r['lumen_p25']:.0f} 实质{r['paren_med']:.0f} 肺{r['lung_ml']:.0f}mL")
json.dump(rows,open('/mnt/storage/bzhang/vlung_rb3/runs/ct/scan_screen.json','w'),indent=1)
