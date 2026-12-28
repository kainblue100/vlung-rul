# -*- coding: utf-8 -*-
"""把整个右上叶体素化成一张三维纹理, 供着色器里程序化生成细胞。

不存细胞 —— 右上叶 1286 mL / 每肺泡 18e6 um3 约 7000 万个肺泡, 细胞十亿量级,
实例化渲染不可能。改为: 粗网格只存"这里是什么组织、密度多少",
细胞在片元着色器里按位置哈希程序化生成, 近看才出现。
通道: R=肺实质占比 G=气道邻近度 B=血管邻近度 A=保留(肿瘤)
"""
import json, numpy as np
from scipy import ndimage
from PIL import Image
D='/mnt/storage/bzhang/vlung_rb3/runs/ct2'; OUT='/mnt/storage/bzhang/vlung_rb3/docs/data'
info=json.load(open(f'{D}/info.json')); sp=np.array(info['spacing_zyx'])
rul=np.load(f'{D}/rul_mask.npy'); aw=np.load(f'{D}/airway_mask.npy'); ves=np.load(f'{D}/vessel_mask.npy')
idx=np.argwhere(rul); lo=idx.min(0); hi=idx.max(0)+1
print(f"RUL 包围盒 体素 {lo} -> {hi}, 尺寸 mm {np.round((hi-lo)*sp,1)}")
sl=tuple(slice(lo[i],hi[i]) for i in range(3))
rul=rul[sl]; aw=aw[sl]; ves=ves[sl]
Nz=96; Ny=96; Nx=96
def down(m):
    z=[Nz/m.shape[0],Ny/m.shape[1],Nx/m.shape[2]]
    return np.clip(ndimage.zoom(m.astype(np.float32),z,order=1),0,1)
P=down(rul&~aw&~ves); A=down(aw); V=down(ves)
# 邻近度: 距离场转成 0-1
res_mm=(hi-lo)*sp/np.array([Nz,Ny,Nx])
print(f"体素化 {Nz}x{Ny}x{Nx}, 每体素 {np.round(res_mm,2)} mm")
dA=ndimage.distance_transform_edt(down(aw)<0.2,sampling=res_mm)
dV=ndimage.distance_transform_edt(down(ves)<0.2,sampling=res_mm)
GA=np.exp(-dA/6.0); GV=np.exp(-dV/6.0)
print(f"肺实质占比 均值 {P[P>0].mean():.3f}, 非零体素 {int((P>0.02).sum()):,}")
# 打包成 PNG 图集: 96 层, 12x8 排布 -> 1152x768
cols,rows=12,8
atlas=np.zeros((rows*Ny,cols*Nx,4),np.uint8)
for z in range(Nz):
    r,c=divmod(z,cols)
    atlas[r*Ny:(r+1)*Ny, c*Nx:(c+1)*Nx, 0]=(P[z]*255).astype(np.uint8)
    atlas[r*Ny:(r+1)*Ny, c*Nx:(c+1)*Nx, 1]=(GA[z]*255).astype(np.uint8)
    atlas[r*Ny:(r+1)*Ny, c*Nx:(c+1)*Nx, 2]=(GV[z]*255).astype(np.uint8)
    atlas[r*Ny:(r+1)*Ny, c*Nx:(c+1)*Nx, 3]=255
Image.fromarray(atlas).save(f'{OUT}/organ_volume.png',optimize=True)
import os
meta=dict(nx=Nx,ny=Ny,nz=Nz,cols=cols,rows=rows,
  bbox_min_mm=[float(x) for x in (lo*sp)[::-1]],      # x,y,z
  bbox_size_mm=[float(x) for x in ((hi-lo)*sp)[::-1]],
  voxel_mm=[float(x) for x in res_mm[::-1]],
  channels="R=肺实质占比 G=气道邻近度 B=血管邻近度 A=255",
  alveoli_total=int(1286*1000*1e9/18e6),
  note="细胞不存储, 由着色器按位置程序化生成; 本纹理只给出组织类型与密度")
json.dump(meta,open(f'{OUT}/organ_volume.json','w'),ensure_ascii=False,indent=1)
print(f"写出 organ_volume.png {os.path.getsize(OUT+'/organ_volume.png')/1024:.0f} KB  ({atlas.shape[1]}x{atlas.shape[0]})")
print(f"该肺叶理论肺泡总数 {meta['alveoli_total']:,}")
