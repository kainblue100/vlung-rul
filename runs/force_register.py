# -*- coding: utf-8 -*-
"""把 LUAD Visium 切片强行配准到本例右上叶几何。

这是杜撰的配准。切片来自其他患者, 与本例 CT 无任何真实对应关系。
本脚本做两件事:
  1) 按明确声明的变换把切片置入 RUL 三维体
  2) 量化这个配准错在哪 —— 几何误差表 + 一个阴性对照
参照项目(morphgen-lung-3d)把 CODA 塞进 MDA 肺叶时用的也是杜撰仿射, 并列出误差表。
"""
import json, numpy as np
from scipy import ndimage

D="/mnt/storage/bzhang/vlung_rb3/runs/ct2"
OUT="/mnt/storage/bzhang/vlung_rb3/docs/data"
info=json.load(open(f"{D}/info.json")); sp=np.array(info["spacing_zyx"])   # z,y,x mm
rul=np.load(f"{D}/rul_mask.npy"); rb3=np.load(f"{D}/rb3_mask.npy")
aw =np.load(f"{D}/airway_mask.npy"); ves=np.load(f"{D}/vessel_mask.npy")
print(f"掩膜 {rul.shape}, 体素 {sp} mm, RUL {rul.sum()*np.prod(sp)/1000:.0f} mL, RB3 {rb3.sum()*np.prod(sp)/1000:.0f} mL")

# —— 人为选择 1: 切片平面取 B3 供区体素最多的那个轴位层 —— 
counts=rb3.sum(axis=(1,2)); z0=int(np.argmax(counts))
print(f"人为选择的层面 z={z0} (该层 B3 体素 {counts[z0]}, 全层最大)")
# —— 人为选择 2: 切片中心取该层 B3 的质心 ——
yy,xx=np.where(rb3[z0]); cy,cx=float(yy.mean()),float(xx.mean())
print(f"人为选择的中心 (y,x)=({cy:.1f},{cx:.1f}) 体素 = ({cy*sp[1]:.1f},{cx*sp[2]:.1f}) mm")
# —— 人为选择 3: 面内旋转取 0 度, 不缩放 (Visium 本身就是真实尺寸) ——
ROT_DEG=0.0; SCALE=1.0

# 该层的距离场 (mm), 供阴性对照用
d_ves=ndimage.distance_transform_edt(~ves[z0], sampling=sp[1:])
d_aw =ndimage.distance_transform_edt(~aw[z0],  sampling=sp[1:])

spa=json.load(open(f"{OUT}/spatial_luad.json"))
MODS=["hypoxia","proliferation","emt","angiogenesis","myeloid","epithelial"]
rows=[]; placed={}
for s in spa["sections"]:
    x=np.array(s["x"],float); y=np.array(s["y"],float)          # um
    x-=x.mean(); y-=y.mean()
    th=np.deg2rad(ROT_DEG); xr=x*np.cos(th)-y*np.sin(th); yr=x*np.sin(th)+y*np.cos(th)
    # um -> mm -> 体素
    vx=cx+xr*SCALE/1000.0/sp[2]; vy=cy+yr*SCALE/1000.0/sp[1]
    vxi=np.clip(np.round(vx).astype(int),0,rul.shape[2]-1)
    vyi=np.clip(np.round(vy).astype(int),0,rul.shape[1]-1)
    in_rul=rul[z0][vyi,vxi]; in_rb3=rb3[z0][vyi,vxi]
    in_aw =aw[z0][vyi,vxi];  in_ves=ves[z0][vyi,vxi]
    dv=d_ves[vyi,vxi]; da=d_aw[vyi,vxi]
    # 阴性对照: 血管生成评分 vs 到血管距离 (若配准有意义, 应为负相关)
    ang=np.array(s["angiogenesis"],float)
    r_ang=float(np.corrcoef(ang,dv)[0,1]) if dv.std()>0 else float("nan")
    hyp=np.array(s["hypoxia"],float)
    r_hyp=float(np.corrcoef(hyp,dv)[0,1]) if dv.std()>0 else float("nan")
    rows.append(dict(id=s["id"],label=s["label"],n=len(x),
        out_of_rul_pct=round(100*float((~in_rul).mean()),1),
        in_b3_pct=round(100*float(in_rb3.mean()),1),
        in_airway_lumen_pct=round(100*float(in_aw.mean()),2),
        in_vessel_pct=round(100*float(in_ves.mean()),2),
        median_d_vessel_mm=round(float(np.median(dv)),2),
        median_d_airway_mm=round(float(np.median(da)),2),
        r_angiogenesis_vs_dvessel=round(r_ang,3),
        r_hypoxia_vs_dvessel=round(r_hyp,3)))
    placed[s["id"]]=dict(z=z0,vy=vyi.tolist(),vx=vxi.tolist(),
        d_vessel_mm=[round(float(t),2) for t in dv],
        d_airway_mm=[round(float(t),2) for t in da])
    r=rows[-1]
    print(f"\n{s['label']}")
    print(f"  落在 RUL 外 {r['out_of_rul_pct']}%  落在 B3 供区内 {r['in_b3_pct']}%")
    print(f"  落进气道腔 {r['in_airway_lumen_pct']}%  落进血管腔 {r['in_vessel_pct']}%")
    print(f"  到最近血管中位距 {r['median_d_vessel_mm']} mm, 到最近气道 {r['median_d_airway_mm']} mm")
    print(f"  阴性对照 r(血管生成, 到血管距离) = {r['r_angiogenesis_vs_dvessel']:+.3f}"
          f"   r(缺氧, 到血管距离) = {r['r_hypoxia_vs_dvessel']:+.3f}")

res=dict(
 declared_transform=dict(
   plane="轴位, z={} (B3 供区体素最多的层)".format(z0),
   center_voxel=[round(cy,1),round(cx,1)], rotation_deg=ROT_DEG, scale=SCALE,
   spacing_zyx_mm=sp.tolist()),
 arbitrary_choices=[
   "切片平面(z)由我指定, 不是由数据导出",
   "切片中心取 B3 供区质心, 由我指定",
   "面内旋转设为 0 度, 没有任何依据",
   "哪张切片放在哪一层也由我指定",
   "切片之间的相对位置没有意义, 它们来自不同患者的不同肿瘤"],
 unquantifiable_error=
   "最根本的误差无法量化: 切片上的组织与本例该位置的组织毫无对应关系。"
   "下面的百分比只说明'几何上放得进去吗', 不说明'放对了吗'。",
 negative_control=
   "若配准有真实意义, 血管生成评分应与到最近血管的距离负相关, 缺氧评分应正相关。"
   "实测相关系数见各切片, 接近 0 即表明该配准不携带空间信息。",
 sections=rows)
json.dump(res,open(f"{OUT}/registration.json","w"),ensure_ascii=False,indent=1)
json.dump(placed,open(f"{OUT}/placed_spots.json","w"),separators=(",",":"))
print("\n写出 registration.json 与 placed_spots.json")
