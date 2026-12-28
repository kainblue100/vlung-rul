# -*- coding: utf-8 -*-
"""生成一条递送路径(段支气管->终末细支气管)和目标处的腺泡微观几何, 供动画使用。"""
import json, sys, numpy as np
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
import morphometry as M, alveolar as A
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'; OUT='/mnt/storage/bzhang/vlung_rb3/docs/data'
rt=json.load(open(W+'/rul_tree.json')); br=rt['branches']
rng=np.random.default_rng(5)

# --- 在 B3(前段) 里挑一条小叶支气管作为靶点 ---
idx=[i for i,b in enumerate(br) if b['seg']=='B3']
term=[i for i in idx if br[i]['term']]
tgt=int(rng.choice(term))
print(f"靶点: 第 {tgt} 条小叶支气管 (B3), 直径 {br[tgt]['d']:.3f} mm")

# --- 回溯到树干 ---
path=[]; i=tgt
while i!=-1 and len(path)<60:
    path.append(i); i=br[i]['parent']
path=path[::-1]
print(f"路径 {len(path)} 段, 从 order {br[path[0]]['order']} 到 order {br[path[-1]]['order']}")

pts=[br[path[0]]['p0']]+[br[i]['p1'] for i in path]
pts=np.array(pts,float)                                  # z,y,x mm
dia=[br[path[0]]['d']]+[br[i]['d'] for i in path]
seglen=np.linalg.norm(np.diff(pts,axis=0),axis=1)
print(f"路径总长 {seglen.sum():.1f} mm, 直径 {dia[0]:.2f} -> {dia[-1]:.3f} mm")

# --- 目标处腺泡微观几何 (以靶点末端为中心的小片) ---
ctr=np.array(br[tgt]['p1'],float)
PATCH=2.0                                                 # mm 立方
print(f"\n腺泡微观片 {PATCH}x{PATCH}x{PATCH} mm, 中心 z{ctr[0]:.0f} y{ctr[1]:.0f} x{ctr[2]:.0f}")
D_UM=A.ALVEOLAR_DIAMETER_UM; V_UM3=A.ALVEOLAR_VOLUME_UM3
n_alv=int((PATCH*1000)**3/V_UM3)
print(f"肺泡直径 {D_UM:.0f} um, 体积 {V_UM3/1e6:.1f}e6 um3 -> 片内约 {n_alv} 个肺泡")
# 抖动立方堆积
k=int(round(n_alv**(1/3)))
g=np.linspace(-PATCH/2,PATCH/2,k)
P=np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3)
P+=rng.normal(0,PATCH/k*0.22,P.shape)
r=D_UM/2/1000*np.ones(len(P))
print(f"实际生成 {len(P)} 个肺泡中心")

# --- 肿瘤细胞与免疫细胞: 数量由真实空间组学模块评分驱动 ---
spa=json.load(open(f'{OUT}/spatial_luad.json'))
s=spa['sections'][0]
myel=np.array(s['myeloid'],float); epi=np.array(s['epithelial'],float)
hyp=np.array(s['hypoxia'],float)
# 把 spot 评分映射到 0-1
def nz(v): 
    lo,hi=np.percentile(v,[5,95]); return np.clip((v-lo)/max(hi-lo,1e-9),0,1)
f_my=float(nz(myel).mean()); f_ep=float(nz(epi).mean()); f_hy=float(nz(hyp).mean())
print(f"\n由 {s['label']} 驱动: 髓系占比因子 {f_my:.2f}, 上皮 {f_ep:.2f}, 缺氧 {f_hy:.2f}")
N_TUM=int(600*f_ep); N_IMM=int(600*f_my)
tum=rng.normal(0,PATCH*0.18,(N_TUM,3))                    # 病灶核心聚集
imm=rng.normal(0,PATCH*0.30,(N_IMM,3))                    # 免疫细胞更外围
tum=tum[np.abs(tum).max(1)<PATCH/2]; imm=imm[np.abs(imm).max(1)<PATCH/2]
print(f"肿瘤细胞 {len(tum)} 个, 免疫(髓系)细胞 {len(imm)} 个")

out=dict(
 path=dict(pts=[[float(p[2]),float(p[1]),float(p[0])] for p in pts],   # x,y,z 供查看器
           d_mm=[float(x) for x in dia], total_len_mm=float(seglen.sum()),
           orders=[int(br[i]['order']) for i in path],
           note="段支气管->小叶支气管的真实树内路径, 由 CT 分割与体积填充生成树回溯得到"),
 target=dict(center=[float(ctr[2]),float(ctr[1]),float(ctr[0])], seg='B3',
             d_mm=float(br[tgt]['d'])),
 patch=dict(size_mm=PATCH,
   alveoli=[[round(float(p[0]),4),round(float(p[1]),4),round(float(p[2]),4)] for p in P],
   r_mm=round(float(r[0]),4),
   tumor=[[round(float(p[0]),4),round(float(p[1]),4),round(float(p[2]),4)] for p in tum],
   immune=[[round(float(p[0]),4),round(float(p[1]),4),round(float(p[2]),4)] for p in imm],
   driven_by=dict(section=s['label'],myeloid_factor=round(f_my,3),
                  epithelial_factor=round(f_ep,3),hypoxia_factor=round(f_hy,3),
                  note="细胞数量由该切片的模块评分换算, 位置是构造的, 不是实测坐标")),
 honesty="路径与肺泡几何来自本例重建; 细胞的数量由他人样本的空间组学驱动, 位置为构造。")
json.dump(out,open(f'{OUT}/delivery.json','w'),ensure_ascii=False,separators=(',',':'))
import os; print(f"\n写出 delivery.json {os.path.getsize(OUT+'/delivery.json')/1024:.0f} KB")
