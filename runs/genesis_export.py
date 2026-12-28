# -*- coding: utf-8 -*-
"""精化分期标签 + 自检 + 导出体数据图集供着色器使用。"""
import json, numpy as np, os
from PIL import Image
OUT='/mnt/storage/bzhang/vlung_rb3/docs/data'
z=np.load('/mnt/storage/bzhang/vlung_rb3/runs/genesis_snaps.npz')
N,RES,BOX=int(z['meta'][0]),float(z['meta'][1]),float(z['meta'][2])
g=json.load(open(f'{OUT}/genesis.json'))
days=sorted({int(k.split('_')[0]) for k in z.files if '_' in k and k.split('_')[0].isdigit()})
print("快照天数:",days)

def label(h):
    md=h['max_invasive_focus_mm']; lf=h['lepidic_frac']; td=h['total_diameter_mm']
    if md==0: return "AIS 原位腺癌(纯贴壁)"
    if td>30: return "浸润性腺癌(总径>3cm, 超出MIA尺寸限)"
    if md<=5.0: return "MIA 微浸润腺癌(浸润灶<=5mm)"
    return "贴壁为主型浸润性腺癌" if lf>=0.5 else "浸润性腺癌"
for h in g['stages']: h['stage']=label(h)
# 自检: 贴壁期体积倍增时间
st=g['stages']; v0,v1=st[0]['lepidic_mL'],st[-1]['lepidic_mL']; T=st[-1]['day']-st[0]['day']
vdt=T*np.log(2)/np.log(v1/v0)
lit=g['params']['VDT_lepidic_days']
print(f"\n自检 贴壁期体积倍增时间: 模拟 {vdt:.0f} 天 vs 文献输入 {lit:.0f} 天  偏差 {100*(vdt-lit)/lit:+.1f}%")
# 首次浸润与跨 5mm 的时间
first=next((h['day'] for h in st if h['max_invasive_focus_mm']>0),None)
cross=next((h['day'] for h in st if h['max_invasive_focus_mm']>5.0),None)
print(f"首次出现浸润灶 第 {first} 天 ({first/365:.1f} 年); 浸润灶跨过 5mm 第 {cross} 天 ({cross/365:.1f} 年)")
g['self_check']=dict(simulated_lepidic_VDT_days=round(float(vdt),1),literature_VDT_days=lit,
  deviation_pct=round(float(100*(vdt-lit)/lit),1),
  first_invasion_day=first,cross_5mm_day=cross,
  note="倍增时间由模拟输出反算, 与作为输入的文献值比较; 二者相符说明数值积分没有偏离设定的生长率")
for h in st: print(f"  第{h['day']:5d}天 {h['stage']:26s} 浸润灶{h['max_invasive_focus_mm']:5.2f}mm 贴壁占比{h['lepidic_frac']:.2f}")

# 导出图集: 每个快照一张 PNG (80层, 10x8 排布 -> 800x640), R=贴壁 G=浸润 B=克隆号
cols,rows=10,8
for d in days:
    L=z[f'{d}_L']; I=z[f'{d}_I']; CL=z[f'{d}_CL']
    a=np.zeros((rows*N,cols*N,4),np.uint8)
    for k in range(N):
        r,c=divmod(k,cols)
        a[r*N:(r+1)*N, c*N:(c+1)*N, 0]=(np.clip(L[k],0,1)*255).astype(np.uint8)
        a[r*N:(r+1)*N, c*N:(c+1)*N, 1]=(np.clip(I[k],0,1)*255).astype(np.uint8)
        a[r*N:(r+1)*N, c*N:(c+1)*N, 2]=(CL[k].astype(np.uint8)*40)
        a[r*N:(r+1)*N, c*N:(c+1)*N, 3]=255
    Image.fromarray(a).save(f'{OUT}/genesis_{d}.png',optimize=True)
tot=sum(os.path.getsize(f'{OUT}/genesis_{d}.png') for d in days)
print(f"\n导出 {len(days)} 张体数据图集, 合计 {tot/1024:.0f} KB (每张 {cols*N}x{rows*N})")
g['volumes']=dict(grid=N,res_mm=RES,box_mm=BOX,cols=cols,rows=rows,days=days,
  channels="R=贴壁密度 G=浸润密度 B=亚克隆号x40",
  center_mm=json.load(open(f'{OUT}/delivery.json'))['target']['center'])
json.dump(g,open(f'{OUT}/genesis.json','w'),ensure_ascii=False,indent=1)
print("genesis.json 已更新")
