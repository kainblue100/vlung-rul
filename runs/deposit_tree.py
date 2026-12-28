# -*- coding: utf-8 -*-
"""在重建的右上叶气道树上逐级计算吸入气溶胶沉积。"""
import sys, struct, json, numpy as np
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from deposition import eta_total

BIN='/mnt/storage/bzhang/vlung_rb3/docs/data/rul_tree.bin'
raw=open(BIN,'rb').read()
n,_=struct.unpack_from('<II',raw,0)
off=8
seg=np.frombuffer(raw,np.float32,n*6,off).reshape(n,6); off+=n*6*4
att=np.frombuffer(raw,np.float32,n*4,off).reshape(n,4)
d_mm=att[:,0]; order=att[:,1].astype(int); is_tb=att[:,3].astype(bool)
L_mm=np.linalg.norm(seg[:,3:]-seg[:,:3],axis=1)
print(f"树: {n} 段 ({(~is_tb).sum()} 传导 + {is_tb.sum()} 终末细支气管)")
print(f"直径 {d_mm.min():.3f}-{d_mm.max():.2f} mm, 长度 {L_mm.min():.2f}-{L_mm.max():.1f} mm")

# 右上叶通气份额: 按体积占全肺比例
man=json.load(open('/mnt/storage/bzhang/vlung_rb3/docs/data/manifest.json'))
rul_ml=man.get('rul_ml',1286.0); lung_ml=4571.0
share=rul_ml/lung_ml
# 吸气峰流速 30 L/min 全肺 -> 右上叶份额
Q_TOTAL=0.5e-3   # m3/s (30 L/min), 文献典型平静至中等吸气
Q_RUL=Q_TOTAL*share
print(f"右上叶 {rul_ml:.0f} mL = 全肺 {share*100:.1f}%, 分得流量 {Q_RUL*1e6:.0f} mL/s")

# Horsfield 级数自上而下遍历 (order 大=近端)。终末细支气管 order=0, 归为最远端
ord_eff=np.where(is_tb, 0, order)
levels=sorted(set(ord_eff.tolist()), reverse=True)
rows=[]
for dp in [1.0,3.0,5.0]:
    remaining=1.0; per=[]
    for lv in levels:
        m=ord_eff==lv
        A=np.sum(np.pi*(d_mm[m]*1e-3/2)**2)          # 该级总横截面积 m2
        if A<=0: continue
        U=Q_RUL/A
        dbar=float(np.average(d_mm[m],weights=np.pi*(d_mm[m]/2)**2))
        Lbar=float(np.average(L_mm[m],weights=np.pi*(d_mm[m]/2)**2))
        e,_c=eta_total(dp,dbar,Lbar,U)
        dep=remaining*e; remaining-=dep
        per.append(dict(order=int(lv),n=int(m.sum()),d_mm=round(dbar,3),L_mm=round(Lbar,2),
                        U_ms=round(float(U),3),eta=round(float(e),5),deposited=round(float(dep),5)))
    tot=1-remaining
    rows.append(dict(mmad_um=dp,total_deposited=round(tot,4),reaching_alveoli=round(remaining,4),per_order=per))
    print(f"\n### MMAD {dp} um: 树内总沉积 {tot*100:.1f}%, 到达肺泡 {remaining*100:.1f}%")
    top=sorted(per,key=lambda r:-r['deposited'])[:5]
    for r in top:
        tag='终末细支气管' if r['order']==0 else f"order {r['order']}"
        print(f"    {tag:14s} n={r['n']:5d} D={r['d_mm']:6.3f}mm U={r['U_ms']:6.3f}m/s  沉积={r['deposited']*100:5.2f}%")
json.dump(dict(Q_rul_m3s=Q_RUL,rul_share=share,results=rows),
          open('/mnt/storage/bzhang/vlung_rb3/docs/data/deposition.json','w'),ensure_ascii=False,indent=1)
print("\n写出 docs/data/deposition.json")
