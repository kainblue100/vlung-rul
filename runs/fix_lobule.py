# -*- coding: utf-8 -*-
"""修正终末细支气管的放射状(蒲公英)伪影。

原实现: 每个小叶支气管末端的 ~10 条终末细支气管共用同一起点, 方向随机发散
        -> 渲染出星爆/蒲公英, 解剖上不存在。
改为:   小叶内按二分方式继续分支 (Horsfield: 小叶内 2-7 级分支, 2^3.3=9.85),
        终末细支气管位于这棵小叶内亚树的末梢。
"""
import json, numpy as np, struct, sys
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
import morphometry as M
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'; OUT='/mnt/storage/bzhang/vlung_rb3/docs/data'
rt=json.load(open(W+'/rul_tree.json')); info=json.load(open(W+'/info.json'))
br=rt['branches']; VOL=rt['rul_volume_ml']
rng=np.random.default_rng(11)

n_lob=sum(1 for b in br if b['term'])
lob_v=VOL*1000/max(n_lob,1)                      # mm3 每小叶
R=(lob_v*3/(4*np.pi))**(1/3)                     # 小叶等效半径 mm
print(f"小叶支气管 {n_lob} 条, 每小叶 {lob_v:.1f} mm3, 等效半径 {R:.2f} mm")
ANG=np.deg2rad(35.0)                              # 分叉半角, 与传导气道一致

def rot(v,axis,a):
    axis=axis/np.linalg.norm(axis); c,s=np.cos(a),np.sin(a)
    return v*c+np.cross(axis,v)*s+axis*np.dot(axis,v)*(1-c)

SEG=[]   # (p0,p1,d,is_tb)  is_tb: 1=终末细支气管, 2=小叶内传导段
D_TB=M.TERMINAL_BRONCHIOLE['diameter_mm']
n_tb=0
for b in br:
    if not b['term']: continue
    p0=np.array(b['p1'],float); d0=p0-np.array(b['p0'],float)
    nl=np.linalg.norm(d0); d0=d0/max(nl,1e-9)
    target=int(rng.integers(8,13))                # 目标末梢数, 均值 10
    gen=int(np.ceil(np.log2(target)))             # 约 3-4 级
    # 逐级二分
    nodes=[(p0,d0,0,R*0.55)]                      # (起点, 方向, 代数, 剩余长度预算)
    tips=[]
    while nodes:
        p,dv,g,L=nodes.pop()
        if g>=gen or L<0.05:
            tips.append((p,dv,L)); continue
        seglen=L*0.45
        p1=p+dv*seglen
        SEG.append((p,p1,D_TB*1.35,2))            # 小叶内传导段, 略粗
        ax=rng.normal(size=3); ax-=ax*np.dot(ax,dv)/max(np.dot(dv,dv),1e-9)
        if np.linalg.norm(ax)<1e-6: ax=np.array([1.,0,0])
        ax/=np.linalg.norm(ax)
        for sgn in (+1,-1):
            dn=rot(dv,ax,sgn*ANG*(0.8+0.4*rng.random()))
            dn/=np.linalg.norm(dn)
            nodes.append((p1,dn,g+1,L-seglen))
    for p,dv,L in tips[:target]:
        SEG.append((p,p+dv*max(L,0.08),D_TB,1)); n_tb+=1
print(f"终末细支气管 {n_tb} 条 (原 7593, Horsfield 推算 {27992*VOL/info['lung_ml']:.0f})")
print(f"小叶内传导段 {sum(1 for s in SEG if s[3]==2)} 条")

# 重写 rul_tree.bin: 传导支 + 小叶内亚树
SEGCODE={'B1':1,'B2':2,'B3':3}
segs=[];att=[]
for b in br:
    segs.append([b['p0'][2],b['p0'][1],b['p0'][0],b['p1'][2],b['p1'][1],b['p1'][0]])
    att.append([b['d'],b['order'],SEGCODE[b['seg']],0])
for p0,p1,d,k in SEG:
    segs.append([p0[2],p0[1],p0[0],p1[2],p1[1],p1[0]])
    att.append([d,0,0,k])
segs=np.array(segs,np.float32);att=np.array(att,np.float32)
with open(f'{OUT}/rul_tree.bin','wb') as fh:
    fh.write(struct.pack('<II',len(segs),0))
    fh.write(np.ascontiguousarray(segs).tobytes());fh.write(np.ascontiguousarray(att).tobytes())
j=json.load(open(f'{OUT}/rul_tree.json'))
j.update(n=len(segs),n_conducting=len(br),n_terminal_bronchioles=n_tb,
   n_intralobular=sum(1 for s in SEG if s[3]==2),
   layout="[u32 n][u32 0][f32 n*6 seg][f32 n*4 d,order,segcode,kind] kind:0=传导 1=终末细支气管 2=小叶内",
   fix="修正放射状(蒲公英)伪影: 小叶内改为二分亚树, 终末细支气管位于末梢")
json.dump(j,open(f'{OUT}/rul_tree.json','w'),ensure_ascii=False,indent=1)
print(f"rul_tree.bin 重写: {len(segs)} 段 ({len(br)} 传导 + {len(SEG)} 小叶内)")

# 自检: 末梢是否还集中在同一点
from collections import Counter
tips=np.array([s[0] for s in SEG if s[3]==1])
if len(tips):
    # 每个小叶内末梢起点的离散度
    print(f"终末细支气管起点唯一值 {len(np.unique(np.round(tips,3),axis=0))} / {len(tips)}"
          f"  (修正前应 ~= 小叶支气管数 {n_lob}, 修正后应远大于它)")
