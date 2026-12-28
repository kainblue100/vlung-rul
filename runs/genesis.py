# -*- coding: utf-8 -*-
"""腺癌发生: 贴壁(AIS) -> 微浸润(MIA) -> 浸润性腺癌(IAC)。

关键物理(第一版错了, 已更正):
  肺实质充满空气, 氧来自肺泡而非大血管。缺氧不是"离大动脉远", 而是浸润灶
  把肺泡腔填实后产生的扩散距离 -> 氧按"进入实变区的深度"衰减, 极限 100-200 um。
浸润起始建模为克隆事件: 每个贴壁体素每小时以 k_seed 概率获得浸润表型,
  因而首次浸润的时间自然随病灶体积增大而提前。
判据 (WHO/IASLC): AIS 纯贴壁; MIA 任一浸润灶<=5mm; IAC >5mm。
"""
import json, numpy as np
from scipy import ndimage
D='/mnt/storage/bzhang/vlung_rb3/runs/ct2'; OUT='/mnt/storage/bzhang/vlung_rb3/docs/data'
info=json.load(open(f'{D}/info.json')); sp=np.array(info['spacing_zyx'])
dele=json.load(open(f'{OUT}/delivery.json'))
cx,cy,cz=dele['target']['center']; ctr_vox=np.round(np.array([cz,cy,cx])/sp).astype(int)
BOX_MM=32.0; RES=0.4; N=int(BOX_MM/RES)
half=np.round((BOX_MM/2)/sp).astype(int)
sl=tuple(slice(max(0,ctr_vox[i]-half[i]),ctr_vox[i]+half[i]) for i in range(3))
def rs(m):
    m=m[sl].astype(np.float32); return ndimage.zoom(m,[N/s for s in m.shape],order=1)>0.5
rul=rs(np.load(f'{D}/rul_mask.npy')); aw=rs(np.load(f'{D}/airway_mask.npy')); art=rs(np.load(f'{D}/artery_mask.npy'))
paren=rul&~aw&~art
print(f"网格 {N}^3, {RES} mm/体素, 肺实质 {paren.sum():,} 体素 = {100*paren.mean():.1f}%")

VDT_LEP,VDT_INV=811.0,631.0
r_L=np.log(2)/(VDT_LEP*24); r_I=np.log(2)/(VDT_INV*24)
D_L=(1.3/(VDT_LEP*24))**2/(4*r_L)
D_I=(7.0e-5)**2/(4*r_I)
K_SEED=1.1e-8          # /体素/小时, 贴壁获得浸润表型的克隆事件率
LAMBDA_O2=0.15         # mm, 实变区内氧扩散长度 (100-200 um)
NEC_O2=0.12            # 低于此氧水平发生坏死
d_nec=2.0e-4           # /h 坏死率
print(f"r_L={r_L:.3e} D_L={D_L:.3e} | r_I={r_I:.3e} D_I={D_I:.3e} | k_seed={K_SEED:.1e}")
rng=np.random.default_rng(3); NC=5
clone_r=r_I*np.array([0.7,0.9,1.0,1.3,1.7])
clone_w=np.array([.30,.28,.22,.14,.06])          # 克隆出现概率

L=np.zeros((N,N,N),np.float32); I=np.zeros((N,N,N),np.float32)
CL=np.zeros((N,N,N),np.int8)
gg=np.stack(np.meshgrid(*[np.arange(N)]*3,indexing='ij'),-1)*RES
L[(np.linalg.norm(gg-BOX_MM/2,axis=-1)<1.5)&paren]=0.6
def lap(F): return (np.roll(F,1,0)+np.roll(F,-1,0)+np.roll(F,1,1)+np.roll(F,-1,1)+np.roll(F,1,2)+np.roll(F,-1,2)-6*F)/RES**2
def caliper(mask):
    """最大径: 用主轴投影极差的最大值, 不是包围盒对角线"""
    p=np.argwhere(mask)*RES
    if len(p)<2: return 0.0
    p=p-p.mean(0)
    if len(p)>4000: p=p[rng.choice(len(p),4000,replace=False)]
    u,s,vt=np.linalg.svd(p-p.mean(0),full_matrices=False)
    return float(max(np.ptp(p@vt[k]) for k in range(3)))

DT=24.0; DAYS=5000; snap=[0,400,900,1500,2200,3000,3800,4400,5000]
hist=[];snaps={};stages=[]
for s in range(int(DAYS*24/DT)+1):
    day=s*DT/24
    solid=I>0.30
    depth=ndimage.distance_transform_edt(solid,sampling=[RES]*3) if solid.any() else np.zeros_like(I)
    O=np.exp(-depth/LAMBDA_O2).astype(np.float32)           # 实变区外 O=1
    hyp=np.clip((0.35-O)/0.35,0,1)
    # 克隆事件: 贴壁体素获得浸润表型 (缺氧处更易)
    cand=(L>0.15)&(I<0.05)
    if cand.any():
        pr=K_SEED*DT*(1+4*hyp[cand])
        hit=rng.random(int(cand.sum()))<pr
        if hit.any():
            idx=np.argwhere(cand)[hit]
            # 单体素种子低于 Fisher 临界核 sqrt(D/r)=0.77mm, 会扩散殆尽; 播半径 1mm 的球
            rad=int(round(1.0/RES))
            for c in idx[:3]:
                z0,y0,x0=c
                zs=slice(max(0,z0-rad),min(N,z0+rad+1)); ys=slice(max(0,y0-rad),min(N,y0+rad+1)); xs=slice(max(0,x0-rad),min(N,x0+rad+1))
                sub=gg[zs,ys,xs]-gg[z0,y0,x0]
                ball=(np.linalg.norm(sub,axis=-1)<=1.0)&paren[zs,ys,xs]&(I[zs,ys,xs]<0.05)
                if ball.sum()<3: continue
                cl=int(rng.choice(np.arange(1,NC+1),p=clone_w))
                reg=I[zs,ys,xs]; reg[ball]=0.50; I[zs,ys,xs]=reg
                regc=CL[zs,ys,xs]; regc[ball]=cl; CL[zs,ys,xs]=regc
    rI=np.where(CL>0,clone_r[np.clip(CL-1,0,NC-1)],r_I)
    growL=r_L*L*np.clip(1-L-I,0,1)*paren + D_L*lap(L)*paren
    growI=rI*I*np.clip(1-I,0,1)*(0.25+0.75*O)*paren + D_I*lap(I)*paren
    necro=d_nec*I*(O<NEC_O2)
    L=np.clip(L+DT*(growL-0.5*growI),0,1).astype(np.float32)   # 浸润占据原贴壁位置
    I=np.clip(I+DT*(growI-necro),0,1).astype(np.float32)
    CL[(I<0.02)]=0
    if day in snap:
        lm=(L>0.05)&(I<=0.05); im=I>0.05; tot=lm|im
        lab,nl=ndimage.label(im)
        md=0.0
        if nl:
            sz=ndimage.sum(np.ones_like(lab),lab,range(1,nl+1))
            md=caliper(lab==int(np.argmax(sz))+1)
        td=caliper(tot)
        lepv=lm.sum()*RES**3/1000; invv=im.sum()*RES**3/1000
        st="AIS(纯贴壁)" if md==0 else ("MIA(浸润灶<=5mm)" if md<=5.0 else "浸润性腺癌(>5mm)")
        h=dict(day=int(day),lepidic_mL=round(lepv,4),invasive_mL=round(invv,4),
               max_invasive_focus_mm=round(md,2),total_diameter_mm=round(td,2),
               n_invasive_foci=int(nl),lepidic_frac=round(lepv/max(lepv+invv,1e-9),3),stage=st)
        hist.append(h); stages.append(h); snaps[int(day)]=dict(L=L.copy(),I=I.copy(),CL=CL.copy())
        print(f"  第{int(day):5d}天 贴壁{lepv:7.4f}mL 浸润{invv:7.4f}mL 灶数{nl:3d} "
              f"最大浸润灶{md:5.2f}mm 总径{td:5.1f}mm -> {st}")
np.savez_compressed('/mnt/storage/bzhang/vlung_rb3/runs/genesis_snaps.npz',
    **{f'{k}_{f}':snaps[k][f] for k in snaps for f in ('L','I','CL')},paren=paren,
    meta=np.array([N,RES,BOX_MM]))
json.dump(dict(stages=stages,params=dict(VDT_lepidic_days=VDT_LEP,VDT_invasive_days=VDT_INV,
  r_L_per_h=r_L,r_I_per_h=r_I,D_L_mm2_per_h=D_L,D_I_mm2_per_h=D_I,k_seed_per_voxel_h=K_SEED,
  o2_diffusion_mm=LAMBDA_O2,necrosis_o2_threshold=NEC_O2,n_clones=NC,
  clone_r_rel=(clone_r/r_I).tolist(),clone_weight=clone_w.tolist(),grid=N,res_mm=RES,box_mm=BOX_MM),
  criteria=dict(AIS="纯贴壁, 无浸润成分",MIA="以贴壁为主, 任一浸润灶<=5mm",IAC="浸润灶>5mm",
    source="WHO/IASLC: MIA 为 <=3cm 且任一浸润灶 <=5mm"),
  honesty="氧场按进入实变区的深度衰减(扩散极限100-200um), 不是按到大血管的距离; "
          "浸润起始为克隆事件, 速率 k_seed 是标定量, 不是实测"),
  open(f'{OUT}/genesis.json','w'),ensure_ascii=False,indent=1)
print("\n写出 genesis.json / genesis_snaps.npz")
