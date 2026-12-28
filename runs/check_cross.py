# -*- coding: utf-8 -*-
"""气道分支在三维中是否真的互相穿插? (投影上的交叉不算)
做法: 沿每段按 0.5mm 采样点, 建 KD 树找邻近点对, 再排除同段与相邻段, 
     用线段-线段最短距离判定 最短距 < 半径和 即物理重叠。"""
import struct, numpy as np
from scipy.spatial import cKDTree
B='/mnt/storage/bzhang/vlung_rb3/docs/data/rul_tree.bin'
raw=open(B,'rb').read(); n=struct.unpack_from('<II',raw,0)[0]
seg=np.frombuffer(raw,np.float32,n*6,8).reshape(n,6).astype(float)
att=np.frombuffer(raw,np.float32,n*4,8+n*6*4).reshape(n,4).astype(float)
kind=att[:,3].astype(int); dia=att[:,0]
P=seg[:,:3]; Q=seg[:,3:]; L=np.linalg.norm(Q-P,axis=1)
print(f"总段 {n}: 传导 {(kind==0).sum()}, 小叶内 {(kind==2).sum()}, 终末 {(kind==1).sum()}")

def ss_dist(p1,q1,p2,q2):
    d1=q1-p1; d2=q2-p2; r=p1-p2
    a=np.einsum('ij,ij->i',d1,d1); e=np.einsum('ij,ij->i',d2,d2)
    f=np.einsum('ij,ij->i',d2,r);  c=np.einsum('ij,ij->i',d1,r); b=np.einsum('ij,ij->i',d1,d2)
    den=a*e-b*b
    s=np.where(den>1e-12,np.clip((b*f-c*e)/np.where(den>1e-12,den,1),0,1),0.0)
    t=np.clip((b*s+f)/np.where(e>1e-12,e,1),0,1)
    s=np.clip((b*t-c)/np.where(a>1e-12,a,1),0,1)
    return np.linalg.norm((p1+d1*s[:,None])-(p2+d2*t[:,None]),axis=1)

def analyse(sel,name,step=0.5):
    idx=np.where(sel)[0]
    pts=[];owner=[]
    for k in idx:
        m=max(2,int(L[k]/step)+1)
        tt=np.linspace(0,1,m)
        pts.append(P[k]+(Q[k]-P[k])*tt[:,None]); owner.append(np.full(m,k))
    pts=np.vstack(pts); owner=np.concatenate(owner)
    rmax=float(dia[idx].max())
    tr=cKDTree(pts)
    pr=tr.query_pairs(r=rmax, output_type='ndarray')
    if len(pr)==0: print(f"{name}: 采样点 {len(pts):,}, 无邻近点对"); return
    i,j=owner[pr[:,0]],owner[pr[:,1]]
    keep=i!=j
    i,j=i[keep],j[keep]
    if len(i)==0: print(f"{name}: 采样点 {len(pts):,}, 无跨段点对"); return
    pairs=np.unique(np.stack([np.minimum(i,j),np.maximum(i,j)],1),axis=0)
    i,j=pairs[:,0],pairs[:,1]
    shared=(np.linalg.norm(P[i]-P[j],axis=1)<1e-6)|(np.linalg.norm(P[i]-Q[j],axis=1)<1e-6)| \
           (np.linalg.norm(Q[i]-P[j],axis=1)<1e-6)|(np.linalg.norm(Q[i]-Q[j],axis=1)<1e-6)
    i,j=i[~shared],j[~shared]
    print(f"\n{name}: 采样点 {len(pts):,}, 非相邻候选段对 {len(i):,}")
    if len(i)==0: print("  无"); return
    D=ss_dist(P[i],Q[i],P[j],Q[j]); rs=(dia[i]+dia[j])/2
    ov=D<rs
    print(f"  物理重叠 {ov.sum():,} 对 = 占候选 {100*ov.mean():.1f}%, 占总段数 {100*ov.sum()/len(idx):.2f}%")
    if ov.sum():
        pen=(rs-D)[ov]
        print(f"  穿透深度 中位 {np.median(pen):.4f} mm  最大 {pen.max():.3f} mm")
        print(f"  涉及的不同分支 {len(np.unique(np.concatenate([i[ov],j[ov]])))} 条")

analyse(kind==0,"传导气道(1507段)")
analyse(np.ones(n,bool),"全部(19262段)",step=0.8)
