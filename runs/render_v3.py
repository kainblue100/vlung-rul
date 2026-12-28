"""第三版渲染: 补上肺的架构要素。
组织学依据 (Mescher, Junqueira's Basic Histology 呼吸系统章):
 - 肺泡管壁由肺泡开口构成, 每个开口处有平滑肌, H&E 上表现为相邻肺泡间的嗜酸性结节
 - 终末细支气管: 无纤毛的立方或低柱状上皮, 外包 1-2 层平滑肌, 无软骨无腺体
 - 呼吸性细支气管沿肺动脉的分支走行 (动脉伴行气道), 肺静脉在实质中另行走行
 - 动脉:支气管直径比正常约 1.0
渲染为示意性: 几何模型中无细胞, 核与红细胞按密度模拟撒点。
"""
import numpy as np, json, sys, time
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
import alveolar as A
import imageio.v3 as iio
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
d=np.load(W+'/slice_raw.npz')
sept=d['sept']; lum=d['lum']; air=d['air']
PX=float(d['px']); PXUM=PX*1000; N=int(d['n']); FOV=N*PX
origin=d['origin']; e1=d['e1']; e2=d['e2']
tb1=d['near_tb']; tb0=d['near_tb0']
rng=np.random.default_rng(23)
print(f"{FOV:.0f}x{FOV:.0f} mm, {PXUM:.0f} um/px; 视野内终末细支气管 {len(tb1)} 条")

C=dict(air=np.array([252,252,253],np.uint8),
       septum=np.array([228,156,188],np.uint8),
       knob=np.array([206,112,146],np.uint8),      # 肺泡开口平滑肌结节
       nucleus=np.array([78,46,106],np.uint8),
       rbc=np.array([214,74,74],np.uint8),
       epi=np.array([212,136,172],np.uint8),       # 细支气管上皮
       muscle=np.array([188,92,124],np.uint8),     # 平滑肌
       advent=np.array([236,196,214],np.uint8),    # 外膜结缔组织
       art_wall=np.array([198,110,140],np.uint8))
img=np.empty((N,N,3),np.uint8); img[:]=C['air']
img[sept]=C['septum']

# --- 肺泡开口处平滑肌结节: 隔膜中与管腔相邻者 ---
t0=time.time()
lum_d=ndi.binary_dilation(lum,iterations=3)
knob=sept & lum_d
knob=ndi.binary_dilation(knob,iterations=2)&sept
img[knob]=C['knob']
print(f"开口结节 {knob.sum()/1e3:.0f}k px")

# --- 终末细支气管 + 伴行肺动脉 ---
R_TB=A.__dict__.get('TB_R',0.30)        # mm, 终末细支气管半径 (直径 600um, Horsfield)
EPI=0.015; MUS=0.020; ADV=0.015          # mm
jj=np.arange(N); ROWS=max(1,2_000_000//N)
tube=np.zeros((N,N),np.uint8)            # 1 腔 2 上皮 3 肌 4 外膜 5 动脉腔 6 动脉壁
axes=[]; kinds=[]
for p0,p1 in zip(tb0,tb1):
    p0=np.asarray(p0,float); p1=np.asarray(p1,float)
    v=p1-p0; L=np.linalg.norm(v)
    if L<1e-6: continue
    v/=L
    k=max(int(L/0.02),2); t=np.linspace(0,1,k)[:,None]
    axes.append(p0+(p1-p0)*t); kinds.append(np.zeros(k,np.int8))   # 0=气道
    # 伴行动脉: 垂直偏移 (r_tb + r_art + 间距), 动脉:支气管直径比 1.0
    a=np.array([1.,0,0]);  a=np.array([0,1.,0]) if abs(a@v)>0.9 else a
    n1=np.cross(v,a); n1/=np.linalg.norm(n1)
    off=n1*(2*R_TB+0.05)
    axes.append(p0+off+(p1-p0)*t); kinds.append(np.ones(k,np.int8))  # 1=动脉
if axes:
    AX=np.vstack(axes); KD=np.concatenate(kinds); T=cKDTree(AX)
    for i0 in range(0,N,ROWS):
        i1=min(i0+ROWS,N); ii=np.arange(i0,i1)
        Q=(origin+ii[:,None,None]*PX*e1+jj[None,:,None]*PX*e2).reshape(-1,3)
        dd,kk=T.query(Q,workers=-1)
        kind=KD[kk]; r=dd
        seg=np.zeros(len(r),np.uint8)
        air_t=(kind==0)
        seg[air_t&(r<R_TB)]=1
        seg[air_t&(r>=R_TB)&(r<R_TB+EPI)]=2
        seg[air_t&(r>=R_TB+EPI)&(r<R_TB+EPI+MUS)]=3
        seg[air_t&(r>=R_TB+EPI+MUS)&(r<R_TB+EPI+MUS+ADV)]=4
        art=(kind==1)
        seg[art&(r<R_TB)]=5
        seg[art&(r>=R_TB)&(r<R_TB+0.025)]=6
        tube[i0:i1]=seg.reshape(i1-i0,N)
    print(f"管状结构栅格化 {time.time()-t0:.0f}s; 气道腔 {np.mean(tube==1)*100:.2f}% 动脉 {np.mean(tube==5)*100:.2f}%")
    img[tube==1]=C['air']; img[tube==2]=C['epi']; img[tube==3]=C['muscle']
    img[tube==4]=C['advent']; img[tube==5]=C['rbc']; img[tube==6]=C['art_wall']

# --- 核与红细胞 ---
tissue=(sept|knob|(tube==2)|(tube==3)|(tube==4)|(tube==6))
si=np.nonzero(tissue); ns=len(si[0])
area=ns*(PXUM/1000.)**2
k=rng.choice(ns,size=min(int(area*2800),ns),replace=False)
nuc=np.zeros((N,N),bool); nuc[si[0][k],si[1][k]]=True
nuc=ndi.binary_dilation(nuc,iterations=1)&tissue
img[nuc]=C['nucleus']
sr=np.nonzero(sept&~knob); 
k2=rng.choice(len(sr[0]),size=min(int(len(sr[0])*0.045),len(sr[0])),replace=False)
rb=np.zeros((N,N),bool); rb[sr[0][k2],sr[1][k2]]=True
img[rb&~nuc]=C['rbc']
iio.imwrite(W+'/slice_v3_full.png', img[::2,::2])
# 取含细支气管的局部
if axes and (tube==1).any():
    yy,xx=np.nonzero(tube==1); cy,cx=int(yy.mean()),int(xx.mean())
    y0=max(0,min(N-1500,cy-750)); x0=max(0,min(N-1500,cx-750))
else:
    y0=x0=1800
iio.imwrite(W+'/slice_v3_zoom.png', img[y0:y0+1500, x0:x0+1500])
print(f"已保存 slice_v3_full.png, slice_v3_zoom.png (局部起点 {y0},{x0}, 3x3mm)")
