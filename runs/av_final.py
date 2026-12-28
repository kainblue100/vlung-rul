import numpy as np, json, sys, SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from vessel_ct import segment_vessels, vessel_radius
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
img=sitk.ReadImage(W+'/ct.nii.gz'); hu=sitk.GetArrayFromImage(img).astype(np.float32)
info=json.load(open(W+'/info.json')); sp=np.array(info['spacing_zyx']); vox=float(np.prod(sp))/1000
right=np.load(W+'/right_lung.npy'); air=np.load(W+'/airway_mask.npy')
sk=np.load(W+'/skeleton.npz'); tree=cKDTree(sk['points_vox']*sp)
THR=-450
ves,inf=segment_vessels(hu,right,sp,hu_thr=THR,airway_mask=air,min_component_ml=0.2)
rad=vessel_radius(ves,sp)
lab,n=ndi.label(ves,structure=np.ones((3,3,3)))
cnt=np.bincount(lab.ravel())
art=np.zeros(ves.shape,bool); ven=np.zeros(ves.shape,bool); unk=np.zeros(ves.shape,bool)
rows=[]
for i in range(1,n+1):
    if cnt[i]*vox < 0.2: continue
    m=lab==i; idx=np.array(np.nonzero(m)).T; r=rad[m]
    k=max(int(len(r)*0.10),20); sel=np.argsort(r)[::-1][:k]
    d,_=tree.query(idx[sel]*sp, workers=-1); md=float(np.median(d))
    if md<12: art|=m; lbl='A'
    elif md>20: ven|=m; lbl='V'
    else: unk|=m; lbl='?'
    rows.append(dict(comp=int(i),ml=float(cnt[i]*vox),dmax=float(2*r.max()),prox_d=md,label=lbl))
A,V,U=art.sum()*vox, ven.sum()*vox, unk.sum()*vox
print(f"血管总计 {inf['volume_ml']:.1f} mL  (右肺 {inf['volume_ml']/(right.sum()*vox)*100:.1f}%)")
print(f"  动脉 {A:6.1f} mL ({A/(A+V+U)*100:4.1f}%)")
print(f"  静脉 {V:6.1f} mL ({V/(A+V+U)*100:4.1f}%)")
print(f"  不确定 {U:5.1f} mL ({U/(A+V+U)*100:4.1f}%)")
print(f"  [解剖预期: 动静脉容积大致相当]")
np.save(W+'/artery_mask.npy',art); np.save(W+'/vein_mask.npy',ven); np.save(W+'/vessel_unknown.npy',unk)
np.save(W+'/vessel_mask.npy',ves); np.save(W+'/vessel_radius.npy',rad.astype(np.float32))
# --- 右上叶供应区 = B1+B2+B3 ---
terr=np.load(W+'/territory.npy'); tj=json.load(open(W+'/territory.json'))
names=tj['order']   # 排序后的分区名
rul=np.zeros(terr.shape,bool)
for k,nm in enumerate(names, start=1):
    if nm in ('B1','B2','B3'): rul |= (terr==k)
print(f"\n右上叶供应区 {rul.sum()*vox:.0f} mL = 右肺 {rul.sum()*vox/(right.sum()*vox)*100:.1f}%")
print(f"  [教材: 每个支气管肺段约占一侧肺 10-12% -> 三段应为 30-36%]")
np.save(W+'/rul_mask.npy',rul)
# 动脉/静脉在右上叶内的占比
print(f"  右上叶内 动脉 {(art&rul).sum()*vox:.1f} mL, 静脉 {(ven&rul).sum()*vox:.1f} mL")
json.dump(dict(threshold_hu=THR,total_ml=inf['volume_ml'],artery_ml=float(A),vein_ml=float(V),
               unknown_ml=float(U),components=rows,rul_ml=float(rul.sum()*vox),
               rul_frac_right=float(rul.sum()*vox/(right.sum()*vox)),
               criterion="近端最粗10%体素到CT气道中心线中位距离: <12mm 动脉, >20mm 静脉, 之间不确定"),
          open(W+'/av_info.json','w'),indent=1)
print("已保存")
