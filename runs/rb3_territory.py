"""RB3 供应区 = 右肺中"最近气道骨架点属于 B3 子树"的体素。
边界是气道 Voronoi 近似, 【不是实测叶裂】, 使用时必须如实标注。"""
import numpy as np, json, sys, time
from scipy.spatial import cKDTree
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from segment_rb3 import build_tree, subtree_points
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
sk=np.load(W+'/skeleton.npz'); info=json.load(open(W+'/info.json'))
sp=np.array(info['spacing_zyx']); rad=np.load(W+'/airway_radius.npy')
pts=sk['points_vox']; g=dict(points_vox=pts,edges=[tuple(e) for e in sk['edges']],degree=sk['degree'])
segs,root=build_tree(g,rad,sp,info['seed'])
RIGHT_MAIN=52; RUL=51; B1,B2,B3=62,60,56
right=np.load(W+'/right_lung.npy')
vox=float(np.prod(sp))/1000
print(f"右肺 {right.sum()*vox:.0f} mL")
# 右侧所有段的骨架点与其所属"顶层分区"
def subtree_ids(k):
    out,st=[],[k]
    while st:
        i=st.pop(); out.append(i); st.extend(segs[i]['children'])
    return out
regions={}
regions['B1']=subtree_ids(B1); regions['B2']=subtree_ids(B2); regions['B3']=subtree_ids(B3)
# 右侧其余(中叶+下叶等)
allright=set(subtree_ids(RIGHT_MAIN))
used=set(sum(regions.values(),[]))|{RUL,61}
regions['OTHER_RIGHT']=[i for i in allright if i not in used]
P=[];Lb=[]
for name,ids in regions.items():
    for i in ids:
        q=pts[segs[i]['path']]*sp
        P.append(q); Lb += [name]*len(q)
P=np.vstack(P); Lb=np.array(Lb)
print("各分区骨架点数:", {k:int((Lb==k).sum()) for k in regions})
idx=np.array(np.nonzero(right)).T
t0=time.time(); tree=cKDTree(P); d,j=tree.query(idx*sp, workers=-1)
print(f"KD 查询 {len(idx)} 体素 {time.time()-t0:.0f}s")
lab=Lb[j]
res={}
for k in regions:
    v=float((lab==k).sum())*vox; res[k]=v
    print(f"  {k:12s} {v:7.1f} mL  ({v/(right.sum()*vox)*100:4.1f}% 右肺)")
rul=res['B1']+res['B2']+res['B3']
print(f"\n右上叶(B1+B2+B3) {rul:.0f} mL = 右肺 {rul/(right.sum()*vox)*100:.1f}%, 全肺 {rul/info['lung_ml']*100:.1f}%")
print(f"  [先验假设: 右上叶占全肺 20%]")
print(f"RB3 = {res['B3']:.0f} mL = 全肺 {res['B3']/info['lung_ml']*100:.1f}%")
print(f"  [先验假设: B3 占全肺 6.7% (RUL 20% x 1/3)]")
mask=np.zeros(right.shape,np.uint8)
mask[idx[:,0],idx[:,1],idx[:,2]]=np.searchsorted(np.array(sorted(regions)),lab)+1
np.save(W+'/territory.npy',mask)
b3=np.zeros(right.shape,bool); b3[idx[:,0],idx[:,1],idx[:,2]]=(lab=='B3'); np.save(W+'/rb3_mask.npy',b3)
json.dump(dict(regions=res,right_ml=float(right.sum()*vox),rul_ml=float(rul),
               rb3_ml=float(res['B3']),order=sorted(regions),
               note="territory = airway Voronoi approximation, NOT measured fissures"),
          open(W+'/territory.json','w'),indent=1)
print("\n已保存 rb3_mask.npy")
