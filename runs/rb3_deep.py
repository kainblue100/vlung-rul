import numpy as np, json, sys
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from segment_rb3 import build_tree, subtree_points
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
sk=np.load(W+'/skeleton.npz'); info=json.load(open(W+'/info.json'))
sp=np.array(info['spacing_zyx']); rad=np.load(W+'/airway_radius.npy')
pts=sk['points_vox']; g=dict(points_vox=pts,edges=[tuple(e) for e in sk['edges']],degree=sk['degree'])
segs,root=build_tree(g,rad,sp,info['seed'])
def show(k,ind=0,maxd=6):
    s=segs[k]; st=subtree_points(segs,k,pts,sp)
    rel=st.mean(axis=0)-s['p0']
    print(f"{'  '*ind}#{k} D{s['d_med']:4.1f} L{s['len_mm']:5.1f} n={len(st):4d} "
          f"质心相对起点: 上{rel[0]:+5.0f} 后{rel[1]:+5.0f} 左{rel[2]:+5.0f}  子{len(s['children'])}")
    if ind<maxd:
        for c in sorted(s['children'],key=lambda c:-segs[c]['d_med']): show(c,ind+1,maxd)
print("=== 右上叶支气管 #51 子树 ===")
show(51)
print("\n=== 右主支气管 #52 全子树深度统计 ===")
def depth_of(k):
    d=0
    while segs[k]['parent']>=0: k=segs[k]['parent']; d+=1
    return d
sub=[]
stack=[52]
while stack:
    i=stack.pop(); sub.append(i); stack.extend(segs[i]['children'])
print(f"右侧分支段 {len(sub)} 条, 最大深度 {max(depth_of(i) for i in sub)}")
import collections
dd=collections.Counter(depth_of(i) for i in sub)
print("逐级段数:", dict(sorted(dd.items())))
print(f"直径范围 {min(segs[i]['d_med'] for i in sub):.1f} - {max(segs[i]['d_med'] for i in sub):.1f} mm")
