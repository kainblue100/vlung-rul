import numpy as np, json, sys
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from segment_rb3 import build_tree, subtree_points
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
sk=np.load(W+'/skeleton.npz'); info=json.load(open(W+'/info.json'))
sp=np.array(info['spacing_zyx']); rad=np.load(W+'/airway_radius.npy')
pts=sk['points_vox']; g=dict(points_vox=pts,edges=[tuple(e) for e in sk['edges']],degree=sk['degree'])
segs,root=build_tree(g,rad,sp,info['seed'])
print(f"树: {len(segs)} 段, 根={root} 直径{segs[root]['d_med']:.1f}mm 长{segs[root]['len_mm']:.1f}mm")
def depth(k):
    d=0
    while segs[k]['parent']>=0: k=segs[k]['parent']; d+=1
    return d
print("\n=== 自根向下前 3 级 ===")
def show(k,ind=0,maxd=3):
    s=segs[k]; c=(s['p0']+s['p1'])/2
    st=subtree_points(segs,k,pts,sp)
    print(f"{'  '*ind}#{k} D{s['d_med']:5.1f} L{s['len_mm']:5.1f} 末端 z{s['p1'][0]:5.0f} y{s['p1'][1]:5.0f} x{s['p1'][2]:5.0f}"
          f" | 子树 n={len(st)} 质心 z{st[:,0].mean():5.0f} y{st[:,1].mean():5.0f} x{st[:,2].mean():5.0f} 子{len(s['children'])}")
    if ind<maxd:
        for ch in sorted(s['children'],key=lambda c:-segs[c]['d_med']): show(ch,ind+1,maxd)
show(root)
json.dump(dict(n_segs=len(segs),root=int(root)),open(W+'/tree_summary.json','w'))
np.save(W+'/tree_parent.npy',np.array([s['parent'] for s in segs]))
import pickle
pickle.dump(dict(segs=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in s.items()} for s in segs],
                 root=int(root)), open(W+'/tree.pkl','wb'))
