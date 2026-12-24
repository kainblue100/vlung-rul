"""识别 B1/B2/B3。LPS: 前=-y, 右=-x, 上=+z。"""
import numpy as np, json, sys, pickle
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from segment_rb3 import build_tree, subtree_points
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
sk=np.load(W+'/skeleton.npz'); info=json.load(open(W+'/info.json'))
sp=np.array(info['spacing_zyx']); rad=np.load(W+'/airway_radius.npy')
pts=sk['points_vox']; g=dict(points_vox=pts,edges=[tuple(e) for e in sk['edges']],degree=sk['degree'])
segs,root=build_tree(g,rad,sp,info['seed'])
RUL=51
s=segs[RUL]
print(f"右上叶支气管 #{RUL}: D {s['d_med']:.1f}mm L {s['len_mm']:.1f}mm 起 z{s['p0'][0]:.0f} y{s['p0'][1]:.0f} x{s['p0'][2]:.0f} 末 z{s['p1'][0]:.0f} y{s['p1'][1]:.0f} x{s['p1'][2]:.0f}")
print(f"  子段 {len(s['children'])} 个\n")
rows=[]
for c in s['children']:
    cs=segs[c]; st=subtree_points(segs,c,pts,sp)
    ctr=st.mean(axis=0); org=cs['p0']
    rel=ctr-org
    rows.append((c,cs['d_med'],cs['len_mm'],ctr,rel,len(st)))
    print(f"  #{c} D{cs['d_med']:5.1f} L{cs['len_mm']:5.1f} 子树n={len(st):4d} 质心 z{ctr[0]:5.0f} y{ctr[1]:5.0f} x{ctr[2]:5.0f}"
          f" | 相对起点 上{rel[0]:+5.0f} 后{rel[1]:+5.0f} 左{rel[2]:+5.0f}")
print("\n按 LPS 分型 (上=+dz 为 B1 尖段; 后=+dy 为 B2 后段; 前=-dy 为 B3 前段):")
if rows:
    b1=max(rows,key=lambda r:r[4][0])           # 最上
    rest=[r for r in rows if r[0]!=b1[0]]
    if rest:
        b2=max(rest,key=lambda r:r[4][1])       # 最后
        b3=min(rest,key=lambda r:r[4][1])       # 最前
        if b2[0]==b3[0] and len(rest)>1:
            b3=[r for r in rest if r[0]!=b2[0]][0]
        print(f"  B1 尖段  = #{b1[0]}  D{b1[1]:.1f}mm  上{b1[4][0]:+.0f}mm")
        print(f"  B2 后段  = #{b2[0]}  D{b2[1]:.1f}mm  后{b2[4][1]:+.0f}mm")
        print(f"  B3 前段  = #{b3[0]}  D{b3[1]:.1f}mm  前{-b3[4][1]:+.0f}mm   <<< 目标")
        out=dict(RUL=RUL,B1=int(b1[0]),B2=int(b2[0]),B3=int(b3[0]),
                 B3_d_mm=float(b3[1]),B3_len_mm=float(b3[2]),
                 B3_p0=segs[b3[0]]['p0'].tolist(),B3_p1=segs[b3[0]]['p1'].tolist())
        json.dump(out,open(W+'/rb3_ids.json','w'),indent=1)
        print("\n已保存 rb3_ids.json")
pickle.dump(dict(segs=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in x.items()} for x in segs],root=int(root)),
            open(W+'/tree.pkl','wb'))
