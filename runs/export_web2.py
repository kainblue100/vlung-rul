"""导出第二版网页资产: 右上叶三段 + 全深度气道树 + 动脉 + 静脉。"""
import numpy as np, json, os, struct, sys
from skimage import measure
import trimesh
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
OUT='/mnt/storage/bzhang/vlung_rb3/docs/data'; os.makedirs(OUT,exist_ok=True)
info=json.load(open(W+'/info.json')); sp=np.array(info['spacing_zyx']); vox=float(np.prod(sp))/1000
terr=json.load(open(W+'/territory.json')); av=json.load(open(W+'/av_info.json'))

def wmesh(name,v,f,color,note,extra=None):
    v=np.ascontiguousarray(v,np.float32); f=np.ascontiguousarray(f,np.uint32)
    with open(f'{OUT}/{name}.bin','wb') as fh:
        fh.write(struct.pack('<II',len(v),len(f))); fh.write(v.tobytes()); fh.write(f.tobytes())
    d=dict(n_verts=int(len(v)),n_faces=int(len(f)),color=color,note=note)
    if extra: d.update(extra)
    json.dump(d,open(f'{OUT}/{name}.json','w'),ensure_ascii=False,indent=1)
    print(f"  {name}: {len(v)} 顶点 {len(f)} 面 {os.path.getsize(f'{OUT}/{name}.bin')/1e6:.2f} MB")

def mk(mask,step=2,tf=60000):
    v,f,_,_=measure.marching_cubes(mask.astype(np.float32),0.5,spacing=tuple(sp),step_size=step)
    m=trimesh.Trimesh(vertices=v,faces=f,process=True)
    m=trimesh.smoothing.filter_taubin(m,iterations=6)
    if len(m.faces)>tf:
        try: m=m.simplify_quadric_decimation(face_count=int(tf))
        except TypeError: m=m.simplify_quadric_decimation(1.0-tf/len(m.faces))
    return np.column_stack([m.vertices[:,2],m.vertices[:,1],m.vertices[:,0]]), m.faces

print("网格:")
tm=np.load(W+'/territory.npy'); names=terr['order']
for nm,col in [('B1',[0.95,0.72,0.30]),('B2',[0.45,0.80,0.55]),('B3',[0.25,0.55,0.95])]:
    k=names.index(nm)+1; m=(tm==k)
    v,f=mk(m,step=3,tf=40000)
    wmesh(f'terr_{nm}',v,f,col,f'{nm} 供应区: 气道 Voronoi 近似, 非实测叶裂',
          dict(volume_ml=terr['regions'][nm]))
for nm,col,fn,note in [('artery',[0.85,0.22,0.22],'artery_mask.npy','肺动脉候选: 近端伴行气道判据'),
                       ('vein',[0.30,0.45,0.85],'vein_mask.npy','肺静脉候选: 近端远离气道判据')]:
    m=np.load(W+'/'+fn)
    v,f=mk(m,step=1,tf=90000)
    wmesh(f'vessel_{nm}',v,f,col,note,
          dict(volume_ml=av['artery_ml'] if nm=='artery' else av['vein_ml'],
               caveat='动静脉分离有偏倚: 动脉 68.8% / 静脉 27.2%, 解剖上应大致相当'))

# 右上叶全深度气道树 (三段合并)
rt=json.load(open(W+'/rul_tree.json'))
br=rt['branches']; TB=rt['terminal_bronchioles']
segs=[]; att=[]
SEGCODE={'B1':1,'B2':2,'B3':3}
for b in br:
    segs.append([b['p0'][2],b['p0'][1],b['p0'][0], b['p1'][2],b['p1'][1],b['p1'][0]])
    att.append([b['d'],b['order'],SEGCODE[b['seg']],0])
for t in TB:
    segs.append([t['p0'][2],t['p0'][1],t['p0'][0], t['p1'][2],t['p1'][1],t['p1'][0]])
    att.append([t['d'],0,SEGCODE[t['seg']],1])      # 第4列 1 = 终末细支气管
segs=np.array(segs,np.float32); att=np.array(att,np.float32)
with open(f'{OUT}/rul_tree.bin','wb') as fh:
    fh.write(struct.pack('<II',len(segs),0))
    fh.write(np.ascontiguousarray(segs).tobytes()); fh.write(np.ascontiguousarray(att).tobytes())
json.dump(dict(n=len(segs),n_conducting=len(br),n_terminal_bronchioles=len(TB),
               summary=rt['summary'],rul_volume_ml=rt['rul_volume_ml'],
               layout="[u32 n][u32 0][f32 n*6 seg][f32 n*4 d,order,segcode,is_tb]",
               note="段支气管->小叶支气管为体积填充生成; 终末细支气管按 Horsfield 9.85/小叶支气管"),
          open(f'{OUT}/rul_tree.json','w'),ensure_ascii=False,indent=1)
print(f"  rul_tree: {len(br)} 传导支 + {len(TB)} 终末细支气管 = {len(segs)} 段")
lm=json.load(open(W+'/lm_recheck.json'))
sm=json.load(open(W+'/slice_metrics.json'))
man=json.load(open(f'{OUT}/manifest.json'))
man.update(dict(rul_ml=terr['rul_ml'],territories=terr['regions'],
                vessel=dict(total=av['total_ml'],artery=av['artery_ml'],vein=av['vein_ml'],
                            unknown=av['unknown_ml'],criterion=av['criterion']),
                tree=dict(n_conducting=len(br),n_tb=len(TB),summary=rt['summary']),
                slice=dict(**sm,**lm)))
json.dump(man,open(f'{OUT}/manifest.json','w'),ensure_ascii=False,indent=1)
print("manifest 已更新")
