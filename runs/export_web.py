"""导出网页三维资产: 沿用 morphgen-lung-3d 的 manifest.json + .bin 格式。
bin 格式: [uint32 n_verts][uint32 n_faces][float32 verts xyz...][uint32 faces...]"""
import numpy as np, json, os, sys, struct
from skimage import measure
import trimesh
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
OUT='/mnt/storage/bzhang/vlung_rb3/docs/data'; os.makedirs(OUT,exist_ok=True)
info=json.load(open(W+'/info.json')); sp=np.array(info['spacing_zyx'])
terr=json.load(open(W+'/territory.json'))

def write_mesh(name, verts, faces, color, note, extra=None):
    v=np.ascontiguousarray(verts,dtype=np.float32)
    f=np.ascontiguousarray(faces,dtype=np.uint32)
    with open(f'{OUT}/{name}.bin','wb') as fh:
        fh.write(struct.pack('<II',len(v),len(f)))
        fh.write(v.tobytes()); fh.write(f.tobytes())
    d=dict(n_verts=int(len(v)),n_faces=int(len(f)),color=color,note=note)
    if extra: d.update(extra)
    json.dump(d,open(f'{OUT}/{name}.json','w'),ensure_ascii=False,indent=1)
    print(f"  {name}: {len(v)} 顶点 {len(f)} 面  {os.path.getsize(f'{OUT}/{name}.bin')/1e6:.1f} MB")

def mesh_from_mask(mask, step=2, target_faces=60000):
    v,f,_,_=measure.marching_cubes(mask.astype(np.float32),0.5,
                                   spacing=tuple(sp),step_size=step)
    m=trimesh.Trimesh(vertices=v,faces=f,process=True)
    m=trimesh.smoothing.filter_taubin(m,iterations=8)
    if len(m.faces)>target_faces:
        # trimesh 新版要求 face_count 关键字; 位置参数会被当成 target_reduction
        try:
            m=m.simplify_quadric_decimation(face_count=int(target_faces))
        except TypeError:
            m=m.simplify_quadric_decimation(1.0-target_faces/len(m.faces))
    # (z,y,x) -> (x,y,z) 供 three.js
    vv=np.column_stack([m.vertices[:,2],m.vertices[:,1],m.vertices[:,0]])
    return vv, m.faces

print("导出网格:")
rb3=np.load(W+'/rb3_mask.npy')
v,f=mesh_from_mask(rb3); write_mesh('rb3_territory',v,f,[0.25,0.55,0.95],
    "RB3 供应区: 气道 Voronoi 近似, 非实测叶裂",
    dict(volume_ml=terr['rb3_ml'],fraction_of_lung=terr['rb3_ml']/info['lung_ml']))
right=np.load(W+'/right_lung.npy')
v,f=mesh_from_mask(right,step=3); write_mesh('right_lung',v,f,[0.85,0.85,0.9],
    "右肺: 阈值+连通域+逐层填洞分割", dict(volume_ml=terr['right_ml']))
air=np.load(W+'/airway_mask.npy')
v,f=mesh_from_mask(air,step=1,target_faces=120000); write_mesh('ct_airway',v,f,[0.95,0.75,0.3],
    f"CT 实测气道腔, 区域生长阈值 {info['airway_threshold']} HU",
    dict(volume_ml=info['airway_ml'],threshold_hu=info['airway_threshold']))

# 生成树 -> 线段
ft=json.load(open(W+'/final_tree.json'))
br=ft['branches']
seg=np.array([[b['p0'][2],b['p0'][1],b['p0'][0], b['p1'][2],b['p1'][1],b['p1'][0]] for b in br],np.float32)
att=np.array([[b['d'],b['order'],b['n_term']] for b in br],np.float32)
with open(f'{OUT}/generated_tree.bin','wb') as fh:
    fh.write(struct.pack('<II',len(br),0))
    fh.write(np.ascontiguousarray(seg).tobytes())
    fh.write(np.ascontiguousarray(att).tobytes())
json.dump(dict(n_branches=len(br),n_terminal=ft['n_terminal'],Rb=ft['Rb'],
               rb3_volume_ml=ft['rb3_volume_ml'],ct_b3_diameter_mm=ft['ct_b3_diameter_mm'],
               layout="[u32 n][u32 0][f32 n*6 seg xyz0 xyz1][f32 n*3 d,order,n_term]",
               note="生成树: 体积填充分支算法 + Horsfield 1968 定径"),
          open(f'{OUT}/generated_tree.json','w'),ensure_ascii=False,indent=1)
print(f"  generated_tree: {len(br)} 条分支")
seeds=np.load(W+'/lobule_seeds.npy')
np.asarray(np.column_stack([seeds[:,2],seeds[:,1],seeds[:,0]]),np.float32).tofile(f'{OUT}/lobule_seeds.bin')
json.dump(dict(n=len(seeds),note="小叶中心种子 (次级肺小叶), 12mm 抖动网格"),
          open(f'{OUT}/lobule_seeds.json','w'),ensure_ascii=False,indent=1)
print(f"  lobule_seeds: {len(seeds)} 点")
json.dump(dict(scan_uid=info['uid'],spacing_zyx=sp.tolist(),lung_ml=info['lung_ml'],
               right_ml=terr['right_ml'],rul_ml=terr['rul_ml'],rb3_ml=terr['rb3_ml'],
               airway_ml=info['airway_ml'],airway_threshold=info['airway_threshold'],
               repeats=ft['repeats']),
          open(f'{OUT}/manifest.json','w'),indent=1)
print("完成")
