"""右上叶传导气道树: 段支气管 -> 小叶支气管 -> 终末细支气管。
教材(Mescher, Junqueira's Basic Histology 呼吸系统章):
  - 细支气管直径 <=1mm, 约第 10 级之后出现, 无软骨无腺体
  - 每个细支气管进入一个肺小叶, 分出 5-7 个终末细支气管
Horsfield & Cumming 1968: 小叶内 2-7 级分支; 全肺终末细支气管 27992 条
"""
import numpy as np, json, sys, pickle
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
import morphometry as M
from airway_tree import grow, horsfield_order, assign_diameters, default_asymmetry
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
info=json.load(open(W+'/info.json')); sp=np.array(info['spacing_zyx']); vox=float(np.prod(sp))/1000
ids=json.load(open(W+'/rb3_ids.json'))
import pickle as pk
tr=pk.load(open(W+'/tree.pkl','rb')); segs=tr['segs']
rul=np.load(W+'/rul_mask.npy')
VOL=float(rul.sum()*vox)
print(f"右上叶供应区 {VOL:.0f} mL (全肺 {VOL/info['lung_ml']*100:.1f}%)")
print(f"Horsfield 推算: 小叶支气管 {2843*VOL/info['lung_ml']:.0f} 条, 终末细支气管 {27992*VOL/info['lung_ml']:.0f} 条")

# 三个段分别生长, 起点取 CT 实测各段支气管末端
SEGIDS={'B1':62,'B2':60,'B3':56}
terr=np.load(W+'/territory.npy'); names=json.load(open(W+'/territory.json'))['order']
rng=np.random.default_rng(2026)
all_br=[]; summary={}
for name,sid in SEGIDS.items():
    k=names.index(name)+1
    m=(terr==k)
    v=float(m.sum()*vox)
    s=segs[sid]
    p0=np.array(s['p0']); p1=np.array(s['p1']); d0=(p1-p0)/np.linalg.norm(p1-p0)
    idx=np.array(np.nonzero(m)).T.astype(float)*sp; lo,hi=idx.min(0),idx.max(0)
    S=12.0
    g=np.mgrid[lo[0]:hi[0]:S, lo[1]:hi[1]:S, lo[2]:hi[2]:S].reshape(3,-1).T
    g=g+rng.uniform(-S*.25,S*.25,g.shape); gi=np.round(g/sp).astype(int)
    ok=((gi>=0).all(1)&(gi[:,0]<m.shape[0])&(gi[:,1]<m.shape[1])&(gi[:,2]<m.shape[2]))
    gi=gi[ok]; g=g[ok]; seeds=g[m[gi[:,0],gi[:,1],gi[:,2]]]
    br=grow(seeds,p1,d0,asymmetry=default_asymmetry,rng=rng)
    horsfield_order(br); assign_diameters(br,M)
    nt=sum(b['is_terminal'] for b in br)
    stem=[b for b in br if b['parent']==-1][0]
    summary[name]=dict(volume_ml=v,n_branches=len(br),n_lobular=int(nt),
                       stem_d=float(stem['diameter_mm']),stem_order=int(stem['order']),
                       ct_seg_d=float(s['d_med']))
    print(f"  {name}: {v:6.1f} mL  小叶支气管 {nt:4d} 条 (Horsfield 推算 {2843*v/info['lung_ml']:.0f})  "
          f"树干 {stem['diameter_mm']:.2f}mm (CT实测段支气管 {s['d_med']:.1f}mm)")
    for b in br: b['seg']=name
    all_br.append(br)

# --- 终末细支气管: 每个小叶支气管末端分出 5-7 个 (教材) ---
TB=[]
for br in all_br:
    for b in br:
        if not b['is_terminal']: continue
        # 教材说每个细支气管分出 5-7 个终末细支气管;
        # 但 Horsfield 实测全肺 27992 终末细支气管 / 2843 小叶支气管 = 9.85 个,
        # 且"小叶内 2-7 级分支"折合 2^3.3 = 9.85, 自洽。
        # 两来源差 1.7 倍, 本项目采用 Horsfield 实测值 (均值 9.85), 并记录差异。
        n=int(rng.integers(8,13))          # 均值 10, 贴合 Horsfield 9.85
        base=b['p1']; dirv=b['p1']-b['p0']; dirv=dirv/max(np.linalg.norm(dirv),1e-9)
        # 在小叶内以基点为中心散开; 小叶等效半径由小叶体积推算
        lob_v=VOL*1000/ max(sum(s['n_lobular'] for s in summary.values()),1)   # mm3
        R=(lob_v*3/(4*np.pi))**(1/3)
        for k in range(n):
            u=rng.normal(size=3); u/=np.linalg.norm(u)
            u=0.5*dirv+0.5*u; u/=np.linalg.norm(u)
            TB.append(dict(seg=b['seg'],p0=base.tolist(),
                           p1=(base+u*R*0.6).tolist(),
                           d=M.TERMINAL_BRONCHIOLE['diameter_mm']))
print(f"\n终末细支气管 {len(TB)} 条 (Horsfield 推算 {27992*VOL/info['lung_ml']:.0f})")
print(f"  每个终末细支气管对应一个腺泡 -> 腺泡数 {len(TB)}")
print(f"  按体积估算腺泡数 {VOL*1000/M.ACINUS['volume_mm3_mean']:.0f} (体积/187mm3)")
flat=[dict(seg=b['seg'],parent=b['parent'],p0=b['p0'].tolist(),p1=b['p1'].tolist(),
           d=float(b['diameter_mm']),L=float(b['length_mm']),order=int(b['order']),
           n_term=int(b['n_terminals']),term=bool(b['is_terminal'])) for br in all_br for b in br]
json.dump(dict(rul_volume_ml=VOL,summary=summary,n_conducting=len(flat),
               n_terminal_bronchioles=len(TB),branches=flat,terminal_bronchioles=TB),
          open(W+'/rul_tree.json','w'))
print("已保存 rul_tree.json")
