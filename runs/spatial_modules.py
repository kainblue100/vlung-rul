# -*- coding: utf-8 -*-
"""在服务器上计算 LUAD 空间转录组的分子模块评分。
数据: GEO GSE343118 (10x Visium FFPE, 人肺腺癌原发灶与淋巴结转移)
模块基因集为 Hallmark 核心成员 + 经典标记, 逐个列出, 不做隐藏选择。
"""
import os, json, glob, tarfile, warnings, numpy as np, pandas as pd, scanpy as sc
warnings.filterwarnings("ignore"); sc.settings.verbosity=0
D="/mnt/storage/bzhang/vlung_rb3/data/luad_spatial"
OUT="/mnt/storage/bzhang/vlung_rb3/docs/data"

MOD={
"hypoxia":["VEGFA","CA9","SLC2A1","NDRG1","ADM","HK2","PGK1","LDHA","ALDOA","ENO1","P4HA1","PDK1","BNIP3","HIF1A"],
"proliferation":["MKI67","TOP2A","CCNB1","PCNA","BIRC5","AURKA","CDK1","TYMS","RRM2","UBE2C","TPX2","ASPM"],
"emt":["VIM","SNAI1","SNAI2","ZEB1","ZEB2","TWIST1","CDH2","FN1","SPARC","COL1A1","COL1A2","TGFB1","MMP2","TAGLN"],
"angiogenesis":["PECAM1","VWF","KDR","CDH5","ESM1","ANGPT2","TEK","FLT1","CLDN5","RAMP2","EGFL7"],
"myeloid":["CD68","C1QA","C1QB","C1QC","LYZ","ITGAX","MRC1","MARCO","CD14","FCGR3A","AIF1","TYROBP","FCER1G"]}
MALIG=["EPCAM","KRT8","KRT18","KRT19","NAPSA","SFTPC","SFTPB","NKX2-1","MUC1","CEACAM6"]
LABEL={"GSM9946386":"LUAD-SMC-103 原发浸润灶","GSM10192475":"LUAD-UHC-24 原发浸润灶",
       "GSM9946387":"LUAD-LN1 淋巴结转移"}

def load_positions(gsm_prefix):
    tg=glob.glob(f"{D}/{gsm_prefix}*_spatial.tar.gz")
    if not tg: return None,None
    outdir=f"{D}/{gsm_prefix}-sp"
    if not os.path.isdir(outdir):
        os.makedirs(outdir,exist_ok=True)
        with tarfile.open(tg[0]) as tf:
            tf.extractall(outdir, members=[m for m in tf.getmembers() if m.isfile()], filter="data")
    sp=os.path.join(outdir,"spatial")
    for nm,hdr in [("tissue_positions.csv",0),("tissue_positions_list.csv",None)]:
        p=os.path.join(sp,nm)
        if os.path.exists(p):
            pos=pd.read_csv(p,header=hdr)
            if hdr is None:
                pos.columns=["barcode","in_tissue","array_row","array_col","pxl_row_in_fullres","pxl_col_in_fullres"]
            sf=json.load(open(os.path.join(sp,"scalefactors_json.json")))
            return pos.set_index("barcode"), sf
    return None,None

res={"meta":{"source":"GEO GSE343118 (10x Visium FFPE)","modules":list(MOD)+["epithelial"],
     "method":"scanpy score_genes: 对数归一化后相对随机对照基因集的平均表达差",
     "registration":"重要: 这些切片来自其他患者, 未与本例 CT 配准, 空间位置不代表本例解剖",
     "gene_sets":{**MOD,"epithelial":MALIG}},"sections":[]}
for h5 in sorted(glob.glob(f"{D}/*_filtered_feature_bc_matrix.h5")):
    gsm=os.path.basename(h5).split("_")[0]
    pos,sf=load_positions(gsm)
    if pos is None: print(f"{gsm}: 无坐标, 跳过"); continue
    a=sc.read_10x_h5(h5,gex_only=False)
    ip,ix=a.X.indptr,a.X.indices
    assert (ip[1:]>=ip[:-1]).all() and (not len(ix) or 0<=ix.min() and ix.max()<a.n_vars), f"矩阵位置越界 {h5}"
    if "feature_types" in a.var: a=a[:,a.var.feature_types=="Gene Expression"].copy()
    a.var_names_make_unique(); sc.pp.filter_cells(a,min_counts=200)
    common=[b for b in a.obs_names if b in pos.index]; a=a[common].copy()
    sc.pp.normalize_total(a,target_sum=1e4); sc.pp.log1p(a)
    cov={}
    for m,gs in MOD.items():
        g=[x for x in gs if x in a.var_names]; cov[m]=f"{len(g)}/{len(gs)}"
        sc.tl.score_genes(a,g,score_name=m,random_state=0)
    g=[x for x in MALIG if x in a.var_names]; cov["epithelial"]=f"{len(g)}/{len(MALIG)}"
    sc.tl.score_genes(a,g,score_name="epithelial",random_state=0)
    k=65.0/sf.get("spot_diameter_fullres",1.0)
    sub=pos.loc[common]
    n=a.n_obs; idx=np.arange(n)
    if n>1200: idx=np.sort(np.random.default_rng(0).choice(n,1200,replace=False))
    rec={"id":gsm,"label":LABEL.get(gsm,gsm),"n_total":int(n),"n_shown":int(len(idx)),
         "gene_coverage":cov,
         "x":[int(round(v)) for v in (sub["pxl_col_in_fullres"].values-sub["pxl_col_in_fullres"].values.min())[idx]*k],
         "y":[int(round(v)) for v in (sub["pxl_row_in_fullres"].values-sub["pxl_row_in_fullres"].values.min())[idx]*k]}
    for m in list(MOD)+["epithelial"]:
        v=a.obs[m].values
        rec[m]=[round(float(t),3) for t in v[idx]]
        rec[m+"_stats"]={"mean":round(float(v.mean()),4),"sd":round(float(v.std()),4)}
    res["sections"].append(rec)
    print(f"{rec['label']:22s} {n:5d} spots (显示{len(idx)})  " +
          "  ".join(f"{m[:4]}={rec[m+'_stats']['mean']:+.2f}" for m in list(MOD)+["epithelial"]))
json.dump(res,open(f"{OUT}/spatial_luad.json","w"),ensure_ascii=False,separators=(",",":"))
print(f"\n写出 {OUT}/spatial_luad.json  {os.path.getsize(OUT+'/spatial_luad.json')/1024:.0f} KB")
print("基因覆盖:", res["sections"][0]["gene_coverage"] if res["sections"] else "无")
