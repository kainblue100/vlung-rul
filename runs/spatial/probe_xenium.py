import json, os, numpy as np
ROOT="/mnt/storage/bzhang/xenium-dual-view/data"
panel=set(json.load(open(f"{ROOT}/genes.json")))
print("panel size:", len(panel))

MOD={
 "hypoxia":      ["VEGFA","CA9","SLC2A1","NDRG1","ADM","HK2","PGK1","LDHA"],
 "proliferation":["MKI67","TOP2A","ASPM","CCNB1","PCNA","BIRC5","AURKA"],
 "emt":          ["VIM","SNAI1","SNAI2","ZEB1","ZEB2","TWIST1","CDH2","FN1","SPARC"],
 "angiogenesis": ["PECAM1","VWF","ANGPT2","KDR","CDH5","ESM1","APOLD1","ADGRL4"],
 "myeloid":      ["CD68","C1QC","CCL13","OLR1","CLEC4E","MARCO","MRC1","ITGAX","LYZ"],
}
TUMOR=["EGFR","KRAS","NAPSA","SFTPC","NKX2-1","SOX2","KRT7","CEACAM5","MUC1","SOX4","MDK"]
print("\n=== 模块基因在 panel 中的覆盖 ===")
avail={}
for m,gs in MOD.items():
    hit=[g for g in gs if g in panel]; avail[m]=hit
    print(f"{m:14s} {len(hit)}/{len(gs)}  {hit}")
print("\n肿瘤/腺癌标记:", [g for g in TUMOR if g in panel])
json.dump(avail, open("module_genes_avail.json","w"), indent=1)
