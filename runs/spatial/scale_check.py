import numpy as np, json, os
ROOT="/mnt/storage/bzhang/xenium-dual-view/data"
d=f"{ROOT}/slices/61/genes"
for g in ["MKI67","EGFR","SFTPC","CD68","PECAM1"]:
    a=np.load(f"{d}/{g}.npy")
    print(f"{g:8s} dtype={a.dtype} min={a.min():7.3f} max={a.max():7.3f} mean={a.mean():7.3f} "
          f"std={a.std():6.3f} 唯一值数={len(np.unique(a))}")
print("\n结论: 若 min<0 且唯一值多 -> 已标准化, 非计数")
m=json.load(open(f"{ROOT}/slices/61/meta.json")); print("\nmeta.json:", json.dumps(m, ensure_ascii=False)[:500])
