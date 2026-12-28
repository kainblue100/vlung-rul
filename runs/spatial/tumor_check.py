import json, numpy as np, os
ROOT="/mnt/storage/bzhang/xenium-dual-view/data"
sl=sorted(os.listdir(f"{ROOT}/slices"), key=int)
print("slices:", sl)
rows=[]
for s in sl[:6]:
    d=f"{ROOT}/slices/{s}/genes"
    def g(n):
        p=f"{d}/{n}.npy"
        return np.load(p) if os.path.exists(p) else None
    mki=g("MKI67"); egfr=g("EGFR"); sftpc=g("SFTPC"); napsa=g("NAPSA")
    n=len(mki)
    # 阳性细胞比例 (计数>0)
    rows.append((s,n,
        100*np.mean(mki>0), 100*np.mean(egfr>0),
        100*np.mean(sftpc>0), 100*np.mean(napsa>0),
        float(np.mean(mki))))
print(f"\n{'slice':>6} {'cells':>7} {'MKI67+%':>8} {'EGFR+%':>7} {'SFTPC+%':>8} {'NAPSA+%':>8} {'MKI67均值':>9}")
for r in rows:
    print(f"{r[0]:>6} {r[1]:>7} {r[2]:>8.2f} {r[3]:>7.2f} {r[4]:>8.2f} {r[5]:>8.2f} {r[6]:>9.3f}")
