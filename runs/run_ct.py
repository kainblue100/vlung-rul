"""CT 全流程: 选例 -> NIfTI -> TotalSegmentator 肺叶 -> 气道区域生长 -> 骨架图。"""
import os, sys, json, subprocess, time
import numpy as np, SimpleITK as sitk
sys.path.insert(0, '/mnt/storage/bzhang/vlung_rb3/src')
import ct_prepare as CP
from airway_ct import region_grow_airway, find_trachea_seed, skeleton_graph, radius_map

ROOT = '/mnt/storage/bzhang/vlung_rb3'
RAW  = f'{ROOT}/data/ct/raw'
WORK = f'{ROOT}/runs/ct'; os.makedirs(WORK, exist_ok=True)

ok, allinfo = CP.pick_scan(RAW, max_slice_mm=1.0, min_z_mm=250.0)
print(f"扫描总数 {len(allinfo)}; 层厚<=1.0mm 且 z 覆盖>=250mm 的 {len(ok)} 例")
if not ok:
    ok = sorted(allinfo, key=lambda i: i['slice_thickness_mm'])[:5]
    print("放宽条件后取最薄的几例")
for i in ok[:5]:
    print(f"  {i['uid'][:28]}... 层厚 {i['slice_thickness_mm']:.2f}mm  "
          f"面内 {i['in_plane_mm']:.2f}mm  size {i['size']}  z跨度 {i['z_extent_mm']:.0f}mm")

sel = ok[0]
print(f"\n选用: {sel['uid']}")
nii = f"{WORK}/ct.nii.gz"
if not os.path.exists(nii):
    CP.to_nifti(sel['path'], nii)
json.dump(sel, open(f"{WORK}/scan_info.json",'w'), indent=1)

segdir = f"{WORK}/seg"
if not os.path.exists(f"{segdir}/lung_upper_lobe_right.nii.gz"):
    print("\n运行 TotalSegmentator (肺叶 + 气管 + 椎体 + 胸骨)...")
    t0=time.time()
    cmd = ["TotalSegmentator","-i",nii,"-o",segdir,"--roi_subset",
           "lung_upper_lobe_right","lung_middle_lobe_right","lung_lower_lobe_right",
           "lung_upper_lobe_left","lung_lower_lobe_left","trachea",
           "vertebrae_T4","vertebrae_T5","sternum"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-1500:]); print(r.stderr[-1500:])
    print(f"耗时 {time.time()-t0:.0f}s")

img = sitk.ReadImage(nii)
hu  = sitk.GetArrayFromImage(img).astype(np.float32)
sp  = np.array(img.GetSpacing())[::-1]        # -> (z,y,x) mm
print(f"\nCT 体数据 {hu.shape}  spacing(z,y,x) {sp}")

vols={}
for c in CP.LOBE_CLASSES:
    m = CP.load_mask(segdir, c)
    if m is not None:
        vols[c] = CP.mask_volume_ml(m)
print("\n分割体积 (mL):")
for k,v in vols.items(): print(f"  {k:28s} {v:8.1f}")
tot = sum(v for k,v in vols.items() if 'lobe' in k)
print(f"  {'全肺(五叶合计)':28s} {tot:8.1f}")
if 'lung_upper_lobe_right' in vols:
    print(f"  右上叶占全肺 {vols['lung_upper_lobe_right']/tot*100:.1f}%   [先验假设 20%]")
json.dump(vols, open(f"{WORK}/lobe_volumes.json",'w'), indent=1)

# ---- 气道区域生长 ----
print("\n气道区域生长...")
tra = CP.load_mask(segdir, 'trachea')
if tra is not None:
    tm = sitk.GetArrayFromImage(tra) > 0
    zs = np.nonzero(tm.any(axis=(1,2)))[0]
    ztop = zs.max() if tm[zs.max()].sum() < tm[zs.min()].sum() else zs.min()
    cy, cx = np.array(np.nonzero(tm[ztop])).mean(axis=1)
    seed = (int(ztop), int(round(cy)), int(round(cx)))
    print(f"  种子取自 TotalSegmentator 气管掩膜: {seed}")
else:
    seed = find_trachea_seed(hu); print(f"  种子由阈值搜索得到: {seed}")

maxv = int(300_000 / (sp[0]*sp[1]*sp[2]))     # 约 300 mL 上限, 超过必为漏出
mask, thr, hist = region_grow_airway(hu, seed, max_volume_voxels=maxv)
vox_ml = sp[0]*sp[1]*sp[2]/1000.0
print(f"  选用阈值 {thr} HU, 气道腔体积 {mask.sum()*vox_ml:.1f} mL")
print("  阈值-体积轨迹(每档 mL):", [(t, round(v*vox_ml,1)) for t,v in hist])
np.save(f"{WORK}/airway_mask.npy", mask)

g = skeleton_graph(mask, sp)
rad = radius_map(mask, sp)
np.save(f"{WORK}/airway_radius.npy", rad.astype(np.float32))
print(f"\n骨架点 {len(g['points_vox'])}, 边 {len(g['edges'])}")
print(f"  端点(度1) {int((g['degree']==1).sum())}, 分叉(度>2) {int((g['degree']>2).sum())}")
np.savez_compressed(f"{WORK}/skeleton.npz",
                    points_vox=g['points_vox'], edges=np.array(g['edges']),
                    degree=g['degree'], spacing=sp)
print("\n完成, 产物在", WORK)
