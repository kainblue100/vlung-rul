import numpy as np, json, sys, time, SimpleITK as sitk
sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
from vessel_ct import segment_vessels, vessel_radius, split_artery_vein
W='/mnt/storage/bzhang/vlung_rb3/runs/ct2'
img=sitk.ReadImage(W+'/ct.nii.gz'); hu=sitk.GetArrayFromImage(img).astype(np.float32)
info=json.load(open(W+'/info.json')); sp=np.array(info['spacing_zyx']); vox=float(np.prod(sp))/1000
right=np.load(W+'/right_lung.npy'); air=np.load(W+'/airway_mask.npy')
sk=np.load(W+'/skeleton.npz'); cl=sk['points_vox']*sp     # 气道中心线 mm
print(f"右肺 {right.sum()*vox:.0f} mL, 气道中心线 {len(cl)} 点")
for thr in [-600,-500,-400,-300]:
    v,inf=segment_vessels(hu,right,sp,hu_thr=thr,airway_mask=air)
    print(f"  阈值 {thr:5d} HU -> 血管 {inf['volume_ml']:7.1f} mL ({inf['volume_ml']/(right.sum()*vox)*100:4.1f}% 右肺), {inf['n_components']} 个连通域")
THR=-500
t0=time.time(); ves,inf=segment_vessels(hu,right,sp,hu_thr=THR,airway_mask=air)
rad=vessel_radius(ves,sp)
print(f"\n选用 {THR} HU: {inf['volume_ml']:.1f} mL, 最大半径 {rad.max():.1f}mm (直径 {2*rad.max():.1f}mm)")
print(f"  [文献: 肺血管总容积约占肺的 5-10%; 右肺动脉主干直径约 15-20mm]")
dist,art,ven,t,d=split_artery_vein(ves,cl,sp,radius_map=rad,min_radius_mm=0.6)
print(f"\n动静脉分离: 到气道中心线距离阈值 {t:.1f} mm (直方图谷)")
print(f"  距离分布 p10 {d['d_p10']:.1f} 中位 {d['d_median']:.1f} p90 {d['d_p90']:.1f} mm")
print(f"  动脉候选 {art.sum()*vox:.1f} mL, 静脉候选 {ven.sum()*vox:.1f} mL, 动脉占比 {d['frac_artery']*100:.0f}%")
print(f"  [解剖预期: 动脉与静脉容积大致相当, 动脉占比应接近 50%]")
np.save(W+'/vessel_mask.npy',ves); np.save(W+'/vessel_radius.npy',rad.astype(np.float32))
np.save(W+'/artery_mask.npy',art); np.save(W+'/vein_mask.npy',ven)
json.dump(dict(threshold_hu=THR,vessel_ml=inf['volume_ml'],n_comp=inf['n_components'],
               max_diameter_mm=float(2*rad.max()),av_threshold_mm=float(t),
               artery_ml=float(art.sum()*vox),vein_ml=float(ven.sum()*vox),**d),
          open(W+'/vessel_info.json','w'),indent=1)
print(f"\n耗时 {time.time()-t0:.0f}s, 已保存")
