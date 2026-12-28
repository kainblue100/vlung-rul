"""纠正参考值: 不再引用来源不明的 "Lm 200-250um", 改为从实测量推导期望值。

推导链 (全部可追溯):
  Ochs M et al. AJRCCM 169:120-124, 2004 — 平均肺泡体积 V = 4.2e6 um^3
  肺泡在实质内填充空间 -> 取截角八面体 (bcc Voronoi 胞) 作为规范胞形
      V = 8*sqrt(2)*a^3,  S = (6 + 12*sqrt(3))*a^2
  平均线性截距 Lm = 4V/S  (立体学标准定义)
  组织面积占比 = (S/V) * t / 2,  t = 隔膜厚度(两胞共用, 故除以 2)
"""
import numpy as np, json
from scipy import ndimage as ndi
import sys; sys.path.insert(0,'/mnt/storage/bzhang/vlung_rb3/src')
import alveolar as A

V=A.ALVEOLAR_VOLUME_UM3
a=(V/(8*np.sqrt(2)))**(1/3)
S=(6+12*np.sqrt(3))*a**2
Lm_exp=4*V/S
t=A.SEPTUM_THICKNESS_UM
tissue_exp=(S/V)*t/2
print("=== 由实测量推导的期望值 ===")
print(f"平均肺泡体积 V = {V:.3g} um^3   (Ochs 2004)")
print(f"截角八面体 a = {a:.1f} um, S = {S:.0f} um^2")
print(f"  等效球直径 (6V/pi)^(1/3) = {(6*V/np.pi)**(1/3):.0f} um  [教材 200um]")
print(f"期望 Lm = 4V/S = {Lm_exp:.0f} um      <-- 闭合胞, 仅肺泡区")
print(f"期望组织占比 = (S/V)*t/2 = {tissue_exp*100:.1f}%  (t={t:.0f}um)")
print()
print("--- 实测参照 (正常供体肺, 微CT立体学 PMC7311688, n=13, 每肺) ---")
print("  Lm                348 +- 45 um      [Thurlbeck 1967 福尔马林固定: 216 +- 28]")
print("  肺泡气腔体积分数   71 +- 3 %         [Weibel 1963: 60 +- 4]")
print("  肺泡管气腔分数     13 +- 4 %         [Weibel 1963: 32 +- 5]")
print("  隔膜组织分数       16 +- 4 %         [Weibel 1963: 7 +- 1]")
print("  隔膜厚度           12 +- 3 um")
print("  肺泡数            106 +- 41 e6 /肺   [Weibel 1963: 147 +- 6]")
print("  终末细支气管      7697 +- 2910 /肺   [Horsfield 1968 推算全肺约 14000/肺]")
print("  注: Lm 在实测中跨 216-348 um (方法依赖, 差 1.6 倍);")
print("      平均肺泡体积 Ochs 2004 为 4.2e6 um^3, 本微CT 为 18e6 um^3, 差 4.3 倍。")

d=np.load('/mnt/storage/bzhang/vlung_rb3/runs/ct2/slice_raw.npz')
sept=d['sept']; lum=d['lum']; air=d['air']; PXUM=float(d['px'])*1000
rng=np.random.default_rng(5)
print("\n=== 本切片实测 (分开测量) ===")
alv_air = air & ~lum                      # 仅肺泡气腔
Lm_all,n1=A.mean_linear_intercept_um(air,PXUM,n_lines=1200,rng=rng)
Lm_alv,n2=A.mean_linear_intercept_um(alv_air,PXUM,n_lines=1200,rng=rng)
print(f"全部气腔 Lm        = {Lm_all:6.0f} um   (弦数 {n1})")
print(f"仅肺泡气腔 Lm      = {Lm_alv:6.0f} um   (弦数 {n2})   <-- 与期望 {Lm_exp:.0f} um 可比")
print(f"  偏差 {(Lm_alv-Lm_exp)/Lm_exp*100:+.1f}%")
print(f"管腔面积占比       = {lum.mean()*100:6.1f} %")
print(f"全视野气腔占比     = {air.mean()*100:6.1f} %")
# 肺泡区内的组织占比(排除管腔区域)
reg=~lum
print(f"肺泡区内组织占比   = {(sept&reg).sum()/reg.sum()*100:6.1f} %   <-- 与期望 {tissue_exp*100:.1f}% 可比")
print(f"  偏差 {((sept&reg).sum()/reg.sum()-tissue_exp)/tissue_exp*100:+.1f}%")
# 边界长度密度 -> 表面积密度 Sv = (4/pi)*B_A
B=ndi.binary_dilation(alv_air)&~alv_air
BA=B.sum()*PXUM/ (alv_air.shape[0]*alv_air.shape[1]*PXUM**2)   # um/um^2
Sv=(4/np.pi)*BA
print(f"\n肺泡表面积密度 Sv  = {Sv*1000:6.2f} mm^-1  (由 2D 边界长度密度 Sv=(4/pi)B_A)")
print(f"  期望 S/V(含胞内气) = {S/V*1000:6.2f} mm^-1")
json.dump(dict(Lm_expected_um=float(Lm_exp),Lm_all_um=float(Lm_all),Lm_alveolar_um=float(Lm_alv),
               tissue_expected=float(tissue_exp),tissue_measured=float((sept&reg).sum()/reg.sum()),
               lumen_frac=float(lum.mean()),air_frac=float(air.mean()),Sv_per_mm=float(Sv*1000)),
          open('/mnt/storage/bzhang/vlung_rb3/runs/ct2/lm_recheck.json','w'),indent=1)
