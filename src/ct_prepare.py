"""
CT 预处理: LUNA16 (.mhd/.raw) -> NIfTI -> TotalSegmentator 肺叶分割。

数据来源: LUNA16, 衍生自 LIDC-IDRI, Zenodo record 3723295, CC BY 4.0。
  Setio AAA et al. Med Image Anal 42:1-13, 2017 (LUNA16)
  Armato SG 3rd et al. Med Phys 38:915-931, 2011 (LIDC-IDRI)
分割工具: TotalSegmentator (Wasserthal J et al. Radiol Artif Intell 5:e230024, 2023)
"""
import os, glob, json
import numpy as np
import SimpleITK as sitk

LOBE_CLASSES = ["lung_upper_lobe_right", "lung_middle_lobe_right",
                "lung_lower_lobe_right", "lung_upper_lobe_left",
                "lung_lower_lobe_left", "trachea"]


def list_scans(raw_dir):
    return sorted(glob.glob(os.path.join(raw_dir, "**", "*.mhd"), recursive=True))


def scan_info(path):
    r = sitk.ImageFileReader(); r.SetFileName(path); r.ReadImageInformation()
    sp = r.GetSpacing(); sz = r.GetSize()
    return dict(path=path, uid=os.path.basename(path)[:-4],
                spacing_mm=[float(x) for x in sp], size=[int(x) for x in sz],
                slice_thickness_mm=float(sp[2]),
                in_plane_mm=float(sp[0]),
                z_extent_mm=float(sp[2]*sz[2]))


def pick_scan(raw_dir, max_slice_mm=1.0, min_z_mm=250.0):
    """挑一例薄层、覆盖全肺的扫描。薄层是气道能分到亚段的前提。"""
    infos = []
    for p in list_scans(raw_dir):
        try: infos.append(scan_info(p))
        except Exception: pass
    ok = [i for i in infos if i["slice_thickness_mm"] <= max_slice_mm
          and i["z_extent_mm"] >= min_z_mm]
    ok.sort(key=lambda i: (i["slice_thickness_mm"], i["in_plane_mm"]))
    return ok, infos


def to_nifti(mhd_path, out_path):
    img = sitk.ReadImage(mhd_path)
    sitk.WriteImage(img, out_path)
    return out_path


def load_mask(seg_dir, name):
    f = os.path.join(seg_dir, name + ".nii.gz")
    if not os.path.exists(f):
        return None
    return sitk.ReadImage(f)


def mask_volume_ml(img):
    a = sitk.GetArrayFromImage(img) > 0
    sp = img.GetSpacing()
    return float(a.sum()) * sp[0]*sp[1]*sp[2] / 1000.0
