# -*- coding: utf-8 -*-
"""人右上叶虚拟器官的药物 PK/PD 参数。全部为人体参数, 逐条注明来源。
证据标签: LABEL = 监管机构说明书实测; LIT = 文献; ASSUMPTION = 定性假设(未拟合)
"""
import json, math

MODEL = {
 "meta": {
   "species": "human",
   "description": "人肺腺癌药物递送 PK/PD 参数。浓度 uM, 时间 h。",
   "honesty": "PK 参数取自监管说明书的群体药代结果, 不是本模型测得。"
               "状态敏感性乘子是与化疗抵抗文献方向一致的定性假设, 未经拟合。"
               "本模型不是给药建议。",
   "difference_from_reference": "参照项目(小鼠异种移植)用 exp(-d/L) 的血管距离衰减。"
                                "本版改为: 静脉途径按重建动脉树的供血区灌注; "
                                "吸入途径按重建气道树逐级沉积物理计算。"
 },
 "patient": {
   "bsa_m2": 1.79, "bsa_source": "成人中位体表面积 (Du Bois)  LIT",
   "weight_kg": 70.0
 },
 "drugs": {
  "osimertinib": {
    "class": "三代 EGFR-TKI", "route": "口服 (oral)", "dose_mg": 80.0, "interval_h": 24.0,
    "dose_source": "TAGRISSO 说明书推荐剂量 80 mg 每日一次  LABEL",
    "pk": {
      "bioavailability": 0.70, "f_source": "绝对生物利用度 70% (90%CI 67-73)  LABEL",
      "cl_L_per_h": 14.3,  "cl_source": "群体药代表观清除率 CL/F 14.3 L/h  LABEL",
      "vd_L": 918.0,       "vd_source": "稳态表观分布容积 Vss/F 918 L  LABEL",
      "t_half_h": 48.0,    "t_half_source": "终末半衰期约 48 h  LABEL",
      "tmax_h": 6.0,       "tmax_source": "达峰中位 6 h (范围 3-24)  LABEL",
      "protein_bound": 0.947, "pb_source": "体外血浆蛋白结合 94.7% (游离 5.3%)  LABEL",
      "accum_ratio": 3.0,  "accum_source": "每日给药约 3 倍蓄积, 15 天达稳态  LABEL",
      "mw_g_per_mol": 499.6
    },
    "pd": {"ec50_um": 0.015, "ec50_source": "EGFR 突变系细胞 IC50 ~10-20 nM  LIT",
           "emax_kill_per_h": 0.05, "hill": 1.4, "delay_h": 12.0,
           "state_sensitivity": {"proliferation":1.2,"hypoxia":0.6,"emt":0.45,
             "angiogenesis":1.0,"myeloid":1.0,
             "_note":"EMT 态与 EGFR-TKI 抵抗相关, 方向性假设, 未拟合  ASSUMPTION"}}
  },
  "pemetrexed": {
    "class": "抗叶酸代谢抑制剂", "route": "静脉 (IV, 10 min 输注)",
    "dose_mg_per_m2": 500.0, "interval_h": 504.0,
    "dose_source": "说明书 500 mg/m2, 21 天一周期  LABEL",
    "pk": {"bioavailability": 1.0,
      "cl_L_per_h": 5.508, "cl_source": "全身清除率 91.8 mL/min = 5.51 L/h  LABEL",
      "vd_L": 16.1,  "vd_source": "稳态分布容积 16.1 L  LABEL",
      "t_half_h": 3.5, "t_half_source": "肾功能正常者消除半衰期 3.5 h  LABEL",
      "tmax_h": 0.17, "protein_bound": 0.81, "pb_source": "约 81% 血浆蛋白结合  LABEL",
      "accum_ratio": 1.0, "accum_source": "多周期间药代不变  LABEL",
      "mw_g_per_mol": 427.4},
    "pd": {"ec50_um": 0.2, "ec50_source": "NSCLC 系类别典型值  LIT",
           "emax_kill_per_h": 0.04, "hill": 1.6, "delay_h": 16.0,
           "state_sensitivity": {"proliferation":1.6,"hypoxia":0.5,"emt":0.6,
             "angiogenesis":0.9,"myeloid":1.0,
             "_note":"抗代谢药作用于 S 期, 增殖态最敏感  ASSUMPTION"}}
  },
  "inhaled_aerosol": {
    "class": "吸入制剂 (示例)", "route": "吸入 (inhaled)",
    "dose_mg": 10.0, "interval_h": 12.0, "mmad_um": 3.0,
    "dose_source": "示例剂量, 非某个已上市吸入抗肿瘤药  ASSUMPTION",
    "pk": {"bioavailability": 1.0, "cl_L_per_h": 20.0, "vd_L": 100.0,
      "t_half_h": 6.0, "tmax_h": 0.5, "protein_bound": 0.5, "accum_ratio": 1.2,
      "mw_g_per_mol": 400.0,
      "pk_source": "示例参数, 用于驱动沉积模型, 不对应具体药物  ASSUMPTION"},
    "pd": {"ec50_um": 0.1, "emax_kill_per_h": 0.03, "hill": 1.5, "delay_h": 10.0,
           "state_sensitivity": {"proliferation":1.3,"hypoxia":0.6,"emt":0.6,
             "angiogenesis":1.0,"myeloid":1.0,"_note":"示例  ASSUMPTION"}}
  }
 },
 "delivery": {
   "iv_perfusion": {
     "model": "按重建动脉树的供血区分配, 区内再按到最近动脉段的距离 exp(-d/L) 衰减",
     "diffusion_length_um": 150.0,
     "source": "实体瘤内氧/药物扩散极限 100-200 um  LIT"
   },
   "inhaled": {
     "model": "沿重建气道树逐级计算撞击/沉降/扩散三机制沉积, 见 deposition.py",
     "source": "Chan&Lippmann 撞击式; Pich 1972 沉降式; Ingham 1975 扩散式  FORMULA_LIT"
   }
 },
 "data_gaps_for_real_calibration": [
   "本例患者的血浆药物浓度时程 (给药后 0.5/2/6/24/48h LC-MS)",
   "本例的肿瘤组织内药物浓度 — 需手术或穿刺标本质谱成像(MALDI MSI)",
   "本例的治疗前后影像学体积变化 (RECIST 或体积分割)",
   "吸入制剂的本例实测沉积分布 — 需 99mTc 标记 SPECT/CT 闪烁显像",
   "本例肿瘤的 EGFR/KRAS 突变状态 — 决定 osimertinib 是否适用",
   "本例的空间转录组 — 现用的是他人样本, 未与本例 CT 配准",
   "治疗后的空间转录组时序 (24h/72h/7d) 以标定状态迁移动力学"
 ]
}
if __name__ == "__main__":
    import sys
    out = "/mnt/storage/bzhang/vlung_rb3/docs/data/drug_model.json"
    json.dump(MODEL, open(out,"w"), ensure_ascii=False, indent=1)
    print("写出", out)
    for k,v in MODEL["drugs"].items():
        p=v["pk"]
        print(f"  {k:18s} {v['route']:16s} t1/2={p['t_half_h']:5.1f}h  Vd={p['vd_L']:6.1f}L  CL={p['cl_L_per_h']:5.2f}L/h")
