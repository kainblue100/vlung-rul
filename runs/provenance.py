# -*- coding: utf-8 -*-
"""全模型证据台账: 每一层来自哪里, 可靠到什么程度, 已知问题是什么。

证据等级 (从强到弱):
  CT        本例 CT 实测分割
  LIT_MEAS  文献实测值 (他人标本的测量)
  LIT_FIT   文献回归式 (由实测拟合, 外推有风险)
  CALIB     本项目为对齐某个观测量而反解的参数 (不是实测)
  SIM       本模型的数值模拟输出
  OTHER_PT  其他患者的测量数据 (与本例无对应关系)
  CONSTR    构造的几何/位置 (仅为可视化, 不承载信息)
"""
import json
P=[
 # ---- 器官尺度 ----
 dict(layer="右肺与右上叶轮廓", scale_mm=[200,30], evidence="CT",
   source="LUNA16/LIDC-IDRI 单例胸部CT, 1.0mm层厚, 自建分割",
   value="全肺 4571 mL / 右肺 2723 mL / 右上叶 1286 mL",
   issue="右上叶占右肺 47.2%, 而教材要求三段合计 30-36%; 叶裂检测失败(F:Hessian 得 6030 碎片), 叶级边界不可靠"),
 dict(layer="CT 实测气道腔", scale_mm=[200,2], evidence="CT",
   source="阈值 -850 HU 区域生长 + 泄漏检测",
   value="33.1 mL, z 跨度 237 mm, 气管 12.1 mm",
   issue="气管实测 12.1 mm 对文献 15-20 mm 偏小约 25%; CT 分辨率下 <2mm 气道不可见"),
 dict(layer="肺动脉/肺静脉", scale_mm=[200,3], evidence="CT",
   source="血管分割 + 连通性与伴行判据分离动静脉",
   value="动脉 68.8% / 静脉 27.2% / 未定 4.0%",
   issue="解剖上动静脉体积应大致相当; 近肺门大静脉紧贴主支气管被误判为动脉。该分离不可靠"),
 dict(layer="B1/B2/B3 供应区", scale_mm=[200,10], evidence="CT",
   source="按 CT 气道树做 Voronoi territory 分配",
   value="B1 528 / B2 436 / B3 321 mL",
   issue="是气道 Voronoi 近似, 不是实测叶裂或段间隔"),
 # ---- 形态学生成 ----
 dict(layer="传导气道树 (段->小叶支气管)", scale_mm=[50,1], evidence="LIT_FIT",
   source="体积填充分支算法(Tawhai 2000/2004); 直径由 Horsfield 1968 Table2 回归 Du=a*b^u",
   value="1507 条, 分支比 Rb 1.35±0.13 (目标 1.38), 树干 4.50±1.54 mm",
   issue="算法不含碰撞检测 -> 传导气道 27.8% 的分支在三维中物理穿模(F32), 穿透中位 0.29mm"),
 dict(layer="小叶内亚树与终末细支气管", scale_mm=[10,0.5], evidence="LIT_FIT",
   source="Horsfield: 小叶内 2-7 级分支, 27992/2843 = 9.85 条终末细支气管每小叶支气管",
   value="小叶内传导段 10181 条 + 终末细支气管 7574 条",
   issue="原为放射状撒开(蒲公英伪影), 已改为二分亚树(F29); 同样无碰撞检测, 全部分支 90.7% 穿模; 终末细支气管总数与微CT立体学(7697±2910/肺)冲突未解决"),
 dict(layer="腺泡与肺泡", scale_mm=[2,0.1], evidence="LIT_MEAS",
   source="Haefeli-Bleuer & Weibel 1988 (人右上叶硅胶铸型); 肺泡体积取微CT立体学 18e6 um3",
   value="腺泡 185±73 mm3 (实测 187±79), 路径 8.47±1.54 mm (实测 8.25±1.41), 肺泡直径 325 um",
   issue="曾误用 Ochs 2004 的 4.2e6 um3 (差 4.3 倍)已更正; 肺泡体积的两套文献相差 4.3 倍, 换来源结论翻转"),
 dict(layer="虚拟切片 (2 um/px)", scale_mm=[1,0.002], evidence="SIM",
   source="在生成几何上做随机平面切割 + 三维 Voronoi 交平面",
   value="肺泡区 Lm 287 um (文献 216-348), 组织分数 14.7% (16±4%)",
   issue="肉眼可证伪: 管壁为完美圆环无黏膜皱褶、上皮无细胞、无小叶间隔与胸膜"),
 # ---- 生理 ----
 dict(layer="呼吸与气流", scale_mm=[200,1], evidence="LIT_MEAS",
   source="静息成人常数: VT 500 mL, RR 13/min, 气道阻力 1.5 cmH2O/L/s",
   value="均匀通气假设下 Req 与串并联 Req 之比 1.069",
   issue="只是动画与稳态分配, 不是流体求解; 缺上气道/气管/主支气管, 仅上气道即占总阻力约一半"),
 dict(layer="气溶胶沉积", scale_mm=[50,0.5], evidence="LIT_FIT",
   source="撞击 Chan&Lippmann; 沉降 Pich 1972; 扩散 Ingham 1975 (均为文献解析式)",
   value="MMAD 1/3/5 um -> 树内沉积 5.6/32.1/65.4%",
   issue="未计入口咽部截留, 故是'进入右上叶那部分气溶胶'的分配; 自检: 单段效率最小值落在 0.5um, 与已知沉积谷底一致"),
 # ---- 药物 ----
 dict(layer="药代 PK", scale_mm=None, evidence="LIT_MEAS",
   source="TAGRISSO/培美曲塞 监管说明书的群体药代结果",
   value="奥希替尼 F=0.70, Vd=918 L, t1/2=48h -> 单剂 Cmax 112 nM",
   issue="外部验证通过: 文献 PBPK 报告预测 112 nM / 实测 114 nM; 多剂量叠加后 2.6 倍蓄积对说明书的'约3倍'"),
 dict(layer="药效 PD (Emax)", scale_mm=None, evidence="CALIB",
   source="由临床反应幅度反解 (奥希替尼 6 周达 RECIST 部分缓解)",
   value="emax 0.001113 /h (原凭空设的 0.05/h 已废弃)",
   issue="不是实测速率常数; 原值会导致单次给药一周灭瘤 99.9%, 与临床不符(F30)"),
 # ---- 肿瘤 ----
 dict(layer="腺癌发生过程", scale_mm=[30,0.4], evidence="SIM",
   source="反应扩散; 生长率由 Kakinuma 队列倍增时间(AIS 811/浸润 631 天)设定",
   value="AIS(0-3000天) -> MIA(3800天, 灶3.20mm) -> 贴壁为主型浸润癌(5000天, 灶7.68mm)",
   issue="k_seed(浸润起始率)是为让首次浸润落在合理年限而标定的, 非实测; 未建 STAS/血管/胸膜侵犯, 而这些是 MIA 的排除标准; 自检: 模拟倍增时间 788 天 vs 输入 811 天 (-2.8%)"),
 dict(layer="空间转录组模块", scale_mm=[10,0.055], evidence="OTHER_PT",
   source="GEO GSE343118 (10x Visium FFPE) 3 张切片 + GSE300827 20 例浸润前",
   value="缺氧/增殖/EMT/血管生成/髓系 五个模块评分",
   issue="来自其他患者, 与本例 CT 无配准; 强行配准的阴性对照 r(血管生成,到血管距离)=+0.04/+0.12/-0.10, 全部贴近 0 -> 不携带空间信息(F31); AIS 仅 2 例, 不支持分期推断"),
 # ---- 细胞 ----
 dict(layer="整器官组织纹理", scale_mm=[200,2], evidence="CT",
   source="由 CT 分割降采样到 96^3 (肺实质占比/气道邻近度/血管邻近度)",
   value="覆盖 182x167x130 mm, 566 KB",
   issue="仅密度与类型, 不含任何细胞信息"),
 dict(layer="细胞", scale_mm=[1.5,0.018], evidence="CONSTR",
   source="按位置哈希程序化生成; 数量与类型由该处模拟状态决定",
   value="该肺叶理论肺泡 71,444,444 个; 单视野 125 肺泡 / 约 2850 细胞",
   issue="细胞与肺泡的位置完全是构造的, 不是实测坐标; 只有数量与类型承载信息"),
]
order={"CT":0,"LIT_MEAS":1,"LIT_FIT":2,"SIM":3,"CALIB":4,"OTHER_PT":5,"CONSTR":6}
P.sort(key=lambda d:(order[d["evidence"]], -(d["scale_mm"][0] if d["scale_mm"] else 0)))
CLS={
 "CT":      dict(cn="本例 CT 实测", color="#3fb950", rank=1),
 "LIT_MEAS":dict(cn="文献实测值",   color="#58a6ff", rank=2),
 "LIT_FIT": dict(cn="文献回归式",   color="#79c0ff", rank=3),
 "SIM":     dict(cn="本模型模拟",   color="#d29922", rank=4),
 "CALIB":   dict(cn="反解标定量",   color="#f0883e", rank=5),
 "OTHER_PT":dict(cn="其他患者数据", color="#db6d28", rank=6),
 "CONSTR":  dict(cn="构造几何",     color="#f85149", rank=7),
}
out=dict(classes=CLS, layers=P,
  principle="整合不等于同质。上面每一层的证据等级不同, 颜色越红越弱。"
            "把它们画在同一个三维空间里不会让弱的变强。",
  counts={k:sum(1 for d in P if d["evidence"]==k) for k in CLS})
json.dump(out,open('/mnt/storage/bzhang/vlung_rb3/docs/data/provenance.json','w'),ensure_ascii=False,indent=1)
print(f"{'层':34s} {'等级':10s} 值")
for d in P:
    print(f"{d['layer']:34s} {CLS[d['evidence']]['cn']:10s} {d['value'][:46]}")
print("\n各等级层数:", out["counts"])
