# 虚拟人右上叶前段 (RB3) · 多尺度气道模型

把一个**人类右上叶前段支气管肺段**从 CT 实测几何一直建到腺泡尺度，
每一尺度用不同来源的实测数据，不跨物种、不跨尺度拼接。

**[打开三维查看器](https://kainblue100.github.io/vlung-rb3/)**

---

## 为什么不直接复用 morphgen-lung-3d

姊妹项目 [morphgen-lung-3d](https://github.com/kainblue100/morphgen-lung-3d) 的形态底座
（MDA_lung2 光片、CODA 连续切片）与生理常数（潮气量 200 µL、呼吸 180/min）**全部是小鼠的**，
该项目自己也把跨标本拼合明确标注为「发明变换」。

人鼠气道分支规律差异很大，**不能把小鼠几何变形成人肺**。
所以本项目的人体气道与腺泡几何一律由人体实测文献生成，生理常数另建只放人类成年静息值。

---

## 四个尺度，四个数据来源

| 尺度 | 范围 | 来源 | 证据等级 |
|---|---|---|---|
| 器官 | 右肺、气道腔、B3 段支气管位置与走向 | LUNA16 / LIDC-IDRI 胸部 CT（CC BY 4.0），层厚 1.0 mm | **CT 实测** |
| 肺段 | B3 以下到小叶支气管，365 条分支 | 体积填充分支算法 + Horsfield & Cumming 1968 定径 | **本项目生成** |
| 小叶 | 183 个次级肺小叶中心 | 12 mm 抖动网格，与文献 1–2.5 cm 跨度相符 | 生成 |
| 腺泡 | 约 1717 个腺泡，每个约 9 代、449 个肺泡囊 | Haefeli-Bleuer & Weibel 1988（**人右上叶**硅橡胶铸型） | **文献实测** |

腺泡层的来源标本正好是右上叶，与本项目目标肺段同一肺叶。

---

## 主要结果

RB3 = **321 mL**，占全肺 7.0%（先验 6.7%）。

一致性检查（10 次独立实现，均值 ± SD）：

| 量 | 生成 | 实测/目标 |
|---|---|---|
| 相邻 order 分支数比 Rb | **1.35 ± 0.13** | **1.38**（Horsfield） |
| 小叶支气管条数 | 185.3 ± 4.3 | 200 |
| 段支气管→小叶支气管分级数 | 9.56 ± 0.74 | ≈10.6 |
| 树干直径 | 4.50 ± 1.54 mm | **3.3 mm**（CT 实测 B3） |
| 腺泡体积 | 185 ± 73 mm³ | 187 ± 79 mm³ |
| 腺泡纵向路径长 | 8.47 ± 1.54 mm | 8.25 ± 1.41 mm |

---

## 这不是验证

一个人工生成的器官**无法被证明「正确」**。HE 切片是微米级二维组织形态，
CT 气道骨架是毫米级三维结构，两者之间不存在能判定真伪的对照关系。

上表只是把生成结果与已发表实测值在**可比的量**上比对，报告吻合与偏离。
全部已知偏离、失败的尝试和实现上的坑，逐条记录在 **[reports/findings.md](reports/findings.md)**，包括：

- 文献内部张力：Haefeli-Bleuer 的 Table 2 逐代长度累加，比同篇 Table 4 的实测路径长度长 18%
- 合成形状上的标定**不可迁移**到真实几何（Rb 从 1.41 掉到 1.17）
- 生成器随机性大，单次实现的 Rb 在 1.17–1.41 间波动，故一律报告 10 次重复
- 右上叶体积算出 28.1% 全肺（文献约 20%）——Voronoi 边界不是叶裂
- 气道阻力两头都缺，只是部分值，不可与文献比
- CT 直径系统性偏低约 25%（气管 12.1 mm vs 文献 15–20 mm）
- 腺癌生长方式的细胞组成差异，按供者统计后**不成立**（见下）

---

## 肺腺癌模块：一个阴性结果

数据：CELLxGENE *LUAD histologic subtypes*，117,266 细胞，**18 位供者**，
按 WHO 生长方式分为 A/P、A/P + Solid、MP、Solid。

按细胞汇总时，实性型的髓系细胞占比（34.7%）看上去远高于其他型（17.5%）。
**但按供者汇总后，差异完全淹没在供者间变异里**：

| 生长方式 | n（供者） | 上皮/肿瘤 | 髓系 | T/NK |
|---|---|---|---|---|
| A/P | 6 | 36.5 ± 27.6% | 17.8 ± 6.9% | 33.2 ± 20.6% |
| A/P + Solid | 5 | 38.6 ± 17.7% | 16.7 ± 13.1% | 33.3 ± 17.6% |
| MP | 3 | 27.3 ± 23.2% | 19.8 ± 7.6% | 41.6 ± 22.9% |
| Solid | 4 | 30.9 ± 34.9% | **29.1 ± 23.0%** | 27.7 ± 21.7% |

按细胞汇总把几万个细胞当成独立样本（伪重复），虚报了统计精度。
**因此本项目不宣称生长方式具有特征性细胞组成。**

---

## 复现

```bash
python runs/screen_scans.py     # 按 HU 分离度筛选 CT
python runs/run_ct2.py          # 肺分割 + 方位 + 气道区域生长 + 骨架
python runs/rb3_identify.py     # 定位 B1/B2/B3
python runs/rb3_territory.py    # RB3 供应区（Voronoi 近似）
python runs/final_tree.py       # 生成气道树，10 次重复
python runs/check_acinus.py     # 腺泡层一致性检查
python runs/export_web.py       # 导出网页三维资产
```

## 引用

- Horsfield K, Cumming G. Morphology of the bronchial tree in man. *J Appl Physiol* 24:373-383, 1968
- Haefeli-Bleuer B, Weibel ER. Morphometry of the human pulmonary acinus. *Anat Rec* 220:401-414, 1988
- Tawhai MH et al. *Ann Biomed Eng* 28:793-802, 2000（体积填充分支算法）
- Pedley TJ et al. *Respir Physiol* 9:387-405, 1970（入口效应阻力修正）
- Macklem PT, Mead J. *J Appl Physiol* 22:395-401, 1967（气道阻力分布）
- Ochs M et al. *Am J Respir Crit Care Med* 169:120-124, 2004（肺泡总数）
- Setio AAA et al. *Med Image Anal* 42:1-13, 2017（LUNA16）；Armato SG 3rd et al. *Med Phys* 38:915-931, 2011（LIDC-IDRI）

## 未完成

呼吸与血流目前是**可视化动画**，不是流体求解；伴行肺动脉树尚未建；
腺癌发生与异质性的空间模拟（Xenium / Visium / TCGA-LUAD 数据已就位）尚未接入。
