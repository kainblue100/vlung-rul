# -*- coding: utf-8 -*-
"""按临床反应标定 Emax。原值 0.05/h (每天杀 70%) 是我凭空设的, 会导致一周灭瘤 99.9%。
改为: 多剂量叠加的稳态浓度下, 求解使体积在指定时间达到指定缩小幅度的 emax。
标定靶点取自各药的公认反应幅度与达峰时间, 逐条注明。"""
import json, math
P='/mnt/storage/bzhang/vlung_rb3/docs/data/drug_model.json'
D=json.load(open(P))

def pk_consts(p):
    ke=math.log(2)/p['t_half_h']; lo,hi=ke*1.0001,ke*500
    for _ in range(80):
        m=(lo+hi)/2
        if math.log(m/ke)/(m-ke)>max(p['tmax_h'],.05): lo=m
        else: hi=m
    return ke,(lo+hi)/2

def conc_multi(p,doseMg,t,interval):
    """线性药代下多次给药的叠加"""
    ke,ka=pk_consts(p); C0=p['bioavailability']*(doseMg*1000/p['mw_g_per_mol'])/p['vd_L']
    C=0.0; n=0
    while n*interval<=t and n<400:
        dt=t-n*interval
        C+=C0*(ka/(ka-ke))*(math.exp(-ke*dt)-math.exp(-ka*dt)); n+=1
    return max(C,0.0)

def volume(p,pd,doseMg,interval,hours,vdt_days,emax):
    kg=math.log(2)/(vdt_days*24); V=1.0; dt=1.0; t=0.0
    while t<hours:
        C=conc_multi(p,doseMg,t,interval)
        kill=emax*C**pd['hill']/(pd['ec50_um']**pd['hill']+C**pd['hill']) if t>pd['delay_h'] else 0.0
        V+=dt*(kg*V*(1-V/8)-kill*V); t+=dt
        if V<1e-5: return 1e-5
    return V

# 标定靶点: (药名, 目标相对体积, 到达时间(周), 依据)
TARGETS={
 'osimertinib':(0.35, 6, "RECIST 部分缓解=直径-30%=体积-65%; EGFR-TKI 典型首次评估 6-8 周"),
 'pemetrexed' :(0.70,12, "培美曲塞+铂一线 ORR 约 30%; 取 4 周期(12周)后体积-30% 作为群体中位量级"),
 'inhaled_aerosol':(0.80,4,"示例药物, 取 4 周体积-20% 作为示例幅度, 无临床对应"),
}
VDT=631
print(f"{'药物':18s} {'原 emax':>9s} {'新 emax':>10s}  标定靶点")
for k,(target,weeks,why) in TARGETS.items():
    d=D['drugs'][k]; p=d['pk']; pd=d['pd']
    dose=d.get('dose_mg') or d['dose_mg_per_m2']*D['patient']['bsa_m2']
    interval=d['interval_h']; H=weeks*7*24
    lo,hi=1e-6,0.05
    for _ in range(60):
        m=(lo+hi)/2
        if volume(p,pd,dose,interval,H,VDT,m)>target: lo=m
        else: hi=m
    emax=(lo+hi)/2
    old=pd['emax_kill_per_h']
    pd['emax_kill_per_h']=round(emax,6)
    pd['emax_calibration']=f"按 {why} 反解; 多剂量叠加, 倍增时间 {VDT} 天"
    pd['emax_source']="CALIBRATED_TO_CLINICAL_RESPONSE (非实测速率常数)"
    print(f"{k:18s} {old:9.4f} {emax:10.6f}  {weeks}周->{target*100:.0f}%")
D['meta']['dosing']="多剂量叠加(线性药代): 按各药给药间隔重复给药, 不是单次给药"
D['meta']['pd_honesty']=("Emax 不是实测速率常数, 而是反解出来的: 让模型在公认的反应幅度与时间上对齐。"
  "原先 0.05/h 会导致单次给药一周灭瘤 99.9%, 与临床不符, 已废弃。")
json.dump(D,open(P,'w'),ensure_ascii=False,indent=1)
print("\n--- 标定后的时程 (多剂量) ---")
for k in TARGETS:
    d=D['drugs'][k]; dose=d.get('dose_mg') or d['dose_mg_per_m2']*D['patient']['bsa_m2']
    print(f"{k}:")
    for w in [1,2,4,6,12,24]:
        v=volume(d['pk'],d['pd'],dose,d['interval_h'],w*7*24,VDT,d['pd']['emax_kill_per_h'])
        print(f"   {w:2d} 周  相对体积 {v*100:6.1f}%")
