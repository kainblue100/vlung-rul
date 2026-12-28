# -*- coding: utf-8 -*-
"""气溶胶在气道各级的沉积效率。
三种机制的解析式均为文献标准式, 非本项目拟合:
  惯性撞击  Chan & Lippmann / Cai & Yu 型分叉式
  重力沉降  Pich (1972) 水平管式
  布朗扩散  Ingham (1975) 圆管式
证据标签: FORMULA_LIT = 文献解析式; CONST_PHYS = 物理常数
"""
import numpy as np

MU_AIR      = 1.90e-5     # Pa*s, 37C 湿空气         CONST_PHYS
RHO_P       = 1000.0      # kg/m3, 水性气溶胶液滴     CONST_PHYS
LAMBDA_AIR  = 6.8e-8      # m, 平均自由程 37C        CONST_PHYS
G           = 9.81
K_B         = 1.380649e-23
T_BODY      = 310.15
BRANCH_ANGLE_RAD = np.deg2rad(35.0)   # 分叉半角, Horsfield 1968 实测 ~30-40 度

def cunningham(dp_m):
    """Cunningham 滑移修正 C_c"""
    kn = 2*LAMBDA_AIR/dp_m
    return 1 + kn*(1.257 + 0.4*np.exp(-1.1/kn))

def diffusivity(dp_m):
    """Stokes-Einstein 布朗扩散系数 m2/s"""
    return K_B*T_BODY*cunningham(dp_m)/(3*np.pi*MU_AIR*dp_m)

def eta_impaction(dp_m, d_air_m, u_ms, angle=BRANCH_ANGLE_RAD):
    """惯性撞击效率。Stk = rho*dp^2*Cc*U/(18*mu*D)"""
    stk = RHO_P*dp_m**2*cunningham(dp_m)*u_ms/(18*MU_AIR*d_air_m)
    x = np.clip(angle*stk, 0, 1)
    a = np.arccos(x)
    return np.clip(1 - (2/np.pi)*a + (1/np.pi)*np.sin(2*a), 0, 1)

def eta_sedimentation(dp_m, d_air_m, L_m, u_ms, tilt_rad=np.pi/4):
    """重力沉降 (Pich 1972)。tilt = 气道与水平面夹角"""
    vts = RHO_P*dp_m**2*G*cunningham(dp_m)/(18*MU_AIR)      # 终端沉降速度
    with np.errstate(divide='ignore', invalid='ignore'):
        eps = 3*vts*L_m*np.cos(tilt_rad)/(4*u_ms*d_air_m)
    return np.clip(1-np.exp(-4*eps/np.pi), 0, 1)

def eta_diffusion(dp_m, d_air_m, L_m, u_ms):
    """布朗扩散 (Ingham 1975 圆管解)"""
    D = diffusivity(dp_m)
    with np.errstate(divide='ignore', invalid='ignore'):
        delta = D*L_m/(u_ms*(d_air_m/2)**2)
    e = (1 - 0.819*np.exp(-14.63*delta) - 0.0976*np.exp(-89.22*delta)
           - 0.0325*np.exp(-228.0*delta) - 0.0509*np.exp(-125.9*delta**(2/3)))
    return np.clip(e, 0, 1)

def eta_total(dp_um, d_air_mm, L_mm, u_ms, tilt_rad=np.pi/4):
    """单段气道总沉积效率 = 1-(1-ei)(1-es)(1-ed)"""
    dp=dp_um*1e-6; d=d_air_mm*1e-3; L=L_mm*1e-3
    ei=eta_impaction(dp,d,u_ms); es=eta_sedimentation(dp,d,L,u_ms,tilt_rad); ed=eta_diffusion(dp,d,L,u_ms)
    return 1-(1-ei)*(1-es)*(1-ed), dict(impaction=ei, sedimentation=es, diffusion=ed)
