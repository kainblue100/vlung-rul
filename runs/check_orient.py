"""三条独立证据判定前后方向, 必须一致才接受。
 1) 椎体: 中胸部最大的连通骨块(椎体柱), 位于后方
 2) 重力依赖性密度梯度: 仰卧位后部肺密度更高
 3) 心脏: 位于前方偏左, 使前纵隔增宽
"""
import numpy as np, json, SimpleITK as sitk, sys
from scipy import ndimage as ndi
for tag,W in [('scan1','/mnt/storage/bzhang/vlung_rb3/runs/ct'),
              ('scan2','/mnt/storage/bzhang/vlung_rb3/runs/ct2')]:
    img=sitk.ReadImage(W+'/ct.nii.gz'); hu=sitk.GetArrayFromImage(img).astype(np.float32)
    sp=np.array(img.GetSpacing())[::-1]; lung=np.load(W+'/lung_mask.npy')
    Z,Y,X=hu.shape
    zs=np.nonzero(lung.any(axis=(1,2)))[0]; z0,z1=zs[0],zs[-1]
    sl=slice(z0+(z1-z0)//3, z0+2*(z1-z0)//3)
    print(f"--- {tag}  direction={np.round(img.GetDirection(),2)} ---")
    # 1 椎体: 最大骨块
    bone=hu[sl]>300
    lab,n=ndi.label(bone)
    if n:
        sizes=ndi.sum(np.ones_like(lab),lab,range(1,n+1))
        big=lab==int(np.argmax(sizes))+1
        yb=np.nonzero(big)[1].mean(); yl=np.nonzero(lung[sl])[1].mean()
        print(f"  [1] 最大骨块 y={yb:.0f}  肺 y={yl:.0f}  -> 后方在 y{'大' if yb>yl else '小'}端")
        ev1 = yb>yl
    # 2 重力梯度: 肺内 y 方向密度
    lm=lung[sl]; ys=np.nonzero(lm)[1]
    vals=hu[sl][lm]
    ymid=ys.mean()
    front=vals[ys<ymid].mean(); back=vals[ys>=ymid].mean()
    print(f"  [2] y小半肺平均HU {front:.0f}  y大半肺平均HU {back:.0f}  -> 致密(后)侧在 y{'大' if back>front else '小'}端")
    ev2 = back>front
    # 3 心脏: 软组织(0~100HU)在纵隔的 y 分布
    med=(hu[sl]>-50)&(hu[sl]<100)
    xs=slice(int(X*0.35),int(X*0.65))
    m2=med[:,:,xs]
    ym=np.nonzero(m2)[1].mean()
    print(f"  [3] 纵隔软组织 y={ym:.0f} vs 肺 y={yl:.0f} -> 心脏(前)在 y{'小' if ym<yl else '大'}端")
    ev3 = ym<yl   # True 表示前方=y小
    print(f"  汇总: 证据1 后方在y大={ev1}, 证据2 后方在y大={ev2}, 证据3 前方在y小={ev3}")
    agree = (ev1==ev2==ev3)
    print(f"  三证据一致: {agree} -> 后方在 y{'大' if ev1 else '小'}端\n")
