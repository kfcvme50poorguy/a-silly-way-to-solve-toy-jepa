"""
用户阴影类比的正确实现:
  "根据噪声图中有规律变化的量, 反推上面规律的运动"

关键洞察(纠正之前所有实验的错误):
  水流动量冲击恒定 -> 均值 MU 恒定
  物体移动 -> 局部方差场 s(位置) 移动 = 地面移动的阴影
  单帧: |x_t - MU| = s * |eps|, E|eps|~0.8 -> 空间平滑后 ~ 0.8*s
  即: 阴影信号单帧就能从"噪声幅值的空间规律"里读到, 不需要多帧方差窗。

之前失败原因: 用 x_t 原始噪声 / 窗口var 回归 -> 方差不可单帧估 or 窗口混合多位置。

本实验(纯信号, 无训练):
  物体匀速圆周运动(规律运动)
  提取 S_t = spatial_smooth(|x_t - MU|)  = 阴影场
  从 S_t 质心反推物体位置 -> R^2
  对比: 从原始噪声 x_t 质心反推(应失败)
"""
import numpy as np, json

np.random.seed(0)
GRID=48; N_SEQ=40; T=120; MU=1.0

def sigma_field(px,py):
    gx=np.arange(GRID)[None,:]-px; gy=np.arange(GRID)[:,None]-py
    return (0.05+0.9*np.exp(-(gx**2+gy**2)/(2*3.5**2))).astype(np.float32)

def smooth2d(a,k=5):
    # 简单盒式平滑
    out=np.zeros_like(a)
    for i in range(GRID):
        for j in range(GRID):
            out[i,j]=a[max(0,i-k):i+k+1, max(0,j-k):j+k+1].mean()
    return out

def centroid(field):
    w=np.clip(field-field.min(),0,None)+1e-9
    ys,xs=np.mgrid[0:GRID,0:GRID]
    return np.array([(xs*w).sum()/w.sum(), (ys*w).sum()/w.sum()])

def r2(pred,true):
    return round(float((1-((true-pred)**2).sum(0)/((true-true.mean(0))**2).sum(0)).mean()),3)

# 生成规律圆周运动 + 恒定冲击噪声
X=np.zeros((N_SEQ,T,GRID,GRID),np.float32); POS=np.zeros((N_SEQ,T,2),np.float32)
for s in range(N_SEQ):
    ph=np.random.rand()*2*np.pi
    for t in range(T):
        ph+=0.05                       # 匀速规律运动
        px=24+16*np.cos(ph); py=24+16*np.sin(ph)
        sfield=sigma_field(px,py)
        X[s,t]=MU+sfield*np.random.randn(GRID,GRID).astype(np.float32)
        POS[s,t]=[px,py]

# 方法A: 从噪声幅值平滑场(阴影)反推
shadow_pred=[]; truth=[]
for s in range(N_SEQ):
    for t in range(T):
        S=smooth2d(np.abs(X[s,t]-MU))
        shadow_pred.append(centroid(S)); truth.append(POS[s,t])
shadow_pred=np.array(shadow_pred); truth=np.array(truth)
r_shadow=r2(shadow_pred,truth)

# 方法B: 从原始噪声直接反推(应失败)
raw_pred=[]
for s in range(N_SEQ):
    for t in range(T):
        raw_pred.append(centroid(X[s,t]))
raw_pred=np.array(raw_pred)
r_raw=r2(raw_pred,truth)

res={'shadow_from_noise_amplitude':r_shadow,'raw_noise':r_raw}
with open('../results/shadow_signal_results.json','w') as f: json.dump(res,f,indent=2)
print('从噪声幅值平滑场(阴影)反推物体位置 R2 =',r_shadow)
print('从原始噪声直接反推 R2            =',r_raw)
print('DONE',json.dumps(res))
