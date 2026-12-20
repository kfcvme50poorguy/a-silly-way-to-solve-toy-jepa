"""
用户物理场景的忠实 toy：
  48x48 平面, 水龙头往下流水, 3x3 物体在平面上运动,
  传感器接收水流 -> 噪音张量随物体运动而变化 -> 从噪音张量反推物体位置

关键机制: 水流有尾迹记忆 (F_t = lambda*F_{t-1} + shadow(y_t)),
          即历史位置的阴影缓慢消散, 使噪音场是平滑的。

两个世界:
  smooth : 物体沿圆环平滑移动 (对应用户图的圆环轨迹)
  jump   : 物体每帧随机跳变   (对应 Lean4 反例的独立快变量)

四个变体: pred / verify(反向一致性) / full(同刻AE)
指标: 从 frozen z 线性探针解码物体位置的 R^2
"""
import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0); np.random.seed(0)
GRID = 48
N_SEQ, T = 220, 50
LAM = 0.7                 # 水流尾迹衰减
D_X, D_Z = GRID*GRID, 24
EPOCHS, BATCH, LR = 160, 256, 1.5e-3


def make_water(smooth=True):
    X = np.zeros((N_SEQ, T, D_X), dtype=np.float32)
    Y = np.zeros((N_SEQ, T, 2), dtype=np.float32)
    for s in range(N_SEQ):
        F = np.zeros((GRID, GRID), dtype=np.float32)
        ph = np.random.rand()*2*np.pi
        for t in range(T):
            if smooth:
                ph += 0.09
                px = 24 + 18*np.cos(ph); py = 24 + 18*np.sin(ph)
            else:
                px = np.random.uniform(6,41); py = np.random.uniform(6,41)
            ix, iy = int(px), int(py)
            sh = np.zeros((GRID,GRID), dtype=np.float32)
            sh[max(0,iy-1):iy+2, max(0,ix-1):ix+2] = 1.0
            for d in range(1, GRID-iy):
                sh[iy+d, max(0,ix-1):ix+2] = np.exp(-d/8.0)
            F = LAM*F + sh
            X[s,t] = F.reshape(-1) + 0.02*np.random.randn(D_X)
            Y[s,t] = [(px-24)/18, (py-24)/18]
    return X, Y


class Encoder(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(D_X,256),nn.ReLU(),nn.Linear(256,D_Z))
    def forward(self,x): return self.net(x)
class Predictor(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(D_Z,64),nn.ReLU(),nn.Linear(64,D_Z))
    def forward(self,z): return self.net(z)
class Decoder(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(D_Z,256),nn.ReLU(),nn.Linear(256,D_X))
    def forward(self,z): return self.net(z)

def var_reg(z): return F.relu(2.0-z.std(dim=0).sum()).pow(2)


def run(name, X, Y, ntr):
    torch.manual_seed(7+sum(ord(c) for c in name)%400)
    Xf=X.reshape(-1,D_X); Yf=Y.reshape(-1,2)
    xt=torch.tensor(Xf[:ntr-1]); xn=torch.tensor(Xf[1:ntr])
    yt=torch.tensor(Yf[:ntr-1]); yv=torch.tensor(Yf[ntr:])
    xv=torch.tensor(Xf[ntr:]); 
    E=Encoder(); Pdx=Predictor()
    Rev=Predictor() if name=='verify' else None
    D=Decoder() if name=='full' else None
    params=list(E.parameters())+list(Pdx.parameters())
    for m in (Rev,D):
        if m: params+=list(m.parameters())
    opt=torch.optim.Adam(params,lr=LR)
    n=len(xt)
    for ep in range(EPOCHS):
        idx=torch.randperm(n)
        for s in range(0,n,BATCH):
            j=idx[s:s+BATCH]
            zb,zn=E(xt[j]),E(xn[j])
            loss=F.mse_loss(Pdx(zb),zn)+0.05*var_reg(zb)
            if name=='verify':
                loss=loss+2.0*F.mse_loss(Rev(zn),zb)
            elif name=='full':
                loss=loss+2.0*F.mse_loss(D(zb),xt[j])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Ztr=E(xt).numpy(); Zev=E(xv).numpy()
    A=np.concatenate([Ztr,np.ones((len(Ztr),1))],axis=1)
    coef,*_=np.linalg.lstsq(A,yt.numpy(),rcond=None)
    pred=np.concatenate([Zev,np.ones((len(Zev),1))],axis=1)@coef
    yv_=yv.numpy()
    r2=1-((yv_-pred)**2).sum(0)/((yv_-yv_.mean(0))**2).sum(0)
    return round(float(r2.mean()),3)


def main():
    res={}
    for smooth,tag in [(True,'smooth'),(False,'jump')]:
        X,Y=make_water(smooth)
        ntr=int(N_SEQ*0.8)*T
        for name in ['pred','verify','full']:
            res[tag+'_'+name]=run(name,X,Y,ntr)
            print(tag,name,'position decode R2 =',res[tag+'_'+name],flush=True)
    with open('../results/water_sensor_results.json','w') as f:
        json.dump(res,f,indent=2,ensure_ascii=False)
    print('\nDONE',json.dumps(res,ensure_ascii=False))

if __name__=='__main__':
    main()
