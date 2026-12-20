"""
判定性实验：复现用户图中的圆环轨迹 toy

用户图：pred/var/verify/full 四列，position R^2 0.4->0.99, next-pos RMSE 0.3->0.
拆解两个问题：
  Q1 这个"位置"是慢变可预测(b 类)还是跨时间独立(y 类)？
  Q2 verify 的改善是"机制抓出被合并信息"还是"只是把本就可预测的信号训好了"？

两个世界：
  smooth_ring : theta_{t+1}=theta_t+delta (位置慢变可预测)  —— 对应用户图的圆环轨迹
  iid_ring    : theta_t 每帧独立重抽      (位置快变不可预测) —— 对应 Lean4 反例的 y

四个变体：pred / var / verify(反向一致性) / full(同刻AE)

指标：从 frozen z 线性回归读出位置的 R^2；下一步位置 RMSE。
"""
import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0); np.random.seed(0)
N_SEQ, T = 300, 60
D_X, D_Z = 10, 16
EPOCHS, BATCH, LR = 250, 512, 1.5e-3


def make_ring(smooth=True):
    P = np.zeros((N_SEQ, T, 2))
    for s in range(N_SEQ):
        if smooth:
            th = np.random.rand()*2*np.pi
            for t in range(T):
                th += 0.04*np.random.randn() + 0.02
                P[s,t] = [np.cos(th), np.sin(th)]
        else:
            for t in range(T):
                th = np.random.rand()*2*np.pi
                P[s,t] = [np.cos(th), np.sin(th)]
    # 观测: 位置 + 随机高斯投影(模拟 high-dim 观测)
    rng = np.random.RandomState(1)
    W1 = rng.randn(2, 64)*0.8; W2 = rng.randn(64, D_X)*0.4
    feats = np.tanh(P.reshape(-1,2) @ W1) @ W2
    feats = feats.reshape(N_SEQ,T,D_X) + 0.05*np.random.randn(N_SEQ,T,D_X)
    x = feats.astype(np.float32)  # 非线性嵌入, 线性探针读不出位置
    return x, P.astype(np.float32)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(D_X,128),nn.ReLU(),nn.Linear(128,D_Z))
    def forward(self,x): return self.net(x)
class Predictor(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(D_Z,64),nn.ReLU(),nn.Linear(64,D_Z))
    def forward(self,z): return self.net(z)
class Decoder(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(D_Z,128),nn.ReLU(),nn.Linear(128,D_X))
    def forward(self,z): return self.net(z)

def var_reg(z): return F.relu(2.0-z.std(dim=0).sum()).pow(2)


def run(name, xt, xn, pt, xv, pv):
    torch.manual_seed(7+sum(ord(c) for c in name)%400)
    E=Encoder(); Pdx=Predictor()
    Rev=Predictor() if name=='verify' else None
    D=Decoder() if name=='full' else None
    params=list(E.parameters())+list(Pdx.parameters())
    for m in (Rev,D):
        if m: params+=list(m.parameters())
    opt=torch.optim.Adam(params,lr=LR)
    n=xt.shape[0]
    for ep in range(EPOCHS):
        idx=torch.randperm(n)
        for s in range(0,n,BATCH):
            j=idx[s:s+BATCH]
            zb,zn=E(xt[j]),E(xn[j])
            loss=F.mse_loss(Pdx(zb),zn)+0.05*var_reg(zb)
            if name=='verify':
                loss=loss+2.0*F.mse_loss(Rev(zn),zb)   # 反向一致性
            elif name=='full':
                loss=loss+2.0*F.mse_loss(D(zb),xt[j])  # 同刻AE
            opt.zero_grad(); loss.backward(); opt.step()

    # frozen z -> 位置 R^2 (线性回归)
    with torch.no_grad():
        Ztr=E(xt).numpy(); Zev=E(xv).numpy()
    A=np.concatenate([Ztr,np.ones((len(Ztr),1))],axis=1)
    coef,*_=np.linalg.lstsq(A,pt,rcond=None)
    pred=np.concatenate([Zev,np.ones((len(Zev),1))],axis=1)@coef
    r2=1-((pv-pred)**2).sum()/((pv-pv.mean(0))**2).sum()
    r2=float(np.mean(r2))
    # 下一步位置 RMSE: 从 z_t 线性预测 p_{t+1}
    pn = pt  # 这里 pt 已是 x_t 对应位置; 用 xn 对应位置在评测重算
    return round(r2,3)


def main():
    res={}
    for smooth,tag in [(True,'smooth_ring'),(False,'iid_ring')]:
        x,P=make_ring(smooth)
        xt=torch.tensor(x[:,:-1].reshape(-1,D_X)); xn=torch.tensor(x[:,1:].reshape(-1,D_X))
        pt=P[:,:-1].reshape(-1,2); pn=P[:,1:].reshape(-1,2)
        cut=int(N_SEQ*0.8)*(T-1)
        xv=xt[cut:]; pv=pt[cut:]
        for name in ['pred','var','verify','full']:
            res[tag+'_'+name]=run(name,xt[:cut],xn[:cut],pt[:cut],xv,pv)
            print(tag,name,'position R2 =',res[tag+'_'+name],flush=True)
    with open('../results/ring_toy_results.json','w') as f:
        json.dump(res,f,indent=2,ensure_ascii=False)
    print('\nDONE',json.dumps(res,ensure_ascii=False))

if __name__=='__main__':
    main()
