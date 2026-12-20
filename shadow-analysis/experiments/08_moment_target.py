"""
验证诊断: 信息在噪声方差里, 标准JEPA预测均值所以丢掉它。
把预测目标从 x_{t+1}(一阶矩) 改成 x_{t+1}^2(二阶矩) -> 看能否读出物体位置。

设定同 constant_impact.py: 均值 MU 恒定, 方差图由物体位置决定(地面阴影)。

变体:
  mean_target  : 正向JEPA 预测 E[x]   (标准, 均值恒定 -> 无信息)
  moment_target: 正向JEPA 预测 E[x^2] (二阶矩 -> 方差图 -> 阴影信息)
  verify_moment: 二阶矩 + 反向一致性

评测: 从 z_t 解码物体位置 R^2 (single + window)
"""
import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0); np.random.seed(0)
GRID=48; N_SEQ,T=180,60; MU=1.0
D_X,D_Z=GRID*GRID,24
EPOCHS,BATCH,LR=140,256,1.5e-3
WIN=6


def sigma_field(px,py):
    gx=np.arange(GRID)[None,:]-px; gy=np.arange(GRID)[:,None]-py
    s=0.10+0.60*np.exp(-(gx**2+gy**2)/(2*4**2))
    s+=0.20*np.exp(-gx**2/(2*3**2))*np.clip(gy,0,None)/GRID*np.exp(-gy/20)
    return s.astype(np.float32)

def make_impact(dwell):
    X=np.zeros((N_SEQ,T,D_X),np.float32); Y=np.zeros((N_SEQ,T,2),np.float32)
    for seq in range(N_SEQ):
        px,py=24,24
        for t in range(T):
            if t%dwell==0:
                px=np.random.uniform(8,39); py=np.random.uniform(8,39)
            s=sigma_field(px,py)
            eps=np.random.randn(GRID,GRID).astype(np.float32)
            X[seq,t]=(MU+s*eps).reshape(-1)
            Y[seq,t]=[(px-24)/16,(py-24)/16]
    return X,Y

class Encoder(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(D_X,256),nn.ReLU(),nn.Linear(256,D_Z))
    def forward(self,x): return self.net(x)
class Predictor(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(D_Z,64),nn.ReLU(),nn.Linear(64,D_Z))
    def forward(self,z): return self.net(z)
def var_reg(z): return F.relu(2.0-z.std(0).sum()).pow(2)


def train(name,X,Y,ntr_seq):
    torch.manual_seed(17+sum(ord(c) for c in name)%300)
    xt=torch.tensor(X[:,:-1,:].reshape(-1,D_X)); xn=torch.tensor(X[:,1:,:].reshape(-1,D_X))
    n=ntr_seq*(T-1)
    moment = 'moment' in name
    target = xn**2 if moment else xn
    E=Encoder(); Pdx=Predictor()
    Rev=Predictor() if name=='verify_moment' else None
    params=list(E.parameters())+list(Pdx.parameters())
    if Rev: params+=list(Rev.parameters())
    opt=torch.optim.Adam(params,lr=LR)
    for ep in range(EPOCHS):
        idx=torch.randperm(n)
        for s in range(0,n,BATCH):
            j=idx[s:s+BATCH]
            zb=E(xt[j]); zn=E(target[j])
            loss=F.mse_loss(Pdx(zb),zn)+0.05*var_reg(zb)
            if Rev:
                loss=loss+2.0*F.mse_loss(Rev(zn),zb)
            opt.zero_grad(); loss.backward(); opt.step()
    return E,moment


def r2(pred,true):
    return round(float((1-((true-pred)**2).sum(0)/((true-true.mean(0))**2).sum(0)).mean()),3)

def evaluate(E,X,Y,ntr_seq):
    Ev=Encoder(); Ev.load_state_dict(E.state_dict()); Ev.eval()
    zs=[];ys=[]
    with torch.no_grad():
        for s in range(ntr_seq,N_SEQ):
            zs.append(Ev(torch.tensor(X[s])).numpy()); ys.append(Y[s])
    Z=np.concatenate([z[WIN-1:] for z in zs]); Yt=np.concatenate([y[WIN-1:] for y in ys])
    A=np.concatenate([Z,np.ones((len(Z),1))],1); c,*_=np.linalg.lstsq(A,Yt,rcond=None)
    r_single=r2(A@c,Yt)
    ZW=[];YW=[]
    for z,y in zip(zs,ys):
        for t in range(WIN-1,T):
            ZW.append(z[t-WIN+1:t+1].reshape(-1)); YW.append(y[t])
    ZW=np.array(ZW);YW=np.array(YW)
    A2=np.concatenate([ZW,np.ones((len(ZW),1))],1); c2,*_=np.linalg.lstsq(A2,YW,rcond=None)
    return r_single,r2(A2@c2,YW)


def main():
    res={}
    for dwell in [1,6]:
        X,Y=make_impact(dwell); ntr=int(N_SEQ*0.8); row={}
        for name in ['mean_target','moment_target','verify_moment']:
            E,_=train(name,X,Y,ntr)
            s,w=evaluate(E,X,Y,ntr)
            row[name]={'single':s,'window':w}
            print(f'dwell={dwell} {name:14s} single={s:.3f} window={w:.3f}',flush=True)
        res[f'dwell{dwell}']=row
    with open('../results/moment_target_results.json','w') as f: json.dump(res,f,indent=2)
    print('\nDONE',json.dumps(res))

if __name__=='__main__': main()
