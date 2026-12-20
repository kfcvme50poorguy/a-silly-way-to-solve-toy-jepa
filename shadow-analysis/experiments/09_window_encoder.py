"""
闭环验证: 用户的阴影机制成立, 但编码器必须吃时间窗口统计(方差图), 不能吃单帧。

原理: 单帧噪声实现无法确定方差场(方差需多样本估计);
      窗口内多帧的样本方差图 = 物体位置的确定性函数 -> oracle=1.0.

两种编码器输入:
  single_input : E(x_t)        单帧噪声 (信息论上无方差)
  window_input : E(var_{t-W..t}) 窗口方差图 (阴影的信号形式)

目标: JEPA 自监督(预测下一步表征), 无物体标签。
评测: 从 z 线性解码物体位置(held-out), 看窗口输入能否逼近 oracle=1.0。
"""
import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0); np.random.seed(0)
GRID=48; N_SEQ,T=180,60; MU=1.0
D_X,D_Z=GRID*GRID,24
EPOCHS,BATCH,LR=160,256,1.5e-3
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
            X[seq,t]=(MU+s*np.random.randn(GRID,GRID).astype(np.float32)).reshape(-1)
            Y[seq,t]=[(px-24)/16,(py-24)/16]
    return X,Y

def to_varseq(X):
    # 每个时刻 t 的特征 = 窗口 [t-WIN+1..t] 的样本方差图
    V=np.zeros_like(X[:,WIN-1:,:])
    for t in range(WIN-1,T):
        w=X[:,t-WIN+1:t+1,:].reshape(N_SEQ,WIN,-1)
        V[:,t-WIN+1,:]=w.var(1)
    return V

class Enc(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(D_X,256),nn.ReLU(),nn.Linear(256,D_Z))
    def forward(self,x): return self.net(x)
class Pred(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(D_Z,64),nn.ReLU(),nn.Linear(64,D_Z))
    def forward(self,z): return self.net(z)
def var_reg(z): return F.relu(2.0-z.std(0).sum()).pow(2)

def r2(pred,true):
    return round(float((1-((true-pred)**2).sum(0)/((true-true.mean(0))**2).sum(0)).mean()),3)

def train_eval(mode,X,Y,ntr):
    torch.manual_seed(19+ (1 if mode=='window' else 0)*7)
    if mode=='window':
        Z=to_varseq(X)                  # (N_SEQ, T-WIN+1, D_X)
        Ys=Y[:,WIN-1:,:]
    else:
        Z=X; Ys=Y
    Tz=Z.shape[1]
    zt=torch.tensor(Z[:,:-1,:].reshape(-1,D_X)); zn=torch.tensor(Z[:,1:,:].reshape(-1,D_X))
    n=ntr*(Tz-1)
    E=Enc(); Pdx=Pred(); opt=torch.optim.Adam(list(E.parameters())+list(Pdx.parameters()),lr=LR)
    for ep in range(EPOCHS):
        idx=torch.randperm(n)
        for s in range(0,n,BATCH):
            j=idx[s:s+BATCH]
            zb,zn_=E(zt[j]),E(zn[j])
            loss=F.mse_loss(Pdx(zb),zn_)+0.05*var_reg(zb)
            opt.zero_grad(); loss.backward(); opt.step()
    Ev=Enc(); Ev.load_state_dict(E.state_dict()); Ev.eval()
    Ztr=[];Ytr=[]
    with torch.no_grad():
        for s in range(ntr):
            Ztr.append(Ev(torch.tensor(Z[s])).numpy()); Ytr.append(Ys[s])
    Ztr=np.concatenate(Ztr); Ytr=np.concatenate(Ytr)
    A=np.concatenate([Ztr,np.ones((len(Ztr),1))],1); c,*_=np.linalg.lstsq(A,Ytr,rcond=None)
    Zev=[];Yev=[]
    with torch.no_grad():
        for s in range(ntr,N_SEQ):
            Zev.append(Ev(torch.tensor(Z[s])).numpy()); Yev.append(Ys[s])
    Zev=np.concatenate(Zev);Yev=np.concatenate(Yev)
    Ae=np.concatenate([Zev,np.ones((len(Zev),1))],1)
    return r2(Ae@c,Yev)

def main():
    res={}
    for dwell in [1,6]:
        X,Y=make_impact(dwell); ntr=int(N_SEQ*0.8)
        res[f'dwell{dwell}']={}
        for mode in ['single','window']:
            r=train_eval(mode,X,Y,ntr)
            res[f'dwell{dwell}'][mode]=r
            print(f'dwell={dwell} {mode:7s} position decode R2={r:.3f}',flush=True)
    with open('../results/window_encoder_results.json','w') as f: json.dump(res,f,indent=2)
    print('\nDONE',json.dumps(res))

if __name__=='__main__': main()
