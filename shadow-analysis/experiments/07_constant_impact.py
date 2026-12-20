"""
用户最终澄清的机制（这次可能击中 JEPA 要害）：

  水流动量冲击恒定 -> 观测均值 mu 不随物体位置变化
  物体移动 -> 改变底层噪音的统计结构(方差空间分布)
  即: 信息编码在噪声的二阶统计里, 不在均值里

  正向 JEPA 的 MSE 预测的是条件均值 -> 均值恒定时最优解=记常数+扔噪声 -> 丢掉噪声指纹
  这正是用户的反向追噪声指纹要救的东西。

三个世界(驻留时间):
  dwell=1 逐帧跳 / dwell=6 / dwell=12

四个变体: pred / verify(反向一致性) / full(同刻AE)
三种评测:
  single : 单帧 z_t 解码物体位置
  window : 多帧 z 拼接解码
  oracle : 直接从多帧样本的方差图解码(物理上界)
"""
import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0); np.random.seed(0)
GRID = 48
N_SEQ, T = 180, 60
MU = 1.0
D_X, D_Z = GRID*GRID, 24
EPOCHS, BATCH, LR = 140, 256, 1.5e-3
WIN = 6


def sigma_field(px, py):
    # 物体位置及下游: 冲击涨落(方差)增大; 其余位置背景低方差
    gx = np.arange(GRID)[None,:] - px
    gy = np.arange(GRID)[:,None] - py
    s = 0.10 + 0.60*np.exp(-(gx**2+gy**2)/(2*4**2))       # 局部高方差
    s += 0.20*np.exp(-gx**2/(2*3**2))*np.clip(gy,0,None)/GRID*np.exp(-gy/20)  # 下游尾迹
    return s.astype(np.float32)


def make_impact(dwell=1):
    X = np.zeros((N_SEQ,T,D_X),dtype=np.float32)
    Y = np.zeros((N_SEQ,T,2),dtype=np.float32)
    for seq in range(N_SEQ):
        px,py=24,24
        for t in range(T):
            if t%dwell==0:
                px=np.random.uniform(8,39); py=np.random.uniform(8,39)
            s=sigma_field(px,py)
            eps=np.random.randn(GRID,GRID).astype(np.float32)
            X[seq,t]=(MU + s*eps).reshape(-1)   # 均值恒为 MU, 方差随物体位置变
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
class Decoder(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(D_Z,256),nn.ReLU(),nn.Linear(256,D_X))
    def forward(self,z): return self.net(z)

def var_reg(z): return F.relu(2.0-z.std(dim=0).sum()).pow(2)


def train(name,X,Y,ntr_seq):
    torch.manual_seed(17+sum(ord(c) for c in name)%300)
    xt=torch.tensor(X[:,:-1,:].reshape(-1,D_X)); xn=torch.tensor(X[:,1:,:].reshape(-1,D_X))
    n=ntr_seq*(T-1)
    E=Encoder(); Pdx=Predictor()
    Rev=Predictor() if name=='verify' else None
    D=Decoder() if name=='full' else None
    params=list(E.parameters())+list(Pdx.parameters())
    for m in (Rev,D):
        if m: params+=list(m.parameters())
    opt=torch.optim.Adam(params,lr=LR)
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
    return E


def r2(pred,true):
    return round(float((1-((true-pred)**2).sum(0)/((true-true.mean(0))**2).sum(0)).mean()),3)


def evaluate(E,X,Y,ntr_seq):
    Ev=Encoder(); Ev.load_state_dict(E.state_dict()); Ev.eval()
    zs=[]; ys=[]; xs=[]
    with torch.no_grad():
        for s in range(ntr_seq,N_SEQ):
            zs.append(Ev(torch.tensor(X[s])).numpy()); ys.append(Y[s]); xs.append(X[s])
    # single
    Z=np.concatenate([z[WIN-1:] for z in zs]); Yt=np.concatenate([y[WIN-1:] for y in ys])
    A=np.concatenate([Z,np.ones((len(Z),1))],1); c,*_=np.linalg.lstsq(A,Yt,rcond=None)
    r_single=r2(A@c,Yt)
    # window: 拼 WIN 帧 z
    ZW=[]; YW=[]
    for z,y in zip(zs,ys):
        for t in range(WIN-1,T):
            ZW.append(z[t-WIN+1:t+1].reshape(-1)); YW.append(y[t])
    ZW=np.array(ZW); YW=np.array(YW)
    A2=np.concatenate([ZW,np.ones((len(ZW),1))],1); c2,*_=np.linalg.lstsq(A2,YW,rcond=None)
    r_window=r2(A2@c2,YW)
    # oracle: 从 WIN 帧样本方差图解码
    VO=[]; YO=[]
    for x,y in zip(xs,ys):
        for t in range(WIN-1,T):
            win=x[t-WIN+1:t+1].reshape(WIN,-1)
            VO.append(win.var(0)); YO.append(y[t])
    VO=np.array(VO); YO=np.array(YO)
    A3=np.concatenate([VO,np.ones((len(VO),1))],1); c3,*_=np.linalg.lstsq(A3,YO,rcond=None)
    r_oracle=r2(A3@c3,YO)
    return r_single,r_window,r_oracle


def main():
    res={}
    for dwell in [1,6,12]:
        X,Y=make_impact(dwell)
        ntr=int(N_SEQ*0.8)
        row={}
        for name in ['pred','verify','full']:
            E=train(name,X,Y,ntr)
            s,w,o=evaluate(E,X,Y,ntr)
            row[name]={'single':s,'window':w,'oracle':o}
            print(f'dwell={dwell:2d} {name:6s} single={s:.3f} window={w:.3f} oracle={o:.3f}',flush=True)
        res[f'dwell{dwell}']=row
    with open('../results/constant_impact_results.json','w') as f:
        json.dump(res,f,indent=2,ensure_ascii=False)
    print('\nDONE',json.dumps(res,ensure_ascii=False))

if __name__=='__main__':
    main()
