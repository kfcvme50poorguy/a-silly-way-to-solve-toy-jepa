"""
按用户批评重做：给独立快变量一个时间尺度(dwell time)。

之前的 jump 是逐帧 iid(每帧瞬移), 那是不公平的测试。
真实快变量 = 分段常数: 停留 dwell 帧, 跳变一次, 再停留。
  dwell=1  -> 逐帧瞬移 (数学抽象的独立快变量)
  dwell=5  -> 每5帧跳一次 (有驻留时间的快变量)
  dwell=12 -> 慢变量(接近平滑)

同时对比两种解码:
  single : 从单帧 z_t 线性解码位置
  window : 从连续 K 帧 [z_{t-K+1..t}] 拼起来解码位置 (用户说的"给模型时间")

物理场景: 48x48 水流 + 3x3 物体 + 尾迹记忆, 从噪音张量反推位置。
"""
import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0); np.random.seed(0)
GRID = 48
N_SEQ, T = 200, 60
LAM = 0.7
D_X, D_Z = GRID*GRID, 24
EPOCHS, BATCH, LR = 150, 256, 1.5e-3
WIN = 5


def make_water(dwell=1):
    X = np.zeros((N_SEQ, T, D_X), dtype=np.float32)
    Y = np.zeros((N_SEQ, T, 2), dtype=np.float32)
    for s in range(N_SEQ):
        F = np.zeros((GRID, GRID), dtype=np.float32)
        px, py = 24, 24
        for t in range(T):
            if t % dwell == 0:                      # 驻留期满 -> 跳变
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

def var_reg(z): return F.relu(2.0-z.std(dim=0).sum()).pow(2)


def train_jepa(X, Y, ntr_seq):
    torch.manual_seed(13)
    xt=torch.tensor(X[:,:-1,:].reshape(-1,D_X))
    xn=torch.tensor(X[:,1:,:].reshape(-1,D_X))
    ntr=ntr_seq*(T-1)
    E=Encoder(); Pdx=Predictor()
    opt=torch.optim.Adam(list(E.parameters())+list(Pdx.parameters()),lr=LR)
    n=ntr
    for ep in range(EPOCHS):
        idx=torch.randperm(n)
        for s in range(0,n,BATCH):
            j=idx[s:s+BATCH]
            zb,zn=E(xt[j]),E(xn[j])
            loss=F.mse_loss(Pdx(zb),zn)+0.05*var_reg(zb)
            opt.zero_grad(); loss.backward(); opt.step()
    return E


def r2_score(pred, true):
    return float((1-((true-pred)**2).sum(0)/((true-true.mean(0))**2).sum(0)).mean())


def evaluate(E, X, Y, ntr_seq):
    Ev=Encoder(); Ev.load_state_dict(E.state_dict()); Ev.eval()
    zseq=[]; yseq=[]
    with torch.no_grad():
        for s in range(ntr_seq, N_SEQ):
            z=Ev(torch.tensor(X[s])).numpy()          # (T,D_Z)
            zseq.append(z); yseq.append(Y[s])
    # single-frame probe
    Z=np.concatenate([z[WIN-1:] for z in zseq],axis=0)
    Yt=np.concatenate([y[WIN-1:] for y in yseq],axis=0)
    A=np.concatenate([Z,np.ones((len(Z),1))],axis=1)
    coef,*_=np.linalg.lstsq(A,Yt,rcond=None)
    r2_single=r2_score(A@coef,Yt)
    # window probe: 拼 WIN 帧
    ZW=[]; YW=[]
    for z,y in zip(zseq,yseq):
        for t in range(WIN-1,T):
            ZW.append(z[t-WIN+1:t+1].reshape(-1))
            YW.append(y[t])
    ZW=np.array(ZW); YW=np.array(YW)
    A2=np.concatenate([ZW,np.ones((len(ZW),1))],axis=1)
    coef2,*_=np.linalg.lstsq(A2,YW,rcond=None)
    r2_window=r2_score(A2@coef2,YW)
    return round(r2_single,3), round(r2_window,3)


def main():
    res={}
    for dwell in [1,3,6,12]:
        X,Y=make_water(dwell)
        E=train_jepa(X,Y,int(N_SEQ*0.8))
        single,window=evaluate(E,X,Y,int(N_SEQ*0.8))
        res[f'dwell{dwell}']={'single':single,'window':window}
        print(f'dwell={dwell:2d}  single R2={single:.3f}  window R2={window:.3f}',flush=True)
    with open('../results/dwell_time_results.json','w') as f:
        json.dump(res,f,indent=2,ensure_ascii=False)
    print('\nDONE',json.dumps(res,ensure_ascii=False))

if __name__=='__main__':
    main()
