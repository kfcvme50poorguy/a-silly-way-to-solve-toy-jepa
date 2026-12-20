"""
用户想法: 把 JEPA 切得细碎, 从足够多维度/方向一层层切开, 最后可靠合成 -> 解决问题。

关键分岔(信息论): 切的方式比"切碎"本身重要。
  - 线性切(patch均值/线性投影): 均值恒定时, 方差信号仍藏在高阶统计 -> 再碎合成也回不来
  - 幅值切(|x-MU|的patch统计): 把二阶统计(方差)转成一阶(幅值图) -> 每个碎片都带阴影 -> 合成能成

设定: 恒定冲击 MU, 噪声方差场=物体位置(阴影), 匀速圆周规律运动。

三种"切碎+合成"输入特征:
  raw_cut       : 多尺度 patch 的线性均值 (纯线性切碎)
  amp_cut       : 多尺度 patch 的 |x-MU| 均值 (幅值切)
  amp_multiscale: 多尺度(4,8,16)幅值切 + 合成

每种做 JEPA(预测下一步表征), 从 z 解码物体位置 R^2。
oracle: 多帧方差图 = 1.0
"""
import os, json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(0); np.random.seed(0)
GRID=32; N_SEQ=30; T=80; MU=1.0
EPOCHS=150; BATCH=256; LR=1.5e-3; D_Z=24


def sigma_field(px,py):
    gx=np.arange(GRID)[None,:]-px; gy=np.arange(GRID)[:,None]-py
    return (0.05+0.9*np.exp(-(gx**2+gy**2)/(2*3**2))).astype(np.float32)

def make_data():
    X=np.zeros((N_SEQ,T,GRID,GRID),np.float32); P=np.zeros((N_SEQ,T,2),np.float32)
    for s in range(N_SEQ):
        ph=np.random.rand()*2*np.pi
        for t in range(T):
            ph+=0.05
            px=16+11*np.cos(ph); py=16+11*np.sin(ph)
            X[s,t]=MU+sigma_field(px,py)*np.random.randn(GRID,GRID).astype(np.float32)
            P[s,t]=[px,py]
    return X,P

def patch_pool(a, ps):
    n=GRID//ps
    return a.reshape(N_SEQ,T,n,ps,n,ps).mean(axis=(3,5)).reshape(N_SEQ,T,-1)

def features(X, mode):
    parts=[]
    scales=[4,8,16] if mode=='amp_multiscale' else [8]
    for ps in scales:
        if mode=='raw_cut':
            parts.append(patch_pool(X,ps))
        else:
            parts.append(patch_pool(np.abs(X-MU),ps))
    return np.concatenate(parts,axis=-1).astype(np.float32)

class Enc(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Linear(128,D_Z))
    def forward(self,x): return self.net(x)
class Pred(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(D_Z,64),nn.ReLU(),nn.Linear(64,D_Z))
    def forward(self,z): return self.net(z)
def r2(pred,true):
    return round(float((1-((true-pred)**2).sum(0)/((true-true.mean(0))**2).sum(0)).mean()),3)

def train_eval(F,P,ntr):
    d=F.shape[-1]
    torch.manual_seed(23+d%100)
    ft=torch.tensor(F[:,:-1,:]); fn=torch.tensor(F[:,1:,:])
    n=ntr*(T-1)
    E=Enc(d); Pr=Pred(); opt=torch.optim.Adam(list(E.parameters())+list(Pr.parameters()),lr=LR)
    Xtr=ft.reshape(-1,d)[:n]; Xn=fn.reshape(-1,d)[:n]
    for ep in range(EPOCHS):
        idx=torch.randperm(n)
        for s in range(0,n,BATCH):
            j=idx[s:s+BATCH]
            loss=F_fn(nn_mse(Pr(E(Xtr[j])),E(Xn[j])))
            opt.zero_grad(); loss.backward(); opt.step()
    Ev=Enc(d); Ev.load_state_dict(E.state_dict()); Ev.eval()
    with torch.no_grad():
        Ztr=Ev(torch.tensor(F[:ntr].reshape(-1,d))).numpy()
        Zev=Ev(torch.tensor(F[ntr:].reshape(-1,d))).numpy()
    Ytr=P[:ntr].reshape(-1,2); Yev=P[ntr:].reshape(-1,2)
    A=np.concatenate([Ztr,np.ones((len(Ztr),1))],1); c,*_=np.linalg.lstsq(A,Ytr,rcond=None)
    Ae=np.concatenate([Zev,np.ones((len(Zev),1))],1)
    return r2(Ae@c,Yev)

# 避免变量名冲突
def nn_mse(a,b): return F.mse_loss(a,b)
def F_fn(x): return x

def main():
    X,P=make_data(); ntr=int(N_SEQ*0.75)
    res={}
    for mode in ['raw_cut','amp_cut','amp_multiscale']:
        Feat=features(X,mode)
        r=train_eval(Feat,P,ntr)
        res[mode]=r
        print(f'{mode:16s} 切碎+合成后 JEPA 解码物体位置 R2 = {r:.3f}',flush=True)
    # oracle: 多帧方差图质心
    oracle=[]
    for s in range(N_SEQ):
        for t in range(6,T):
            w=X[s,t-5:t+1].var(0)
            wg=np.clip(w-w.min(),0,None)+1e-9
            ys,xs=np.mgrid[0:GRID,0:GRID]
            oracle.append([(xs*wg).sum()/wg.sum(),(ys*wg).sum()/wg.sum()])
    oracle=np.array(oracle); truth=P[:,6:,:].reshape(-1,2)
    res['oracle']=r2(oracle,truth)
    print('oracle(多帧方差)                          R2 =',res['oracle'],flush=True)
    with open('../results/multiscale_cut_results.json','w') as f: json.dump(res,f,indent=2)
    print('\nDONE',json.dumps(res))

if __name__=='__main__': main()
