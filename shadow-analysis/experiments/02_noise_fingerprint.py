"""
澄清后的机制：噪音指纹 -> 反推背景疏松度

用户意思：正向把 y 当噪音丢了；反向专门追踪这个"噪音指纹"的变化，
用它反推背景 b 的"疏松度"(波动幅度/结构参数)的变化，作为验证/锚点。

关键建模：
  疏松度 sigma_t : 慢变标量，控制背景 b 的波动幅度  b_{t+1} = rho*b_t + sigma_t*noise
  噪音指纹      : 被正向丢弃的 y_t（one-hot / 嵌入）
  反推任务      : 从 y_t 预测疏松度变化 dsigma_t = sigma_{t+1} - sigma_t

两个世界：
  反例世界 (coupled=False): y 与 b、sigma 完全独立  -> I(y; dsigma)=0
  耦合世界 (coupled=True) : P(y|sigma) 依赖 sigma    -> 噪音指纹真的携带背景信息

四个实验：
  V1 反例世界: 从 y 预测 dsigma 的 R^2
  V2 耦合世界: 从 y 预测 dsigma 的 R^2
  T1 反例世界: JEPA + 从 z 预测 dsigma 辅助loss, 探针预测 y 的准确率
  T2 耦合世界: 同上
"""
import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0); np.random.seed(0)
N_SEQ, SEQ_LEN = 400, 60
B_DIM, N_CLASS, X_Y_DIM, D_Z = 2, 10, 20, 16
EPOCHS, BATCH, LR, LAMBDA = 200, 512, 1.5e-3, 2.0


def make_world(coupled=False):
    ou = np.zeros((N_SEQ, SEQ_LEN))
    for s in range(N_SEQ):
        for t in range(1, SEQ_LEN):
            ou[s, t] = 0.97*ou[s, t-1] + 0.25*np.random.randn()
    sigma = 0.5 + 1.5/(1+np.exp(-ou))                     # 疏松度 ∈ [0.5, 2.0]

    b = np.zeros((N_SEQ, SEQ_LEN, B_DIM))
    for s in range(N_SEQ):
        for t in range(1, SEQ_LEN):
            b[s, t] = 0.9*b[s, t-1] + sigma[s, t]*0.3*np.random.randn(B_DIM)

    y = np.zeros((N_SEQ, SEQ_LEN), dtype=np.int64)
    if not coupled:
        y = np.random.randint(0, N_CLASS, (N_SEQ, SEQ_LEN))
    else:
        w = np.random.randn(N_CLASS)*1.0                   # 疏松度改变 y 的分布
        for s in range(N_SEQ):
            for t in range(SEQ_LEN):
                logits = w*sigma[s, t]
                p = np.exp(logits-logits.max()); p /= p.sum()
                y[s, t] = np.random.choice(N_CLASS, p=p)

    A = (np.random.randn(X_Y_DIM, N_CLASS)*0.7).astype(np.float32)
    xy = np.transpose(A[:, y], (1, 2, 0))
    x = np.concatenate([b, xy], axis=-1).astype(np.float32)
    return x, y, b, sigma


def to_pairs(x, y, sigma):
    xt = torch.tensor(x[:, :-1].reshape(-1, x.shape[-1]))
    xn = torch.tensor(x[:, 1:].reshape(-1, x.shape[-1]))
    yt = torch.tensor(y[:, :-1].reshape(-1))
    sig = sigma[:, 1:]                       # 逐时刻疏松度水平
    ds = torch.tensor(sig.reshape(-1).astype(np.float32))
    return xt, xn, yt, ds


# ---------- V1/V2: 噪音指纹(y) -> 疏松度变化(dsigma) 的可预测性 ----------
class Regression(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_CLASS, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, y1h): return self.net(y1h).squeeze(-1)

def verify(y_tr, ds_tr, y_ev, ds_ev):
    y1h_tr = F.one_hot(y_tr, N_CLASS).float()
    y1h_ev = F.one_hot(y_ev, N_CLASS).float()
    torch.manual_seed(3)
    m = Regression(); opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    for _ in range(400):
        l = F.mse_loss(m(y1h_tr), ds_tr); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():
        pred = m(y1h_ev)
        mse = F.mse_loss(pred, ds_ev).item()
        var = ds_ev.var().item()
        r2 = 1 - mse/var
    return round(r2, 4)


# ---------- T1/T2: 把反推目标写进 JEPA 训练, 看 y 能否被救回 ----------
class Encoder(nn.Module):
    def __init__(self):
        super().__init__(); self.net = nn.Sequential(nn.Linear(B_DIM+X_Y_DIM,128),nn.ReLU(),nn.Linear(128,D_Z))
    def forward(self, x): return self.net(x)
class Predictor(nn.Module):
    def __init__(self):
        super().__init__(); self.net = nn.Sequential(nn.Linear(D_Z,64),nn.ReLU(),nn.Linear(64,D_Z))
    def forward(self, z): return self.net(z)
class SigmaHead(nn.Module):
    def __init__(self):
        super().__init__(); self.net = nn.Sequential(nn.Linear(D_Z,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self, z): return self.net(z).squeeze(-1)
class Probe(nn.Module):
    def __init__(self):
        super().__init__(); self.lin = nn.Linear(D_Z, N_CLASS)
    def forward(self, z): return self.lin(z)

def var_reg(z): return F.relu(2.0-z.std(dim=0).sum()).pow(2)

def train_jepa(xt, xn, yt, ds, xv, yv, use_aux):
    torch.manual_seed(11)
    E = Encoder(); P = Predictor()
    Sig = SigmaHead() if use_aux else None
    params = list(E.parameters())+list(P.parameters())
    if Sig: params += list(Sig.parameters())
    opt = torch.optim.Adam(params, lr=LR)
    n = xt.shape[0]
    for ep in range(EPOCHS):
        idx = torch.randperm(n)
        for s in range(0, n, BATCH):
            j = idx[s:s+BATCH]
            zb, zn = E(xt[j]), E(xn[j])
            loss = F.mse_loss(P(zb), zn) + 0.05*var_reg(zb)
            if use_aux:
                loss = loss + LAMBDA*F.mse_loss(Sig(zb), ds[j])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        ztr, zev = E(xt), E(xv)
    probe = Probe(); po = torch.optim.Adam(probe.parameters(), lr=2e-3)
    for _ in range(300):
        l = F.cross_entropy(probe(ztr), yt); po.zero_grad(); l.backward(); po.step()
    with torch.no_grad():
        return round((probe(zev).argmax(1)==yv).float().mean().item()*100, 2)


def main():
    res = {}
    cut = int(N_SEQ*0.8)*SEQ_LEN

    for coupled, tag in [(False, 'counterex'), (True, 'coupled')]:
        x, y, b, sigma = make_world(coupled)
        xt, xn, yt, ds = to_pairs(x, y, sigma)
        # V: 噪音指纹反推疏松度
        res[tag+'_verify_r2'] = verify(yt[:cut], ds[:cut], yt[cut:], ds[cut:])
        print(tag, 'verify R2 =', res[tag+'_verify_r2'], flush=True)
        # T: 写进 JEPA 训练后 y 的探针准确率
        res[tag+'_jepa_noaux'] = train_jepa(xt[:cut], xn[:cut], yt[:cut], ds[:cut], xt[cut:], yt[cut:], False)
        res[tag+'_jepa_withaux'] = train_jepa(xt[:cut], xn[:cut], yt[:cut], ds[:cut], xt[cut:], yt[cut:], True)
        print(tag, 'jepa noaux =', res[tag+'_jepa_noaux'], ' withaux =', res[tag+'_jepa_withaux'], flush=True)

    with open('../results/noise_fingerprint_results.json','w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print('\nDONE', json.dumps(res, ensure_ascii=False))

if __name__ == '__main__':
    main()
