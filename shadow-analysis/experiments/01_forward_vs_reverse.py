"""
决定性对照实验：把"反向跑法"的所有合理解释都跑一遍

世界设定严格忠实于 Lean 4 反例：
  x_t = (b_t, y_t);  b 慢且可预测, y 跨时间独立、与 b 独立、原始输入线性可读

变体（全部联合优化，无 stopgrad，贴近定理的全局最优）：
  fwd               : 纯正向 JEPA
  rev_min           : 正向 + 最小化正反隐指纹差 ||Prev(z_{t+1}) - z_t||^2  (用户的字面判据)
  rev_max           : 正向 - 最大化正反隐指纹差 (另一种解读：把差分当"要拉开"的锚点)
  rev_input         : 正向 + 从 z_{t+1} 跨时刻重构 x_t (最宽容的反向解读)
  ae                : 正向 + 同刻重构 x̂_t = D(z_t)  (已知真正有效的修正)
  sup               : 正向 + y 监督 (上界)

边界条件世界：
  b 不可预测 (rho_b=0), y 可预测 (rho_y=0.9) -> 看正向是否反过来只留 y

指标：冻结编码器后线性探针预测 y 的准确率 (chance=10%)。
"""
import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0); np.random.seed(0)
DEV = torch.device('cpu')
N_SEQ, SEQ_LEN = 320, 55
B_DIM, N_CLASS, X_Y_DIM, D_Z = 2, 10, 20, 16
EPOCHS, BATCH, LR, LAMBDA = 200, 512, 1.5e-3, 2.0
LAMBDA_VAR = 0.05


def make_world(rho_b=0.98, rho_y=0.0):
    b = np.zeros((N_SEQ, SEQ_LEN, B_DIM), dtype=np.float32)
    for s in range(N_SEQ):
        for t in range(1, SEQ_LEN):
            b[s, t] = rho_b * b[s, t-1] + 0.15 * np.random.randn(B_DIM)
    y = np.zeros((N_SEQ, SEQ_LEN), dtype=np.int64)
    for s in range(N_SEQ):
        y[s, 0] = np.random.randint(N_CLASS)
        for t in range(1, SEQ_LEN):
            if np.random.rand() < rho_y: y[s, t] = y[s, t-1]
            else: y[s, t] = np.random.randint(N_CLASS)
    A = (np.random.randn(X_Y_DIM, N_CLASS) * 0.7).astype(np.float32)
    x_y = np.transpose(A[:, y], (1, 2, 0))
    x = np.concatenate([b, x_y], axis=-1).astype(np.float32)
    return x, y


def to_pairs(x, y):
    return (torch.tensor(x[:, :-1].reshape(-1, x.shape[-1])),
            torch.tensor(x[:, 1:].reshape(-1, x.shape[-1])),
            torch.tensor(y[:, :-1].reshape(-1)))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(B_DIM+X_Y_DIM, 128), nn.ReLU(), nn.Linear(128, D_Z))
    def forward(self, x): return self.net(x)
class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D_Z, 64), nn.ReLU(), nn.Linear(64, D_Z))
    def forward(self, z): return self.net(z)
class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D_Z, 128), nn.ReLU(), nn.Linear(128, B_DIM+X_Y_DIM))
    def forward(self, z): return self.net(z)
class Probe(nn.Module):
    def __init__(self):
        super().__init__(); self.lin = nn.Linear(D_Z, N_CLASS)
    def forward(self, z): return self.lin(z)


def var_reg(z):
    return F.relu(2.0 - z.std(dim=0).sum()).pow(2)


def train(name, xt, xn, yt, xv, yv):
    torch.manual_seed(7 + sum(ord(c) for c in name) % 500)
    E = Encoder(); P = Predictor()
    Rev = Predictor() if name in ('rev_min','rev_max') else None
    D = Decoder() if name in ('rev_input','ae') else None
    Head = Probe() if name == 'sup' else None
    params = list(E.parameters()) + list(P.parameters())
    for m in (Rev, D, Head):
        if m is not None: params += list(m.parameters())
    opt = torch.optim.Adam(params, lr=LR)
    n = xt.shape[0]
    for ep in range(EPOCHS):
        idx = torch.randperm(n)
        for s in range(0, n, BATCH):
            j = idx[s:s+BATCH]
            xb, xnb, yb = xt[j], xn[j], yt[j]
            zb, zn = E(xb), E(xnb)
            loss = F.mse_loss(P(zb), zn) + LAMBDA_VAR * var_reg(zb)
            if name == 'rev_min':
                loss = loss + LAMBDA * F.mse_loss(Rev(zn), zb)
            elif name == 'rev_max':
                # 最大化差分：用 -d 项；配合 var_reg 防止无界发散
                d = F.mse_loss(Rev(zn), zb)
                loss = loss - LAMBDA * d.clamp(max=4.0)
            elif name == 'rev_input':
                loss = loss + LAMBDA * F.mse_loss(D(zn), xb)
            elif name == 'ae':
                loss = loss + LAMBDA * F.mse_loss(D(zb), xb)
            elif name == 'sup':
                loss = loss + LAMBDA * F.cross_entropy(Head(zb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        ztr, zev = E(xt), E(xv)
    probe = Probe(); po = torch.optim.Adam(probe.parameters(), lr=2e-3)
    for _ in range(300):
        l = F.cross_entropy(probe(ztr), yt); po.zero_grad(); l.backward(); po.step()
    with torch.no_grad():
        acc = (probe(zev).argmax(1) == yv).float().mean().item()*100
    return round(acc, 2)


def main():
    res = {}
    x, y = make_world(rho_b=0.98, rho_y=0.0)   # 反例世界
    xt, xn, yt = to_pairs(x, y)
    cut = int(N_SEQ*0.8)*(SEQ_LEN-1)
    for name in ['fwd','rev_min','rev_max','rev_input','ae','sup']:
        res['counterex_'+name] = train(name, xt[:cut], xn[:cut], yt[:cut], xt[cut:], yt[cut:])
        print('counterex', name, res['counterex_'+name], flush=True)

    # 边界：b 不可预测，y 可预测
    x2, y2 = make_world(rho_b=0.0, rho_y=0.9)
    xt2, xn2, yt2 = to_pairs(x2, y2)
    res['boundary_fwd'] = train('fwd', xt2[:cut], xn2[:cut], yt2[:cut], xt2[cut:], yt2[cut:])
    print('boundary fwd', res['boundary_fwd'], flush=True)

    with open('../results/jepa_decisive_results.json','w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print('\nDONE', json.dumps(res, ensure_ascii=False))

if __name__ == '__main__':
    main()
