"""
最贴合用户原意的机制验证：
  噪音指纹 = 时间窗口内 y 的统计特征（翻转率 flip rate = 噪音活跃度）
  背景疏松度 = 同窗口内 b 的波动幅度 sigma
  反推：从 flip rate 预测 sigma

反例世界: y 跨时间独立同分布 -> flip rate 恒 = 1-1/K = 0.9，与 sigma 无关 -> 反推必然失败(解析可证)
耦合世界: sigma 控制 flip rate -> 反推成立

这才是"用噪音指纹的变化反推背景疏松度的变化"的忠实实现。
"""
import json
import numpy as np

np.random.seed(0)
K = 10
N_WIN = 400
W = 40


def make_windows(coupled):
    flips = np.zeros(N_WIN)
    sigmas = np.zeros(N_WIN)
    for i in range(N_WIN):
        sigma = np.random.uniform(0.5, 2.0)
        if not coupled:
            p_change = 0.9                      # y 跨时间独立同分布 -> 恒定
        else:
            p_change = 0.25 + 0.65*(sigma-0.5)/1.5   # 疏松度越高, 标签跳变越频繁
        y = np.zeros(W, dtype=int)
        y[0] = np.random.randint(0, K)
        for t in range(1, W):
            if np.random.rand() < p_change:      # 跳变: 换新标签
                y[t] = np.random.randint(0, K)
            else:                                # 不跳变: 保持上一帧
                y[t] = y[t-1]
        flips[i] = np.mean(y[1:] != y[:-1])
        # 背景疏松度: sigma 控制 b 的波动幅度
        b = np.cumsum(sigma*np.random.randn(W))
        sigmas[i] = b.std()
    return flips, sigmas


def r2(x, y):
    # 用最小二乘线性拟合 x -> y 的 R^2
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    return 1 - np.sum((y-pred)**2)/np.sum((y-y.mean())**2)


res = {}
for coupled, tag in [(False,'counterex'), (True,'coupled')]:
    f, s = make_windows(coupled)
    res[tag+'_flip_std'] = round(float(f.std()), 4)
    res[tag+'_r2'] = round(float(r2(f, s)), 4)
    print(tag, 'flip均值=', round(f.mean(),3), 'flip标准差=', res[tag+'_flip_std'],
          ' -> 疏松度反推 R2 =', res[tag+'_r2'], flush=True)

with open('../results/window_fingerprint_results.json','w') as fp:
    json.dump(res, fp, indent=2, ensure_ascii=False)
print('\nDONE', json.dumps(res, ensure_ascii=False))
