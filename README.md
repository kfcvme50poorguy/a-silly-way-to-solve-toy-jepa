# A Silly Way to Solve a Toy JEPA Problem

*Residual readout as an anti-collapse anchor in a 48×48 toy. Phone-built, NumPy-only.*

> **Status:** toy proof-of-concept. This is **not** a solution to JEPA, not a claim about general representation collapse, and not a peer-reviewed result. It is a small, reproducible mechanism demonstration.

## Origin: an observation, not a design

The method was not derived from an objective function. It began with an ordinary observation: against a stable background, the eye notices what moves. A fixed scene supplies a null hypothesis, and the deviation from it — the residual — is where the signal lives. The toy asks a single question: will a bottleneck trained only to predict the next latent still expose that deviation, or quietly bury it where a linear reader cannot reach?

In this 48×48 setting it buries it non-linearly. The position information survives, but is not linearly accessible; an explicit reverse readout restores it. In retrospect the mechanism is nearly trivial — which is what the "Silly" in the title refers to. It was recognised after the fact, by returning to the original observation, rather than designed in advance.

## TL;DR

In this toy, a shared bottleneck trained with next-latent prediction alone can keep target-position information but **hide it nonlinearly**. Adding an explicit reverse readout (a linear probe from the bottleneck to target position) makes the information linearly accessible and improves linearly decoded next-position prediction. In this setting, variance regularization alone does not do that.

The point is not that "forward + reverse" is a new idea. The point is to isolate the mechanism in a small, inspectable setting.

## Results

`residual_toy.py` builds a 48×48 smooth background with a 3×3 target moving on an elliptical track. Input is the residual `r = x − b`; the encoder has an 8-dimensional bottleneck; the forward objective is next-latent prediction with an EMA target encoder. The reverse readout is a linear position probe. Held-out sequences, 200 epochs:

| Variant | latent std | linear position R² | linear next-position RMSE |
|---|---:|---:|---:|
| `pred` (forward only) | 0.32 | 0.40 | 0.298 |
| `var` (forward + variance anchor) | 0.49 | 0.38 | 0.302 |
| `verify` (forward + position readout) | 0.60 | 0.9996 | 0.014 |
| `full` (forward + variance + readout) | 0.58 | 0.9995 | 0.014 |

Persistence baseline for next position: **0.031**.

Raw residual position probe: **R² = 1.000**. The issue is not signal absence; it is what the bottleneck exposes.

![Residual toy summary](residual_summary.png)

A useful negative diagnostic: in the 500-epoch `pred` run, linear R² was ≈0.63 while a quadratic-feature probe reached ≈0.975. Forward-only training did not collapse to a constant in this toy; it hid information nonlinearly. See [`residual_metrics_pred500.json`](residual_metrics_pred500.json).

### 5-seed check

`seed_sweep.py` repeats the full 200-epoch comparison with five data/initialisation seeds. Mean ± sample std:

| Variant | linear position R² | linear next-position RMSE |
|---|---:|---:|
| `pred` | 0.433 ± 0.147 | 0.285 ± 0.041 |
| `var` | 0.317 ± 0.288 | 0.309 ± 0.059 |
| `verify` | 0.9995 ± 0.0001 | 0.0141 ± 0.0007 |
| `full` | 0.9995 ± 0.0002 | 0.0141 ± 0.0008 |

The same separation is present for the quadratic-feature probe (linear R² for `pred` 0.956 ± 0.026, `var` 0.995 ± 0.004, `verify` / `full` ≈0.9997). So the main gap is not a one-seed artifact: `verify` / `full` are consistently near 1.0, while `pred` / `var` are much less linearly readable and also have high-variance nonlinear encodings.

![5-seed repeat](seed_sweep_summary.png)

## What this shows / does not show

**Shown in this toy:**
- The residual channel carries target-position information; the fixed background supplies a stable null hypothesis.
- Forward-only prediction can hide information nonlinearly rather than eliminate it.
- Explicit reverse readout makes that information linearly decodable and reduces linearly decoded next-position error.
- The representation compresses nuisance dimensions while retaining target readability (effective rank 7.56 → 5.31 in the 200-epoch table).

**Not shown / open:**
- Generalization to real images, clutter, noise, illumination/background drift, multiple objects, or scale.
- Label-free self-supervised verification: the position probe uses generated position labels.
- That the predictive (JEPA) loss is necessary: a verify-only ablation was not run.
- A full VICReg/BYOL/EMA baseline; the `var` control is a variance anchor only.
- 3D, rotation, or exact shape reconstruction.

## Companion: a stricter look at the boundary

A companion study in [`shadow-analysis/`](shadow-analysis/) examines this toy under a stricter reading. It shows that the moving target here is a *slow, predictable* variable, and that the reverse readout uses generated position labels — so the effect demonstrated is "making a predictable signal linearly readable," not "recovering an independent fast variable." That study maps out exactly when the trick holds and when it does not: under a constant carrier whose mean carries no signal, a label-free readout of the noise amplitude can recover motion at R² ≈ 0.93, while the forward-only objective is structurally blind to information encoded only in higher-order statistics. The two parts together separate *the mechanism works in this toy* from *where the toy stops being representative*.

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Main 200-epoch comparison (writes into results/residual_200/)
python3 residual_toy.py --epochs 200 --out-dir results/residual_200

# 500-epoch forward-only diagnostic
python3 residual_toy.py --epochs 500 --variants pred --out-dir results/residual_pred500

# 5-seed repeat of the 200-epoch comparison (writes seed_sweep_* in the repo root)
python3 seed_sweep.py --seeds 0 1 2 3 4 --epochs 200
```

The precomputed assets in the repository root were generated with the same scripts. The scripts use fixed seeds; no external dataset is required.

## Files

- [`residual_toy.py`](residual_toy.py) — main toy.
- [`seed_sweep.py`](seed_sweep.py) — five-seed repeat.
- [`residual_summary.png`](residual_summary.png) — main comparison figure.
- [`residual_metrics_200.json`](residual_metrics_200.json) — full 200-epoch metrics (seed 0).
- [`residual_metrics_pred500.json`](residual_metrics_pred500.json) — 500-epoch pred-only diagnostic.
- [`seed_sweep_metrics.json`](seed_sweep_metrics.json) — all per-seed metrics and aggregates.
- [`seed_sweep_summary.png`](seed_sweep_summary.png) — five-seed summary figure.
- [`requirements.txt`](requirements.txt) — NumPy and Matplotlib.
- [`LICENSE`](LICENSE) — MIT.

## What would be useful feedback

- A **label-free** reverse decoder (replace the position probe with self-supervised reconstruction/prediction).
- The missing **verify-only** ablation: is the forward predictive loss necessary for this effect?
- Comparisons against VICReg / BYOL / EMA-style anti-collapse baselines.
- Real RSL data with a fixed camera, clutter, background drift, and multiple objects.

## 中文速览

这是一个**玩具级**验证，不是通用 JEPA/GEPA 解法。只做正向预测时，目标位置信息还在，但会被 8 维瓶颈藏成非线性形式；加一个反向线性读出后，位置变成线性可读，线性解出的下一位置误差从 0.30 降到 0.014。5 个种子重复后，`verify`/`full` 的线性位置 R² 为 0.9995±0.0001，`pred`/`var` 仅为 0.43±0.15 / 0.32±0.29；差距不是单一 seed 造成的。

## License

MIT. See [`LICENSE`](LICENSE).
