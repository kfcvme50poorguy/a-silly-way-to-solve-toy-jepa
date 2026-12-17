#!/usr/bin/env python3
"""Repeat the 48x48 residual toy with several data/init seeds."""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import residual_toy as rt


VARIANTS = {
    "pred": (False, False),
    "var": (True, False),
    "verify": (False, True),
    "full": (True, True),
}
VARIANT_ORDER = ["pred", "var", "verify", "full"]
METRICS = [
    "latent_std_mean",
    "effective_rank",
    "probe_r2",
    "probe_r2_quad",
    "pred_pos_rmse",
    "latent_pred_mse",
    "latent_persist_mse",
]


def config(epochs, out_dir, seed):
    return SimpleNamespace(
        epochs=epochs,
        hidden=48,
        latent=8,
        pred_hidden=32,
        batch=64,
        lr=1e-3,
        weight_decay=1e-5,
        ema=0.95,
        var_weight=1.0,
        verify_weight=1.0,
        target_std=0.35,
        noise=0.0,
        seqs=64,
        seq_len=16,
        seed=seed,
        print_every=100000,
        out_dir=str(out_dir),
        variants=VARIANT_ORDER,
    )


def summarize(runs):
    out = {}
    for name in VARIANT_ORDER:
        rows = [r["metrics"] for r in runs if r["variant"] == name]
        if not rows:
            continue
        out[name] = {}
        for metric in METRICS:
            vals = np.array([row[metric] for row in rows], dtype=float)
            out[name][metric] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "values": [float(v) for v in vals],
            }
    return out


def plot(summary, seeds, out_path):
    names = [n for n in VARIANT_ORDER if n in summary]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)

    for ax, metric, title, ylabel in [
        (axes[0], "probe_r2", "linear position readout", "held-out R²"),
        (axes[1], "pred_pos_rmse", "linear next-position prediction", "RMSE (normalised)"),
    ]:
        means = [summary[n][metric]["mean"] for n in names]
        stds = [summary[n][metric]["std"] for n in names]
        ax.bar(x, means, yerr=stds, capsize=4,
               color=["#8d8d8d", "#4c72b0", "#55a868", "#c44e52"][:len(names)],
               edgecolor="black", linewidth=0.6, alpha=0.9)
        for i, n in enumerate(names):
            vals = summary[n][metric]["values"]
            jitter = 0.04 * np.linspace(-1, 1, len(vals)) if len(vals) > 1 else [0.0]
            ax.scatter(np.full(len(vals), i) + np.array(jitter), vals,
                       s=18, color="black", zorder=4, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.axhline(0, color="black", linewidth=0.6)

    fig.suptitle(f"{len(seeds)} seeds (data + initialisation); bars = mean ± std")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--variants", nargs="+", choices=VARIANT_ORDER,
                        default=VARIANT_ORDER)
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    t0 = time.time()
    for seed in args.seeds:
        data = rt.generate_data(num_seq=64, seq_len=16, seed=seed, noise=0.0)
        for name in args.variants:
            use_var, use_verify = VARIANTS[name]
            idx = VARIANT_ORDER.index(name)
            t = time.time()
            res, *_ = rt.train_variant(
                data, config(args.epochs, out_dir, seed), name,
                use_var, use_verify, seed=seed + 100 * idx,
            )
            metrics = {k: res[k] for k in METRICS}
            runs.append({
                "seed": seed,
                "variant": name,
                "metrics": metrics,
            })
            print(f"[seed {seed}] {name}: R2={metrics['probe_r2']:.4f} "
                  f"next_rmse={metrics['pred_pos_rmse']:.4f} "
                  f"({time.time()-t:.1f}s)", flush=True)
            partial = {
                "seeds": args.seeds,
                "epochs": args.epochs,
                "variants": args.variants,
                "runs": runs,
                "summary": summarize(runs),
            }
            with open(out_dir / "seed_sweep_metrics.json", "w", encoding="utf-8") as f:
                json.dump(partial, f, ensure_ascii=False, indent=2)

    summary = summarize(runs)
    payload = {
        "seeds": args.seeds,
        "epochs": args.epochs,
        "variants": args.variants,
        "metrics": METRICS,
        "runs": runs,
        "summary": summary,
    }
    with open(out_dir / "seed_sweep_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    plot(summary, args.seeds, out_dir / "seed_sweep_summary.png")
    print(f"Done in {time.time()-t0:.1f}s -> {out_dir/'seed_sweep_metrics.json'}")


if __name__ == "__main__":
    main()
