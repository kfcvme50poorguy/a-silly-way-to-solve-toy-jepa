#!/usr/bin/env python3
"""Very small residual-JEPA toy: 48x48 smooth plane + 3x3 moving object.

The script is intentionally NumPy-only so it runs on the phone environment.
It compares:
  pred        : forward next-latent prediction only
  var         : forward prediction + variance anchor
  verify      : forward prediction + position readout anchor
  full        : forward prediction + variance + position readout
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


D = 48
PATCH = 3
TRACK_RX = 15.0
TRACK_RY = 11.0
TRACK_CX = 23.5
TRACK_CY = 23.5
DTHETA = 0.07
OBJ_ADD = 0.65


def make_background():
    yy, xx = np.mgrid[0:D, 0:D]
    b = (
        0.12
        + 0.08 * np.sin(2.0 * np.pi * xx / (D - 1))
        + 0.05 * np.cos(2.0 * np.pi * yy / (D - 1))
        + 0.04 * xx / (D - 1)
    )
    return b.astype(np.float32)


BACKGROUND = make_background()


def pos_label(cx, cy):
    """Normalise a patch centre to roughly [-1, 1]."""
    return np.array(
        [(cx - (D - 1) / 2.0) / (D / 2.0),
         (cy - (D - 1) / 2.0) / (D / 2.0)],
        dtype=np.float32,
    )


def generate_data(num_seq=64, seq_len=16, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    frames = []
    residuals = []
    positions = []
    seq_ids = []
    phases = []

    for s in range(num_seq):
        theta0 = rng.uniform(0.0, 2.0 * np.pi)
        for t in range(seq_len):
            phase = theta0 + t * DTHETA
            cx = TRACK_CX + TRACK_RX * np.cos(phase)
            cy = TRACK_CY + TRACK_RY * np.sin(phase)
            icx = int(round(cx))
            icy = int(round(cy))
            patch = np.zeros((D, D), dtype=np.float32)
            patch[icy - PATCH // 2: icy + PATCH // 2 + 1,
                  icx - PATCH // 2: icx + PATCH // 2 + 1] = OBJ_ADD
            if noise > 0:
                patch += rng.normal(0.0, noise, size=(D, D)).astype(np.float32)
            img = np.clip(BACKGROUND + patch, 0.0, 1.0).astype(np.float32)
            residuals.append(patch.ravel())
            frames.append(img.ravel())
            positions.append(pos_label(icx, icy))
            seq_ids.append(s)
            phases.append(phase)

    frames = np.stack(frames)
    residuals = np.stack(residuals)
    positions = np.stack(positions).astype(np.float32)
    seq_ids = np.asarray(seq_ids)
    phases = np.asarray(phases)

    train_seqs = set(range(0, num_seq, 5))
    # Hold out every fifth sequence; the rest is training.
    train_mask = np.array([s not in train_seqs for s in seq_ids])
    test_mask = ~train_mask
    return {
        "frames": frames,
        "residuals": residuals,
        "positions": positions,
        "seq_ids": seq_ids,
        "phases": phases,
        "train_mask": train_mask,
        "test_mask": test_mask,
    }


def make_transitions(data, mask_name):
    mask = data[mask_name]
    frames = data["residuals"]
    idx_t = []
    idx_n = []
    for i in range(len(frames) - 1):
        if mask[i] and mask[i + 1] and data["seq_ids"][i] == data["seq_ids"][i + 1]:
            idx_t.append(i)
            idx_n.append(i + 1)
    return np.asarray(idx_t), np.asarray(idx_n)


def init_mlp(rng, in_dim, hidden, latent):
    scale1 = np.sqrt(2.0 / (in_dim + hidden))
    scale2 = np.sqrt(2.0 / (hidden + latent))
    return {
        "W1": (rng.normal(0.0, scale1, (hidden, in_dim))).astype(np.float32),
        "b1": np.zeros(hidden, dtype=np.float32),
        "W2": (rng.normal(0.0, scale2, (latent, hidden))).astype(np.float32),
        "b2": np.zeros(latent, dtype=np.float32),
    }


def init_predictor(rng, latent, hidden=32):
    scale1 = np.sqrt(2.0 / (latent + hidden))
    scale2 = np.sqrt(2.0 / (hidden + latent))
    return {
        "P1": (rng.normal(0.0, scale1, (hidden, latent))).astype(np.float32),
        "pb1": np.zeros(hidden, dtype=np.float32),
        "P2": (rng.normal(0.0, scale2, (latent, hidden))).astype(np.float32),
        "pb2": np.zeros(latent, dtype=np.float32),
    }


def init_probe(rng, latent):
    return {
        "Wp": (rng.normal(0.0, 0.01, (2, latent))).astype(np.float32),
        "bp": np.zeros(2, dtype=np.float32),
    }


def encoder_forward(params, x):
    z1 = x @ params["W1"].T + params["b1"]
    h = np.tanh(z1)
    z2 = h @ params["W2"].T + params["b2"]
    c = np.tanh(z2)
    return c, {"x": x, "h": h, "c": c}


def predictor_forward(params, c):
    p1 = c @ params["P1"].T + params["pb1"]
    hp = np.tanh(p1)
    out = hp @ params["P2"].T + params["pb2"]
    return out, {"c": c, "hp": hp}


def probe_forward(params, c):
    return c @ params["Wp"].T + params["bp"]


def encoder_backward(params, cache, grad_c):
    c = cache["c"]
    h = cache["h"]
    x = cache["x"]
    dz2 = grad_c * (1.0 - c * c)
    gW2 = dz2.T @ h
    gb2 = dz2.sum(axis=0)
    dh = dz2 @ params["W2"]
    dz1 = dh * (1.0 - h * h)
    gW1 = dz1.T @ x
    gb1 = dz1.sum(axis=0)
    return {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}


def predictor_backward(params, cache, grad_out):
    c = cache["c"]
    hp = cache["hp"]
    gP2 = grad_out.T @ hp
    gpb2 = grad_out.sum(axis=0)
    g_hp = grad_out @ params["P2"]
    dz1 = g_hp * (1.0 - hp * hp)
    gP1 = dz1.T @ c
    gpb1 = dz1.sum(axis=0)
    gc = dz1 @ params["P1"]
    return {"P1": gP1, "pb1": gpb1, "P2": gP2, "pb2": gpb2}, gc


def probe_backward(c, grad_out):
    return {"Wp": grad_out.T @ c, "bp": grad_out.sum(axis=0)}


def ema_update(target, source, tau=0.95):
    for k in target:
        target[k] *= tau
        target[k] += (1.0 - tau) * source[k]


def poly2_features(c):
    """Quadratic expansion, used only as a diagnostic for nonlinear readability."""
    n, d = c.shape
    feats = [np.ones((n, 1), dtype=c.dtype), c]
    for i in range(d):
        for j in range(i, d):
            feats.append((c[:, i] * c[:, j])[:, None])
    return np.concatenate(feats, axis=1)


def ridge_probe(train_c, train_pos, test_c, test_pos, ridge=1e-2, features=None):
    """Fit a linear probe on frozen features, then report test error."""
    if features is not None:
        train_c = features(train_c)
        test_c = features(test_c)
    Xtr = np.concatenate([train_c, np.ones((len(train_c), 1), dtype=train_c.dtype)], axis=1)
    Xte = np.concatenate([test_c, np.ones((len(test_c), 1), dtype=test_c.dtype)], axis=1)
    xtx = Xtr.T @ Xtr
    reg = ridge * np.eye(xtx.shape[0], dtype=xtx.dtype)
    reg[-1, -1] = 0.0
    w = np.linalg.solve(xtx + reg, Xtr.T @ train_pos)
    pred = Xte @ w
    rmse = float(np.sqrt(np.mean((pred - test_pos) ** 2)))
    ss_res = float(np.sum((pred - test_pos) ** 2))
    ss_tot = float(np.sum((test_pos - test_pos.mean(axis=0)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return rmse, r2


def effective_rank(c):
    cc = c.astype(np.float64) - c.mean(axis=0, keepdims=True)
    # A collapsed constant has zero variance; return 0 explicitly.
    if np.max(np.abs(cc)) < 1e-12:
        return 0.0
    s = np.linalg.svd(cc, compute_uv=False)
    s = s[s > 1e-9]
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p + 1e-12))))


class Adam:
    def __init__(self, params, lr=1e-3):
        self.lr = lr
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads, weight_decay=0.0):
        self.t += 1
        for k in params:
            g = grads[k]
            if weight_decay:
                g = g + weight_decay * params[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
            mhat = self.m[k] / (1.0 - 0.9 ** self.t)
            vhat = self.v[k] / (1.0 - 0.999 ** self.t)
            params[k] -= self.lr * mhat / (np.sqrt(vhat) + 1e-8)


def train_variant(data, args, name, use_var, use_verify, seed=0):
    rng = np.random.default_rng(seed)
    enc = init_mlp(rng, D * D, args.hidden, args.latent)
    target = {k: v.copy() for k, v in enc.items()}
    pred = init_predictor(rng, args.latent, args.pred_hidden)
    probe = init_probe(rng, args.latent)

    all_params = {**{f"e.{k}": v for k, v in enc.items()},
                  **{f"p.{k}": v for k, v in pred.items()},
                  **{f"r.{k}": v for k, v in probe.items()}}
    # Keep aliases so we can pass the dictionaries to the optimiser.
    enc_keys = [f"e.{k}" for k in enc]
    pred_keys = [f"p.{k}" for k in pred]
    probe_keys = [f"r.{k}" for k in probe]
    opt = Adam(all_params, lr=args.lr)

    tr_t, tr_n = make_transitions(data, "train_mask")
    if len(tr_t) == 0:
        raise RuntimeError("No training transitions; check sequence split.")

    train_frames = data["residuals"][data["train_mask"]]
    train_pos = data["positions"][data["train_mask"]]
    test_frames = data["residuals"][data["test_mask"]]
    test_pos = data["positions"][data["test_mask"]]

    t0 = time.time()
    history = []
    for epoch in range(args.epochs):
        perm = rng.permutation(len(tr_t))
        ep_pred = 0.0
        ep_probe = 0.0
        ep_var = 0.0
        n_batches = 0
        for start in range(0, len(perm), args.batch):
            batch_ids = perm[start:start + args.batch]
            it = tr_t[batch_ids]
            in_ = tr_n[batch_ids]
            x = data["residuals"][it]
            xn = data["residuals"][in_]
            pos = data["positions"][it]
            B = len(x)

            c, cache = encoder_forward(enc, x)
            c_target, _ = encoder_forward(target, xn)
            c_pred, pred_cache = predictor_forward(pred, c)
            pos_pred = probe_forward(probe, c)

            diff = c_pred - c_target
            loss_pred = float(np.mean(diff * diff))
            grad_c_pred = (2.0 / diff.size) * diff
            gp, gc_pred = predictor_backward(pred, pred_cache, grad_c_pred)

            # Position readout anchor (if enabled).
            pdiff = pos_pred - pos
            loss_probe = float(np.mean(pdiff * pdiff))
            grad_pos = (2.0 / pdiff.size) * pdiff
            gr = probe_backward(c, grad_pos)
            gc_probe = grad_pos @ probe["Wp"]

            # Variance anchor (VICReg-style hinge on per-dimension std).
            loss_var = 0.0
            gc_var = np.zeros_like(c)
            if use_var:
                mean_c = c.mean(axis=0, keepdims=True)
                centered = c - mean_c
                var = np.mean(centered * centered, axis=0) + 1e-8
                std = np.sqrt(var)
                hinge = np.maximum(0.0, args.target_std - std)
                loss_var = float(np.mean(hinge))
                active = (hinge > 0).astype(c.dtype)
                g_std = -(active / args.latent)
                gc_var = g_std[None, :] * centered / (B * std[None, :])

            grad_c = gc_pred
            if use_verify:
                grad_c = grad_c + args.verify_weight * gc_probe
            if use_var:
                grad_c = grad_c + args.var_weight * gc_var

            ge = encoder_backward(enc, cache, grad_c)
            # Weight decay is handled in Adam.step; no explicit L2 in loss.
            grads = {}
            for k in enc:
                grads[f"e.{k}"] = ge[k]
            for k in pred:
                grads[f"p.{k}"] = gp[k]
            for k in probe:
                grads[f"r.{k}"] = gr[k] if use_verify else np.zeros_like(probe[k])
            # Clip global gradient norm for stability.
            norm_sq = sum(float(np.sum(v * v)) for v in grads.values())
            clip = 5.0
            scale = min(1.0, clip / (math.sqrt(norm_sq) + 1e-8))
            for k in grads:
                grads[k] *= scale
            opt.step(all_params, grads, weight_decay=args.weight_decay)
            ema_update(target, enc, tau=args.ema)

            ep_pred += loss_pred
            ep_probe += loss_probe
            ep_var += loss_var
            n_batches += 1

        if (epoch + 1) % args.print_every == 0 or epoch == 0:
            history.append({
                "epoch": epoch + 1,
                "loss_pred": ep_pred / n_batches,
                "loss_probe": ep_probe / n_batches,
                "loss_var": ep_var / n_batches,
            })
            print(f"[{name}] epoch {epoch+1:4d} pred={ep_pred/n_batches:.5f} "
                  f"probe={ep_probe/n_batches:.5f} var={ep_var/n_batches:.4f} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)

    c_tr, _ = encoder_forward(enc, train_frames)
    c_te, _ = encoder_forward(enc, test_frames)
    stds = c_te.std(axis=0)
    erank = effective_rank(c_te)
    probe_rmse, probe_r2 = ridge_probe(c_tr.astype(np.float64),
                                       train_pos.astype(np.float64),
                                       c_te.astype(np.float64),
                                       test_pos.astype(np.float64))
    probe_rmse_quad, probe_r2_quad = ridge_probe(
        c_tr.astype(np.float64), train_pos.astype(np.float64),
        c_te.astype(np.float64), test_pos.astype(np.float64),
        features=poly2_features,
    )

    # Persistent prediction baseline: use the current position as the next one.
    test_t, test_n = make_transitions(data, "test_mask")
    if len(test_t) > 0:
        pos_next = data["positions"][test_n]
        pos_cur = data["positions"][test_t]
        persist_rmse = float(np.sqrt(np.mean((pos_cur - pos_next) ** 2)))
        # Fit the frozen linear position readout on train frames.
        Xtr = np.concatenate([c_tr.astype(np.float64),
                              np.ones((len(c_tr), 1))], axis=1)
        xtx = Xtr.T @ Xtr
        reg = 1e-2 * np.eye(xtx.shape[0])
        reg[-1, -1] = 0.0
        w = np.linalg.solve(xtx + reg, Xtr.T @ train_pos.astype(np.float64))
        # Transition-specific latent prediction error.
        x_te_t = data["residuals"][test_t]
        c_te_t, _ = encoder_forward(enc, x_te_t)
        c_te_n, _ = encoder_forward(enc, data["residuals"][test_n])
        cp_te, _ = predictor_forward(pred, c_te_t)
        latent_pred_mse = float(np.mean((cp_te - c_te_n) ** 2))
        latent_persist_mse = float(np.mean((c_te_t - c_te_n) ** 2))
        # Decode predicted positions from predicted latents.
        Xpred = np.concatenate([cp_te.astype(np.float64),
                                np.ones((len(cp_te), 1))], axis=1)
        decoded_next = Xpred @ w
        pred_pos_rmse = float(np.sqrt(np.mean((decoded_next - pos_next.astype(np.float64)) ** 2)))
    else:
        persist_rmse = float("nan")
        latent_pred_mse = float("nan")
        latent_persist_mse = float("nan")
        pred_pos_rmse = float("nan")

    result = {
        "name": name,
        "use_var": use_var,
        "use_verify": use_verify,
        "epochs": args.epochs,
        "hidden": args.hidden,
        "latent": args.latent,
        "latent_std_mean": float(stds.mean()),
        "latent_std_min": float(stds.min()),
        "effective_rank": erank,
        "probe_rmse": probe_rmse,
        "probe_r2": probe_r2,
        "probe_rmse_quad": probe_rmse_quad,
        "probe_r2_quad": probe_r2_quad,
        "persistence_pos_rmse": persist_rmse,
        "pred_pos_rmse": pred_pos_rmse,
        "latent_pred_mse": latent_pred_mse,
        "latent_persist_mse": latent_persist_mse,
        "history": history,
    }
    return result, enc, pred, c_te, test_pos, (decoded_next if len(test_t) else None)


def plot_results(results, data, outputs, args):
    """Plot sample frames, trajectories, and collapse metrics."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(10, 7), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15])

    ax = fig.add_subplot(gs[0, 0])
    sample_idx = np.where(data["train_mask"])[0][:3]
    imgs = [data["residuals"][i].reshape(D, D) for i in sample_idx]
    ax.imshow(np.clip(np.concatenate(imgs, axis=1), 0.0, 1.0),
              cmap="gray", vmin=0.0, vmax=1.0)
    ax.set_title("residual frames 0,1,2 (3x3 target)")
    ax.axis("off")

    ax = fig.add_subplot(gs[0, 1])
    names = [r["name"] for r in results]
    std_mean = [r["latent_std_mean"] for r in results]
    ax.bar(np.arange(len(names)), std_mean, color="#4c72b0")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("mean per-dim std")
    ax.set_title("collapse check: latent spread")
    ax.grid(axis="y", alpha=0.25)

    ax = fig.add_subplot(gs[1, 0])
    ax.plot([r["probe_r2"] for r in results], marker="o", label="position R²")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("held-out R²")
    ax.set_title("position readability from frozen latent")
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot([r["pred_pos_rmse"] for r in results], marker="s", color="tab:red",
             label="next-pos RMSE")
    ax2.set_ylabel("RMSE (normalised)")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="upper left", fontsize=8)

    ax = fig.add_subplot(gs[1, 1])
    test_idx = np.where(data["test_mask"])[0]
    true = data["positions"][test_idx]
    ax.scatter(true[:, 0], true[:, 1], s=10, alpha=0.55, label="true (test frames)")
    if "full" in outputs:
        enc = outputs["full"]["enc"]
        c_tr, _ = encoder_forward(enc, data["residuals"][data["train_mask"]])
        c_te, _ = encoder_forward(enc, data["residuals"][data["test_mask"]])
        Xtr = np.concatenate([c_tr.astype(np.float64),
                              np.ones((len(c_tr), 1))], axis=1)
        xtx = Xtr.T @ Xtr
        reg = 1e-2 * np.eye(xtx.shape[0])
        reg[-1, -1] = 0.0
        w = np.linalg.solve(
            xtx + reg,
            Xtr.T @ data["positions"][data["train_mask"]].astype(np.float64),
        )
        Xte = np.concatenate([c_te.astype(np.float64),
                              np.ones((len(c_te), 1))], axis=1)
        decoded = Xte @ w
        ax.scatter(decoded[:, 0], decoded[:, 1], s=8, marker="x",
                   color="tab:orange", label="decoded (full)")
    ax.set_xlabel("x (normalised)")
    ax.set_ylabel("y (normalised)")
    ax.set_title("test trajectory")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.savefig(out_dir / "summary.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--latent", type=int, default=8)
    parser.add_argument("--pred-hidden", type=int, default=32)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--ema", type=float, default=0.95)
    parser.add_argument("--var-weight", type=float, default=1.0)
    parser.add_argument("--verify-weight", type=float, default=1.0)
    parser.add_argument("--target-std", type=float, default=0.35)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--seqs", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--variants", nargs="+",
                        default=["pred", "var", "verify", "full"],
                        choices=["pred", "var", "verify", "full"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--out-dir", type=str,
                        default=str(Path(__file__).resolve().parent / "results"))
    args = parser.parse_args()

    print("background range:", float(BACKGROUND.min()), float(BACKGROUND.max()))
    data = generate_data(num_seq=args.seqs, seq_len=args.seq_len,
                         seed=args.seed, noise=args.noise)
    print("frames:", data["frames"].shape,
          "train:", int(data["train_mask"].sum()),
          "test:", int(data["test_mask"].sum()))

    settings = {
        "pred": (False, False),
        "var": (True, False),
        "verify": (False, True),
        "full": (True, True),
    }
    results = []
    outputs = {}
    for i, name in enumerate(args.variants):
        use_var, use_verify = settings[name]
        print(f"\n=== variant {name} (var={use_var}, verify={use_verify}) ===", flush=True)
        res, enc, pred, c_te, test_pos, decoded = train_variant(
            data, args, name, use_var, use_verify, seed=args.seed + 100 * i
        )
        results.append(res)
        outputs[name] = {"enc": enc, "pred": pred, "c_test": c_te,
                         "test_pos": test_pos, "decoded_next": decoded}
        print(json.dumps({k: v for k, v in res.items() if k != "history"},
                         ensure_ascii=False, indent=2), flush=True)

    plot_results(results, data, outputs, args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {out_dir/'metrics.json'} and {out_dir/'summary.png'}")


if __name__ == "__main__":
    main()
