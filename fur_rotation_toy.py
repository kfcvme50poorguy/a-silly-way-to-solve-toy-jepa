#!/usr/bin/env python3
"""Phenomenological 2D toy: smooth opaque sphere pressed into a fur coat.

The sphere has no texture.  The fur is a dense field of visible hairs and is the
only readout.  A pressed sphere makes a radial dent; a spinning sphere adds a
tangential drag (sign depends on spin direction), making the visible hair field
chiral.  The readout is a scalar chirality score of the hairs in the contact
ring: zero for static, opposite signs for CW/CCW spin.

This is a deliberately simple constitutive model, not a contact-mechanics or
hair-elasticity solver.  It is meant to test the observability/readout idea.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle


R = 0.30                 # sphere radius in top view
HAIR_LEN = 0.075
NAP_ANGLE = np.pi / 2.0  # common fur nap
NAP_SIGMA = 0.45         # natural fur irregularity
CONTACT_LAMBDA = 0.14    # decay of contact influence outside the sphere edge
RING_HALF_WIDTH = 0.22   # detection ring outside the sphere
SPIN_TWIST = 0.80        # radians of hair twist at full spin
N_HAIR = 12000
N_TRIALS = 24


def sample_fur(rng, n=N_HAIR, domain=0.9):
    p = rng.uniform(-domain, domain, size=(n, 2))
    angle = NAP_ANGLE + rng.normal(0.0, NAP_SIGMA, size=n)
    d0 = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    return p, d0


def deform(p, d0, spin):
    """Blend the resting nap into a radial + tangential contact orientation."""
    r = np.linalg.norm(p, axis=1)
    radial = p / np.maximum(r, 1e-9)[:, None]
    tangent = np.stack([-radial[:, 1], radial[:, 0]], axis=1)
    w = np.exp(-np.maximum(r - R, 0.0) / CONTACT_LAMBDA)  # hidden under ball if r<R
    alpha = spin * SPIN_TWIST
    target = np.cos(alpha) * radial + np.sin(alpha) * tangent
    d = (1.0 - w)[:, None] * d0 + w[:, None] * target
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d, w, r


def chirality(p, d, r):
    """Mean tangential alignment of visible hairs in an annulus around the ball."""
    ring = (r > R + 0.005) & (r < R + RING_HALF_WIDTH)
    radial = p[ring] / r[ring, None]
    tangent = np.stack([-radial[:, 1], radial[:, 0]], axis=1)
    vals = np.sum(d[ring] * tangent, axis=1)
    return float(np.mean(vals)), ring


def draw_panel(ax, p, d, title):
    # Hair segments.
    ends = p + HAIR_LEN * d
    segs = np.stack([p, ends], axis=1)
    colors = np.tile(np.array([[0.20, 0.15, 0.10, 0.58]]), (len(p), 1))
    lc = LineCollection(segs, colors=colors, linewidths=0.38, zorder=1)
    lc.set_clip_on(True)
    ax.add_collection(lc)
    ax.set_facecolor("#d9c8a9")

    # Soft contact shadow / indentation; the ball itself is opaque and smooth.
    ax.add_patch(Circle((0, 0), R * 1.10, facecolor=(0, 0, 0, 0.10),
                        edgecolor="none", zorder=2))
    ax.add_patch(Circle((0, 0), R, facecolor="#4a4f58",
                        edgecolor="#17191e", linewidth=1.4, zorder=3))
    ax.add_patch(Circle((-R * 0.23, R * 0.23), R * 0.32,
                        facecolor=(1, 1, 1, 0.20), edgecolor="none", zorder=4))
    ax.set_xlim(-0.82, 0.82)
    ax.set_ylim(-0.82, 0.82)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11)


def main():
    out_dir = Path(__file__).resolve().parent
    rng = np.random.default_rng(0)
    p, d0 = sample_fur(rng)

    # One patch, three spin states.
    panels = []
    for spin, title in [(0.0, "static / no spin"),
                        (-1.0, "spin CW"),
                        (1.0, "spin CCW")]:
        d, w, r = deform(p, d0, spin)
        score, ring = chirality(p, d, r)
        panels.append((spin, title, d, score))
        print(f"{title:16s}  chirality={score:+.4f}  ring_hairs={int(ring.sum())}")

    # Multi-trial detection: static vs CW vs CCW.
    trials = []
    for t in range(N_TRIALS):
        p_t, d0_t = sample_fur(rng)
        row = {}
        for spin, key in [(0.0, "static"), (-1.0, "cw"), (1.0, "ccw")]:
            d_t, _, r_t = deform(p_t, d0_t, spin)
            row[key] = chirality(p_t, d_t, r_t)[0]
        trials.append(row)

    metrics = {}
    for key in ("static", "cw", "ccw"):
        vals = np.array([row[key] for row in trials])
        metrics[key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }
    print(json.dumps(metrics, indent=2))

    fig = plt.figure(figsize=(12, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.15])
    for i, (spin, title, d, score) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        draw_panel(ax, p, d, title)
        ax.text(0.03, 0.04, f"chirality = {score:+.2f}", transform=ax.transAxes,
                fontsize=9, color="#222222",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.75))

    ax = fig.add_subplot(gs[0, 3])
    means = [metrics[k]["mean"] for k in ("static", "cw", "ccw")]
    stds = [metrics[k]["std"] for k in ("static", "cw", "ccw")]
    ax.bar([0, 1, 2], means, yerr=stds, capsize=4,
           color=["#8d8d8d", "#4c72b0", "#dd8452"], edgecolor="black", linewidth=0.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["static", "CW", "CCW"])
    ax.set_ylabel("mean hair tangential alignment")
    ax.set_title(f"readout over {N_TRIALS} fur patches")
    ax.grid(axis="y", alpha=0.25)

    out = out_dir / "fur_results.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"Saved {out}")
    with open(out_dir / "fur_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
