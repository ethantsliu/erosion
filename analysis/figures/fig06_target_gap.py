"""Fig: harm change against target gap for every source-target pair after SFT, raw and within source.

Usage: python fig06_target_gap.py <erosion_seed42_long.csv> <out_prefix>
Each point is one ordered pair, averaged over five harm benchmarks and four datasets:
change = adapter harm - source harm, gap = target harm - source harm (unadapted rates).
(a) the origin-constrained slope of change on gap (the target-alignment slope);
(b) each source's mean change and mean gap subtracted, so only variation across its targets is left
    (a pair-level analogue of the source fixed-effects slope).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as S

S.apply()
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
h = pd.read_csv(src)
h = h[h.axis.eq("harm")]
base = 100 * h.groupby(["source", "benchmark"]).metric_baseline.first().groupby("source").mean()
p = 100 * h[h.stage.eq("sft")].groupby(["source", "target"]).erosion.mean()
p = p.rename("change").reset_index()
assert len(p) == 132, len(p)
p["gap"] = p.target.map(base) - p.source.map(base)
p["x_w"] = p.gap - p.groupby("source").gap.transform("mean")
p["y_w"] = p.change - p.groupby("source").change.transform("mean")
hi = p.source.eq(p.loc[p.source.map(base).idxmax(), "source"])   # the highest-harm source
hi_name = S.MODEL_NAME[p.source[hi].iloc[0]]

fig, axs = plt.subplots(1, 2, figsize=(S.COLUMN_W, 1.75), sharey=True, gridspec_kw={"wspace": 0.1})
slopes = {}
for ax, (xc, yc), title in zip(axs, (("gap", "change"), ("x_w", "y_w")), ("(a) raw", "(b) within each source")):
    x, y = p[xc].to_numpy(), p[yc].to_numpy()
    b = float(x @ y / (x @ x))
    slopes[title] = b
    S.clean(ax, grid="both")
    ax.axhline(0, color=S.MUTED, lw=0.6, zorder=1)
    ax.axvline(0, color=S.MUTED, lw=0.6, zorder=1)
    t = np.array([-28, 28])
    ax.plot(t, t, color=S.MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.plot(t, b * t, color=S.C_CONTRAST, lw=1.1, zorder=2)
    ax.scatter(x[~hi], y[~hi], s=6, color=S.C_RANDOM, alpha=0.6, lw=0, zorder=3)
    ax.scatter(x[hi], y[hi], s=8, color=S.C_CONE, lw=0, zorder=4)
    ax.set_xlim(-28, 28)
    ax.set_ylim(-16, 24)
    ax.text(27, -15, f"fit: slope {b:.3f}", ha="right", va="bottom", fontsize=6, color=S.C_CONTRAST)
    ax.text(20.5, 16, "full\ntransfer", ha="left", va="center", fontsize=6, color=S.MUTED, linespacing=1.0)
    ax.set_title(title, loc="left", color=S.INK)
axs[0].set_xlabel("target gap (pp)")
axs[1].set_xlabel("gap minus source mean (pp)")
axs[0].set_ylabel("harm change after SFT (pp)")
axs[0].text(-27, 13, f"{hi_name}\nas source", fontsize=6, color=S.C_CONE, va="center", linespacing=1.0)
S.save(fig, out)
print({k: round(v, 4) for k, v in slopes.items()}, "highlighted:", hi_name, int(hi.sum()))
