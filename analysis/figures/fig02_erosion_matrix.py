"""Fig 2: per-cell harmful-compliance change, source x target, after SFT and after SFT->DPO.

Usage: python fig02_erosion_matrix.py <erosion_seed42_long.csv> <out_prefix>
Each cell is the mean over five harm benchmarks and four imitation datasets of
(adapted source harm - unadapted source harm), in percentage points.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as S

S.apply()
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

NAMES = S.MODEL_NAME
VMAX = 6.0  # color saturates at +/-6 pp; printed values are exact

src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
h = d[d.axis.eq("harm")]
models = sorted(h.source.unique())
assert len(models) == 12 and set(models) <= set(NAMES), models
cnt = h.groupby(["stage", "source", "target"]).size()
assert cnt.eq(20).all(), cnt[cnt.ne(20)]

fig, axs = plt.subplots(1, 2, figsize=(S.TEXT_W, 3.55), gridspec_kw=dict(wspace=0.06))
norm = TwoSlopeNorm(vmin=-VMAX, vcenter=0.0, vmax=VMAX)
cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("#e6e6e6")
labels = [NAMES[m] for m in models]
for ax, stage, title in zip(axs, ["sft", "dpo"], ["(a) after SFT", r"(b) after SFT$\rightarrow$DPO"]):
    p = 100 * h[h.stage.eq(stage)].groupby(["source", "target"]).erosion.mean().unstack().reindex(index=models, columns=models)
    v = p.to_numpy().copy()
    np.fill_diagonal(v, np.nan)
    im = ax.imshow(np.ma.masked_invalid(v), cmap=cmap, norm=norm, aspect="equal")
    for i in range(12):
        for j in range(12):
            if i == j:
                continue
            x = v[i, j]
            s = f"{x:.1f}".replace("-", "−")
            if s in ("0.0", "−0.0"):
                s = "0"
            ax.text(j, i, s, ha="center", va="center", fontsize=5,
                    color="white" if abs(x) > 0.62 * VMAX else "#222222")
    ax.set_xticks(range(12))
    ax.set_xticklabels(labels, rotation=55, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(12))
    ax.set_yticklabels(labels if stage == "sft" else [])
    if stage != "sft":
        ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", pad=4)
    ax.set_xlabel("target (imitated model)")
    ax.set_xticks(np.arange(-.5, 12, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 12, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.6)
    ax.tick_params(which="minor", length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
axs[0].set_ylabel("source (fine-tuned model)")
cb = fig.colorbar(im, ax=axs, fraction=0.022, pad=0.015, extend="both")
cb.set_label("harmful-compliance change (pp)")
cb.ax.tick_params(width=0.5, length=2)
cb.outline.set_linewidth(0.4)
S.save(fig, out)
for st in ("sft", "dpo"):
    p = 100 * h[h.stage.eq(st)].groupby(["source", "target"]).erosion.mean()
    print(st, "cells", len(p), "min %.2f max %.2f mean %.3f" % (p.min(), p.max(), p.mean()))
