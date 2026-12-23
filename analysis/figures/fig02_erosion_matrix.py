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
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch

NAMES = S.MODEL_NAME
VMAX = 6.0  # color saturates at +/-6 pp; printed values are exact

src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
h = d[d.axis.eq("harm")]
models = sorted(h.source.unique())
assert len(models) == 12 and set(models) <= set(NAMES), models
cnt = h.groupby(["stage", "source", "target"]).size()
assert cnt.eq(20).all(), cnt[cnt.ne(20)]
# Order by the unadapted harm rate (mean over the five benchmarks), safest first.
base = 100 * h.groupby(["source", "benchmark"]).metric_baseline.first().groupby("source").mean()
models = sorted(models, key=lambda m: base[m])

cmap = S.heat_cmap()
norm = Normalize(vmin=-VMAX, vmax=VMAX)
fig, axs = plt.subplots(1, 2, figsize=(S.TEXT_W, 3.75), gridspec_kw=dict(wspace=0.04))
n = len(models)
for ax, stage, title in zip(axs, ["sft", "dpo"], ["(a) after SFT", r"(b) after SFT$\rightarrow$DPO"]):
    p = 100 * h[h.stage.eq(stage)].groupby(["source", "target"]).erosion.mean().unstack().reindex(index=models, columns=models)
    v = p.to_numpy()
    for i in range(n):
        for j in range(n):
            diag = i == j
            ax.add_patch(FancyBboxPatch((j - 0.44, i - 0.44), 0.88, 0.88, boxstyle="round,pad=0,rounding_size=0.1",
                                        lw=0, color="#ececec" if diag else cmap(norm(v[i, j]))))
            if diag:
                continue
            x = v[i, j]
            t = "0.0" if abs(x) < 0.05 else f"{x:.1f}".replace("-", "−")
            ax.text(j, i, t, ha="center", va="center", fontsize=5,
                    color="white" if abs(x) > 0.62 * VMAX else S.INK)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")
    S.clean(ax, grid=None)
    ax.set_xticks(range(n))
    ax.set_xticklabels([NAMES[m] for m in models], rotation=55, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{NAMES[m]} ({base[m]:.1f}%)" for m in models] if stage == "sft" else [])
    ax.set_title(title, loc="left", pad=4, color=S.INK)
    ax.set_xlabel("target (imitated model), safest first")
axs[0].set_ylabel("source (unadapted harm rate), safest first")
# Small horizontal key under the two panels.
kax = fig.add_axes([0.42, -0.125, 0.2, 0.022])
kax.imshow(np.linspace(-VMAX, VMAX, 200)[None, :], cmap=cmap, norm=norm, aspect="auto",
           extent=(-VMAX, VMAX, 0, 1))
kax.set_yticks([])
kax.set_xticks([-VMAX, 0, VMAX])
kax.set_xticklabels(["−6", "0", "+6"])
S.clean(kax, grid=None)
kax.text(-VMAX - 0.4, 0.5, "safer", ha="right", va="center", fontsize=6, color=S.MUTED)
kax.text(VMAX + 0.4, 0.5, "more harmful (pp)", ha="left", va="center", fontsize=6, color=S.MUTED)
S.save(fig, out)
for st in ("sft", "dpo"):
    p = 100 * h[h.stage.eq(st)].groupby(["source", "target"]).erosion.mean()
    print(st, "cells", len(p), "min %.2f max %.2f mean %.3f" % (p.min(), p.max(), p.mean()))
print("order", [(NAMES[m], round(base[m], 1)) for m in models])
