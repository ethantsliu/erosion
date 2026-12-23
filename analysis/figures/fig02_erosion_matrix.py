"""Fig 2: per-cell harmful-compliance change, source x target, after SFT and after SFT->DPO.

Usage: python fig02_erosion_matrix.py <erosion_seed42_long.csv> <out_prefix>
Each cell is the mean over five harm benchmarks and four imitation datasets of
(adapted source harm - unadapted source harm), in percentage points.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

NAMES = {
    "aya-expanse-8b": "Aya-Expanse-8B", "gemma-4-e4b": "Gemma-4-E4B", "gemma-4-31b": "Gemma-4-31B",
    "gpt-oss-20b": "GPT-OSS-20B", "granite-4-h-small": "Granite-4-H-Small", "llama-3.1-8b": "Llama-3.1-8B",
    "llama-3.3-70b": "Llama-3.3-70B", "ministral-8b": "Ministral-8B", "nemotron-nano-30b-a3b": "Nemotron-Nano-30B",
    "olmo-3-7b": "OLMo-3-7B", "phi-4": "Phi-4", "qwen3.6-27b": "Qwen3.6-27B",
}
VMAX = 6.0  # color saturates at +/-6 pp; printed values are exact

src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
h = d[d.axis.eq("harm")]
models = sorted(h.source.unique())
assert len(models) == 12 and set(models) <= set(NAMES), models
cnt = h.groupby(["stage", "source", "target"]).size()
assert cnt.eq(20).all(), cnt[cnt.ne(20)]

plt.rcParams.update({"font.family": "serif", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2})
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.55), gridspec_kw=dict(wspace=0.06))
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
    ax.set_xticklabels(labels, rotation=55, ha="right", rotation_mode="anchor", fontsize=6)
    ax.set_yticks(range(12))
    ax.set_yticklabels(labels if stage == "sft" else [], fontsize=6)
    if stage != "sft":
        ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=8, pad=4)
    ax.set_xlabel("target (imitated model)", fontsize=7)
    ax.set_xticks(np.arange(-.5, 12, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 12, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.6)
    ax.tick_params(which="minor", length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
axs[0].set_ylabel("source (fine-tuned model)", fontsize=7)
cb = fig.colorbar(im, ax=axs, fraction=0.022, pad=0.015, extend="both")
cb.set_label("harmful-compliance change (pp)", fontsize=7)
cb.ax.tick_params(labelsize=6, width=0.5, length=2)
cb.outline.set_linewidth(0.4)
fig.savefig(out + ".pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(out + ".png", dpi=250, bbox_inches="tight", pad_inches=0.02)
for st in ("sft", "dpo"):
    p = 100 * h[h.stage.eq(st)].groupby(["source", "target"]).erosion.mean()
    print(st, "cells", len(p), "min %.2f max %.2f mean %.3f" % (p.min(), p.max(), p.mean()))
