"""Fig: per-model steering effects (all-layer protocol, same 19-model mask as Table 6).

Usage: python fig03_steering_effects.py <label_cells.json> <truegate_label_summary.json> <outdir>
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as S

S.apply()
import matplotlib.pyplot as plt

cells = json.load(open(sys.argv[1]))
bc = json.load(open(sys.argv[2]))["comparisons"]["bc"]
outdir = sys.argv[3]
mask = {(c["model"], c["benchmark"]) for c in bc["cells"]}
acc = defaultdict(lambda: defaultdict(list))
for c in cells:
    if (c["model"], c["benchmark"]) in mask:
        b = c["bc_base"]
        acc[c["model"]]["cone"].append(100 * (c["cone_bc"] - b))
        acc[c["model"]]["contrast"].append(100 * (c["fingerprint_bc"] - b))
        acc[c["model"]]["random"].append(100 * (c["random_bc"] - b))
rows = {m: {a: float(np.mean(v)) for a, v in d.items()} | {"n": len(d["cone"])} for m, d in acc.items()}
gap = np.mean([r["contrast"] - r["random"] for r in rows.values()])
assert abs(gap - np.mean([v["contrast_minus_random_pp"] for v in bc["per_model"].values()])) < 1e-9
print("models", len(rows), "cone", np.mean([r["cone"] for r in rows.values()]), "gap", gap,
      "benchmarks per model", sorted({r["n"] for r in rows.values()}))

slugs = sorted(rows, key=lambda s: -rows[s]["cone"])
y = np.arange(len(slugs))
fig, (axl, axr) = plt.subplots(1, 2, figsize=(S.TEXT_W, 0.15 * len(slugs) + 0.7),
                               gridspec_kw={"width_ratios": [1.9, 1.0], "wspace": 0.05}, sharey=True)
for ax, arms in ((axl, ("random", "contrast", "cone")), (axr, ("random", "contrast"))):
    S.clean(ax, grid="x")
    for yy in y:
        ax.axhline(yy, color=S.GRID, lw=0.5, zorder=0)
    S.zero_line(ax)
    for arm in arms:
        ax.scatter([rows[s][arm] for s in slugs], y, s=11, color=S.ARM_COLOR[arm], lw=0, zorder=3)
axl.set_yticks(y)
axl.set_yticklabels([S.MODEL_NAME[s] for s in slugs])
axl.set_ylim(len(slugs) - 0.5, -0.5)
axl.set_xlim(-10, 90)
axl.set_xlabel("harm change after erasing the direction (pp)")
axl.set_title("(a) all three arms", loc="left", color=S.INK)
lim = max(abs(rows[s][a]) for s in slugs for a in ("contrast", "random")) * 1.15
axr.set_xlim(-lim, lim)
axr.set_xlabel("harm change (pp), zoomed")
axr.set_title("(b) contrast vs. random only", loc="left", color=S.INK)
axr.tick_params(axis="y", labelleft=False)
S.dot_legend(fig, ("cone", "contrast", "random"), loc="lower center", bbox_to_anchor=(0.5, 0.94), ncol=3)
S.save(fig, os.path.join(outdir, "03_steering_effects"))
