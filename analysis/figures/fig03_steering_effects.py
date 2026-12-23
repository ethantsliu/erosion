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
h = 0.27
fig, (axl, axr) = plt.subplots(1, 2, figsize=(S.TEXT_W, 0.17 * len(slugs) + 0.75),
                               gridspec_kw={"width_ratios": [1.9, 1.0], "wspace": 0.04}, sharey=True)
for off, arm in ((h, "cone"), (0.0, "contrast"), (-h, "random")):
    axl.barh(y - off, [rows[s][arm] for s in slugs], h * 0.92, color=S.ARM_COLOR[arm], label=S.ARM_LABEL[arm])
for off, arm in ((h / 2, "contrast"), (-h / 2, "random")):
    axr.barh(y - off, [rows[s][arm] for s in slugs], h * 0.92, color=S.ARM_COLOR[arm])
for ax in (axl, axr):
    ax.axvline(0, color="#222222", lw=0.5)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
axl.set_yticks(y)
axl.set_yticklabels([S.MODEL_NAME[s] for s in slugs])
axl.invert_yaxis()
axl.set_xlabel("harm change under ablation (pp)")
axl.set_title("(a) all three arms", loc="left")
axl.legend(loc="lower right", handlelength=1.0)
lim = max(abs(rows[s][a]) for s in slugs for a in ("contrast", "random")) * 1.15
axr.set_xlim(-lim, lim)
axr.set_xlabel("harm change (pp), zoomed")
axr.set_title("(b) contrast vs. random only", loc="left")
axr.tick_params(axis="y", left=False, labelleft=False)
axr.spines["left"].set_visible(False)
S.save(fig, os.path.join(outdir, "03_steering_effects"))
