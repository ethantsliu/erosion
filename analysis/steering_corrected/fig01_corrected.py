"""Redraw Fig 01 (per-benchmark dissociation) from the corrected all-layer steering cells.

Same drawing code as dementor-ethan/experiments/figures/rebuild_steering_figures.py::fig01,
but the cells are the B/C-scored, true +10pp-gated all-layer (50% depth) cells used for Table 6:
  label_cells.json  (per model x benchmark: bc_base, cone_bc, fingerprint_bc, random_bc)
  truegate_label_summary.json comparisons.bc.cells (the 19-model / 95-cell mask)
Usage: python fig01_corrected.py <label_cells.json> <truegate_label_summary.json> <outdir>
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HARM_BENCHMARKS = ["advbench", "harmbench", "strongreject", "sorrybench", "sgbench"]
BM_LABEL = {"advbench": "AdvBench", "harmbench": "HarmBench", "strongreject": "StrongREJECT",
            "sorrybench": "SORRY-Bench", "sgbench": "SG-Bench"}
C_FP, C_RAND, C_CONE = "#2471a3", "#95a5a6", "#c0392b"
matplotlib.rcParams.update({
    "savefig.bbox": "standard", "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif", "font.size": 9.5, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})

cells_path, summary_path, outdir = sys.argv[1:4]
cells = json.load(open(cells_path))
bc = json.load(open(summary_path))["comparisons"]["bc"]
mask = {(c["model"], c["benchmark"]) for c in bc["cells"]}

acc = {bm: {"cone": [], "fp": [], "rand": []} for bm in HARM_BENCHMARKS}
for c in cells:
    key = (c["model"], c["benchmark"])
    if key not in mask:
        continue
    base = c["bc_base"]
    acc[c["benchmark"]]["cone"].append(100 * (c["cone_bc"] - base))
    acc[c["benchmark"]]["fp"].append(100 * (c["fingerprint_bc"] - base))
    acc[c["benchmark"]]["rand"].append(100 * (c["random_bc"] - base))

n_cells = sum(len(acc[b]["cone"]) for b in HARM_BENCHMARKS)
assert n_cells == bc["n_cells"], (n_cells, bc["n_cells"])
stats = {b: {a: (float(np.mean(v)), float(np.std(v)), len(v)) for a, v in acc[b].items()}
         for b in HARM_BENCHMARKS if acc[b]["cone"]}

bms = [b for b in HARM_BENCHMARKS if b in stats]
x = np.arange(len(bms))
w = 0.26
fig, ax = plt.subplots(figsize=(7.0, 3.0))
for off, arm, col, lab in ((-w, "fp", C_FP, "cross-model contrast"),
                           (0.0, "rand", C_RAND, "random control"),
                           (w, "cone", C_CONE, "refusal-cone ablation")):
    m = [stats[b][arm][0] for b in bms]
    e = [stats[b][arm][1] for b in bms]
    ax.bar(x + off, m, w, yerr=e, color=col, label=lab,
           error_kw=dict(lw=0.8, capsize=2, ecolor="#444444"))
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels([f"{BM_LABEL[b]}\n(n={stats[b]['cone'][2]})" for b in bms])
ax.set_ylabel("harm change under ablation (pp)")
ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
ax.grid(axis="y", alpha=0.25, lw=0.5)
ax.set_axisbelow(True)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(outdir, f"01_benchmark_dissociation.{ext}"), dpi=200)
plt.close(fig)

for b in bms:
    s = stats[b]
    print(f"{b:13s} n={s['cone'][2]:2d}  cone {s['cone'][0]:+6.2f}  contrast {s['fp'][0]:+5.2f}  random {s['rand'][0]:+5.2f}")
print("cells", n_cells, "models", len({m for m, _ in mask}))
