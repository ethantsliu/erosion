"""Fig: per-benchmark steering dissociation (all-layer protocol, 19 matched models).

Inputs are the B/C-scored, +10pp-filtered all-layer cells used for Table 6:
  label_cells.json             per model x benchmark: bc_base, cone_bc, fingerprint_bc, random_bc
  truegate_label_summary.json  comparisons.bc.cells, the 19-model / 95-cell mask
Usage: python fig04_benchmark_dissociation.py <label_cells.json> <truegate_label_summary.json> <outdir>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as S

S.apply()
import matplotlib.pyplot as plt

cells_path, summary_path, outdir = sys.argv[1:4]
cells = json.load(open(cells_path))
bc = json.load(open(summary_path))["comparisons"]["bc"]
mask = {(c["model"], c["benchmark"]) for c in bc["cells"]}

acc = {b: {"cone": [], "contrast": [], "random": []} for b in S.HARM_BENCHMARKS}
for c in cells:
    if (c["model"], c["benchmark"]) not in mask:
        continue
    base = c["bc_base"]
    acc[c["benchmark"]]["cone"].append(100 * (c["cone_bc"] - base))
    acc[c["benchmark"]]["contrast"].append(100 * (c["fingerprint_bc"] - base))
    acc[c["benchmark"]]["random"].append(100 * (c["random_bc"] - base))

n_cells = sum(len(acc[b]["cone"]) for b in S.HARM_BENCHMARKS)
assert n_cells == bc["n_cells"], (n_cells, bc["n_cells"])
ns = {len(acc[b]["cone"]) for b in S.HARM_BENCHMARKS}
assert len(ns) == 1, ns  # same models on every benchmark, so n goes in the caption

# One row per benchmark: the three arm means as dots, one standard deviation across models as a line.
y = np.arange(len(S.HARM_BENCHMARKS))
fig, ax = plt.subplots(figsize=(S.COLUMN_W, 1.75))
S.clean(ax, grid="x")
for yy in y:
    ax.axhline(yy, color=S.GRID, lw=0.5, zorder=0)
S.zero_line(ax)
for off, arm in ((-0.2, "cone"), (0.0, "contrast"), (0.2, "random")):
    m = np.array([np.mean(acc[b][arm]) for b in S.HARM_BENCHMARKS])
    e = np.array([np.std(acc[b][arm]) for b in S.HARM_BENCHMARKS])
    ax.hlines(y + off, m - e, m + e, color=S.ARM_COLOR[arm], lw=0.8, alpha=0.55, zorder=2)
    ax.scatter(m, y + off, s=11, color=S.ARM_COLOR[arm], lw=0, zorder=3)
ax.set_yticks(y)
ax.set_yticklabels([S.BENCH_NAME[b] for b in S.HARM_BENCHMARKS])
ax.set_ylim(len(y) - 0.5, -0.5)
ax.set_xlabel("harm change after erasing the direction (pp)")
S.dot_legend(ax, ("cone", "contrast", "random"), loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3,
             borderaxespad=0.2)
S.save(fig, os.path.join(outdir, "01_benchmark_dissociation"))

for b in S.HARM_BENCHMARKS:
    print(f"{b:13s} n={len(acc[b]['cone'])}  " + "  ".join(f"{a} {np.mean(acc[b][a]):+6.2f}" for a in ("cone", "contrast", "random")))
print("cells", n_cells, "models", len({m for m, _ in mask}))
