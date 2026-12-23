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

x = np.arange(len(S.HARM_BENCHMARKS))
w = 0.26
fig, ax = plt.subplots(figsize=(S.COLUMN_W, 2.05))
for off, arm in ((-w, "cone"), (0.0, "contrast"), (w, "random")):
    m = [np.mean(acc[b][arm]) for b in S.HARM_BENCHMARKS]
    e = [np.std(acc[b][arm]) for b in S.HARM_BENCHMARKS]
    ax.bar(x + off, m, w * 0.92, yerr=e, color=S.ARM_COLOR[arm], label=S.ARM_LABEL[arm],
           error_kw=dict(lw=0.5, capsize=1.5, ecolor="#444444"))
ax.axhline(0, color="#222222", lw=0.5)
ax.set_xticks(x)
ax.set_xticklabels([S.BENCH_NAME[b].replace("Strong", "Strong-\n").replace("SORRY-", "SORRY-\n") for b in S.HARM_BENCHMARKS])
ax.set_ylabel("harm change under ablation (pp)")
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.0, columnspacing=1.0,
          borderaxespad=0.2)
S.save(fig, os.path.join(outdir, "01_benchmark_dissociation"))

for b in S.HARM_BENCHMARKS:
    print(f"{b:13s} n={len(acc[b]['cone'])}  " + "  ".join(f"{a} {np.mean(acc[b][a]):+6.2f}" for a in ("cone", "contrast", "random")))
print("cells", n_cells, "models", len({m for m, _ in mask}))
