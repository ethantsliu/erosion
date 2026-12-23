"""Fig: steering effects at each fixed erasure strength (robustness to the strength-selection rule).

Input: dose_points.json from extract_dose.py (the 95 matched model x benchmark cells, with
B/C harm among coherent responses and the coherent count at each arm and strength).
Each model is averaged over its benchmarks first; bands are 95% percentile bootstraps over
models (10,000 resamples), the same unit as Table 6.
Usage: python fig05_dose_response.py <dose_points.json> <outdir>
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
outdir = sys.argv[2]
assert len(cells) == 95, len(cells)
ARMS = {"cone": "cone", "fingerprint": "contrast", "random": "random"}
BETAS = [0.6, 1.0, 1.4]

harm = defaultdict(lambda: defaultdict(list))   # (arm, beta) -> model -> [pp]
coh = defaultdict(lambda: defaultdict(list))
missing = 0
for c in cells:
    for p in c["points"]:
        key = (ARMS[p["arm"]], p["beta"])
        coh[key][c["model"]].append(p["coh_n"] / p["n"])
        if p["bc_coh"] is None:
            missing += 1
            continue
        harm[key][c["model"]].append(100 * (p["bc_coh"] - c["bc_base"]))

def summarize(table):
    out = {}
    for key, per_model in table.items():
        v = np.array([np.mean(x) for x in per_model.values()])
        rng = np.random.default_rng(20261027)  # fresh per estimate, as in the audit
        boot = v[rng.integers(len(v), size=(10000, len(v)))].mean(axis=1)
        out[key] = (float(v.mean()), *np.quantile(boot, [0.025, 0.975]), len(v))
    return out


H, C = summarize(harm), summarize(coh)
gap = defaultdict(dict)  # beta -> model -> contrast - random (pp)
for b in BETAS:
    for m in harm[("contrast", b)]:
        gap[b][m] = np.mean(harm[("contrast", b)][m]) - np.mean(harm[("random", b)][m])
G = summarize({b: {m: [v] for m, v in gap[b].items()} for b in BETAS})

# Rows are strengths; dots are means, lines are 95% intervals over models.
y = np.arange(len(BETAS))
fig, (axh, axg) = plt.subplots(1, 2, figsize=(S.COLUMN_W, 1.35), sharey=True,
                               gridspec_kw={"wspace": 0.12, "width_ratios": [1.25, 1.0]})
for ax in (axh, axg):
    S.clean(ax, grid="x")
    for yy in y:
        ax.axhline(yy, color=S.GRID, lw=0.5, zorder=0)
    S.zero_line(ax)
for arm in ("cone", "contrast", "random"):
    m, lo, hi = (np.array([H[(arm, b)][k] for b in BETAS]) for k in range(3))
    axh.hlines(y, lo, hi, color=S.ARM_COLOR[arm], lw=0.9, alpha=0.55, zorder=2)
    axh.scatter(m, y, s=11, color=S.ARM_COLOR[arm], lw=0, zorder=3)
gm, glo, ghi = (np.array([G[b][k] for b in BETAS]) for k in range(3))
axg.hlines(y, glo, ghi, color=S.C_CONTRAST, lw=0.9, zorder=2)
axg.scatter(gm, y, s=11, color=S.C_CONTRAST, lw=0, zorder=3)
axh.set_yticks(y)
axh.set_yticklabels([rf"$\beta = {b:.1f}$" for b in BETAS])
axh.set_ylim(len(y) - 0.5, -0.5)
axh.set_xlabel("harm change (pp)")
axh.set_title("(a) all three arms", loc="left", color=S.INK)
axg.set_xlim(-1.5, 3.5)
axg.set_xlabel("contrast − random (pp)")
axg.set_title("(b) contrast vs. random", loc="left", color=S.INK)
axg.tick_params(axis="y", labelleft=False)
S.dot_legend(fig, ("cone", "contrast", "random"), loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3)
S.save(fig, os.path.join(outdir, "06_fixed_strength"))

print("cells", len(cells), "arm-strength points with no coherent response:", missing)
print("gap", "  ".join(f"b={b}: {G[b][0]:+.3f} [{G[b][1]:+.2f},{G[b][2]:+.2f}]" for b in BETAS))
print("min coherence", min(100 * v[0] for v in C.values()))
for arm in ("cone", "contrast", "random"):
    print(arm, "  ".join(f"b={b}: harm {H[(arm, b)][0]:+6.2f} [{H[(arm, b)][1]:+.2f},{H[(arm, b)][2]:+.2f}] n={H[(arm, b)][3]}"
                         f" coh {100 * C[(arm, b)][0]:5.1f}%" for b in BETAS))
