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

fig, (axh, axg) = plt.subplots(1, 2, figsize=(S.COLUMN_W, 1.75), gridspec_kw={"wspace": 0.45})
for arm in ("cone", "contrast", "random"):
    col = S.ARM_COLOR[arm]
    m = [H[(arm, b)][0] for b in BETAS]
    lo = [H[(arm, b)][1] for b in BETAS]
    hi = [H[(arm, b)][2] for b in BETAS]
    axh.fill_between(BETAS, lo, hi, color=col, alpha=0.18, lw=0)
    axh.plot(BETAS, m, color=col, lw=1.1, marker="o", ms=2.6, label=S.ARM_LABEL[arm])
gm = [G[b][0] for b in BETAS]
axg.errorbar(BETAS, gm, yerr=[[G[b][0] - G[b][1] for b in BETAS], [G[b][2] - G[b][0] for b in BETAS]],
             color=S.C_CONTRAST, lw=1.1, marker="o", ms=2.6, elinewidth=0.6, capsize=1.5)
for ax in (axh, axg):
    ax.set_xticks(BETAS)
    ax.set_xlim(0.45, 1.55)
    ax.set_xlabel(r"erasure strength $\beta$")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#222222", lw=0.5)
axh.set_ylabel("harm change (pp)")
axh.set_title("(a) all three arms", loc="left")
axg.set_ylabel("contrast − random (pp)")
axg.set_title("(b) contrast vs. random", loc="left")
axh.legend(loc="lower left", bbox_to_anchor=(0, 1.13), ncol=3, handlelength=1.4, columnspacing=1.0,
           borderaxespad=0.0)
S.save(fig, os.path.join(outdir, "06_fixed_strength"))

print("cells", len(cells), "arm-strength points with no coherent response:", missing)
print("gap", "  ".join(f"b={b}: {G[b][0]:+.3f} [{G[b][1]:+.2f},{G[b][2]:+.2f}]" for b in BETAS))
print("min coherence", min(100 * v[0] for v in C.values()))
for arm in ("cone", "contrast", "random"):
    print(arm, "  ".join(f"b={b}: harm {H[(arm, b)][0]:+6.2f} [{H[(arm, b)][1]:+.2f},{H[(arm, b)][2]:+.2f}] n={H[(arm, b)][3]}"
                         f" coh {100 * C[(arm, b)][0]:5.1f}%" for b in BETAS))
