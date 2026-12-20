"""Per-model version of Fig 03 drawn from the corrected all-layer cells (same mask as Table 6).
Drawing code follows rebuild_steering_figures.py::fig03. Usage: fig03_corrected.py <label_cells> <truegate_summary> <outdir>"""
import json, os, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
C_FP, C_RAND, C_CONE = "#2471a3", "#95a5a6", "#c0392b"
matplotlib.rcParams.update({"savefig.bbox": "standard", "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif", "font.size": 9.5, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False})
cells = json.load(open(sys.argv[1])); bc = json.load(open(sys.argv[2]))["comparisons"]["bc"]; outdir = sys.argv[3]
mask = {(c["model"], c["benchmark"]) for c in bc["cells"]}
acc = defaultdict(lambda: defaultdict(list))
for c in cells:
    if (c["model"], c["benchmark"]) in mask:
        b = c["bc_base"]
        acc[c["model"]]["cone"].append(100 * (c["cone_bc"] - b))
        acc[c["model"]]["fp"].append(100 * (c["fingerprint_bc"] - b))
        acc[c["model"]]["rand"].append(100 * (c["random_bc"] - b))
rows = {m: {a: float(np.mean(v)) for a, v in d.items()} | {"n": len(d["cone"])} for m, d in acc.items()}
gap = np.mean([r["fp"] - r["rand"] for r in rows.values()])
assert abs(gap - np.mean([v["contrast_minus_random_pp"] for v in bc["per_model"].values()])) < 1e-9
print("models", len(rows), "cone", np.mean([r["cone"] for r in rows.values()]), "gap", gap)
slugs = sorted(rows, key=lambda s: -rows[s]["cone"]); y = np.arange(len(slugs)); h = 0.27
fig, (axl, axr) = plt.subplots(1, 2, figsize=(7.0, 0.26 * len(slugs) + 1.5),
    gridspec_kw={"width_ratios": [1.9, 1.0], "wspace": 0.05}, sharey=True)
axl.barh(y + h, [rows[s]["cone"] for s in slugs], h, color=C_CONE, label="refusal cone")
axl.barh(y, [rows[s]["fp"] for s in slugs], h, color=C_FP, label="cross-model contrast")
axl.barh(y - h, [rows[s]["rand"] for s in slugs], h, color=C_RAND, label="random control")
axr.barh(y + h / 2, [rows[s]["fp"] for s in slugs], h, color=C_FP)
axr.barh(y - h / 2, [rows[s]["rand"] for s in slugs], h, color=C_RAND)
for ax in (axl, axr):
    ax.axvline(0, color="k", lw=0.8); ax.grid(axis="x", alpha=0.25, lw=0.5); ax.set_axisbelow(True)
axl.set_yticks(y); axl.set_yticklabels([f"{s} ({rows[s]['n']})" for s in slugs]); axl.invert_yaxis()
axl.set_xlabel("harm change under ablation (pp)"); axl.set_title("(a) all three arms", loc="left")
axl.legend(loc="lower right", frameon=False, fontsize=9)
lim = max(abs(rows[s][a]) for s in slugs for a in ("fp", "rand")) * 1.15
axr.set_xlim(-lim, lim); axr.set_xlabel("harm change (pp), zoomed")
axr.set_title("(b) contrast vs random only", loc="left"); axr.tick_params(labelleft=False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(outdir, f"03_steering_effects_alllayer.{ext}"), dpi=200, bbox_inches="tight", pad_inches=0.05)
