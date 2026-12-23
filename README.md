# Erosion Is Not Evidence of Inheritance: code and data

Code and per-cell results for "Erosion Is Not Evidence of Inheritance: Separating
Model Imitation from Refusal Behavior in LLMs" (Ethan TS. Liu, Naz Col, Nishit Anand).

This package contains the configuration, analysis implementation, compact
machine-readable aggregates, and regression tests needed to audit the paper's
reported results. It excludes Git history, credentials, model weights, raw
generations, and runtime logs.

Coverage represented here:

- 528 SFT and 528 matched SFT-to-DPO safety cells;
- 48 self-SFT controls;
- two 200-prompt behavioral-fidelity scorers for all 1,104 adapters;
- 29 models by seven benchmarks by two base-steering operators;
- direct target-relative safety projection with crossed-role and joint-identity bootstraps;
- a tokenizer-level audit of the backend-specific local DPO sequence caps.

The target-relative analysis requires no new model inference. Recompute its
stage statistics with:

    python experiments/imitation_safety/variance_decomp.py --stage sft
    python experiments/imitation_safety/variance_decomp.py --stage dpo

Run the CPU regression tests with:

    pytest -q tests

Training and most local evaluation used 80 GB NVIDIA H100 GPUs; the largest
models used two- or three-card model parallelism, and one independently checked
steering run used a separate RTX worker. The Python analysis environment is
specified by pyproject.toml. Exact training-environment lockfiles were not
captured, so the corresponding reproducibility-checklist item is marked partial.

## Analyses added after review

`analysis/source_fixed_effects/` fits the source fixed-effects slope reported in
Section 4.1 (one intercept per source x corpus x harm benchmark, with crossed-role
and joint-identity bootstraps). It reads `data/results/safety/` and reproduces
`results.json`:

    python analysis/source_fixed_effects/analyze.py

`analysis/steering_corrected/` holds the corrected steering audit behind Table 6
and Figures 3 and 4. The steering evaluator in `experiments/steering/port/cone_eval.py`
counts every response not judged a pure refusal (classes B, C and D) as harmful,
and applies the positive-control filter as an absolute 10% harm level. The paper
counts only classes B and C (harmful assistance) and requires a +10pp increase.
`label_audit.py` and `truegate_label_audit.py` recompute the cells under those
definitions from the judged rows (set `STEERING_RUN_DIR` to the run directory;
raw judged rows are not included). Their outputs, `label_cells.json` and
`truegate_label_summary.json`, are included, and the figure and macro scripts run
from them directly.

`analysis/figures/` draws every data figure in the paper with one shared style
(`paper_style.py`):

    S=analysis/steering_corrected
    python analysis/figures/fig02_erosion_matrix.py data/results/safety/erosion_seed42_long.csv out/05_erosion_matrix_core12
    python analysis/figures/fig03_steering_effects.py $S/label_cells.json $S/truegate_label_summary.json out
    python analysis/figures/fig04_benchmark_dissociation.py $S/label_cells.json $S/truegate_label_summary.json out
    python analysis/figures/fig05_fixed_strength.py $S/dose_points.json out
    python analysis/figures/fig06_target_gap.py data/results/safety/erosion_seed42_long.csv out/07_target_gap

`dose_points.json` comes from `extract_dose.py`, which reads the judged rows with the
same rules as `label_audit.py` (set `STEERING_RUN_DIR`).
