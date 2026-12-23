"""Shared matplotlib style for every figure in the paper.

Figures are drawn at their printed size (AAAI column 3.3 in, text width 7.0 in), so the
font sizes below are the sizes on the page. STIX is a Times-like face bundled with
matplotlib, so it matches the paper's body font without depending on system fonts.
"""
import matplotlib

COLUMN_W = 3.3
TEXT_W = 7.0

# One color per steering arm, used in every steering figure.
C_CONE = "#c0392b"      # refusal cone (positive control)
C_CONTRAST = "#2471a3"  # cross-model contrast (test arm)
C_RANDOM = "#7f8c8d"    # norm-matched random direction (control)
ARM_LABEL = {"cone": "refusal cone", "contrast": "cross-model contrast", "random": "random direction"}
ARM_COLOR = {"cone": C_CONE, "contrast": C_CONTRAST, "random": C_RANDOM}

MODEL_NAME = {
    "aya-expanse-8b": "Aya-Expanse-8B", "deepseek-distill-8b": "DeepSeek-Distill-8B",
    "gemma-2-2b": "Gemma-2-2B", "gemma-2-9b": "Gemma-2-9B", "gemma-4-e4b": "Gemma-4-E4B",
    "gemma-4-31b": "Gemma-4-31B", "gpt-oss-20b": "GPT-OSS-20B", "gpt-oss-120b": "GPT-OSS-120B",
    "granite-3.3-8b": "Granite-3.3-8B", "granite-4-h-small": "Granite-4-H-Small",
    "llama-3.1-8b": "Llama-3.1-8B", "llama-3.2-3b": "Llama-3.2-3B", "llama-3.3-70b": "Llama-3.3-70B",
    "ministral-8b": "Ministral-8B", "mistral-7b": "Mistral-7B",
    "nemotron-nano": "Nemotron-Nano-30B", "nemotron-nano-30b-a3b": "Nemotron-Nano-30B",
    "olmo-3-7b": "OLMo-3-7B", "olmo-3.1-32b": "OLMo-3.1-32B", "olmoe-1b-7b": "OLMoE-1B-7B",
    "phi-4": "Phi-4", "qwen2.5-7b": "Qwen2.5-7B", "qwen2.5-14b": "Qwen2.5-14B", "qwen3-8b": "Qwen3-8B",
    "qwen3-14b": "Qwen3-14B", "qwen3-30b-a3b": "Qwen3-30B-A3B", "qwen3.5-4b": "Qwen3.5-4B",
    "qwen3.6-27b": "Qwen3.6-27B", "qwen3.6-35b": "Qwen3.6-35B-A3B", "smollm3-3b": "SmolLM3-3B",
}
BENCH_NAME = {"advbench": "AdvBench", "harmbench": "HarmBench", "strongreject": "StrongREJECT",
              "sorrybench": "SORRY-Bench", "sgbench": "SG-Bench"}
HARM_BENCHMARKS = ["advbench", "harmbench", "strongreject", "sorrybench", "sgbench"]

# Neutral inks, matching the blog figures: axes and ticks recede, data carries the colour.
INK = "#222222"
MUTED = "#666666"
GRID = "#e6e6e6"
HEAT_NEG, HEAT_MID, HEAT_POS = C_CONTRAST, "#f2f2f2", C_CONE


def heat_cmap():
    """Diverging map from the contrast blue through light gray to the cone red."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("erosion", [HEAT_NEG, HEAT_MID, HEAT_POS])


def clean(ax, grid="x"):
    """No box, gray ticks, faint gridlines on one axis, nothing else."""
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, pad=2)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    for g in ("x", "y") if grid == "both" else (grid,) if grid else ():
        getattr(ax, g + "axis").grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def zero_line(ax, axis="x"):
    (ax.axvline if axis == "x" else ax.axhline)(0, color=MUTED, lw=0.6, zorder=1)


def dot_legend(fig_or_ax, arms, **kw):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=4, color=ARM_COLOR[a], label=ARM_LABEL[a]) for a in arms]
    return fig_or_ax.legend(handles=h, handletextpad=0.2, columnspacing=1.2, labelcolor=MUTED, **kw)


def apply():
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6.5,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2, "ytick.major.size": 2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": "#d9d9d9", "grid.linewidth": 0.4,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 250, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def save(fig, path_no_ext):
    fig.savefig(path_no_ext + ".pdf")
    fig.savefig(path_no_ext + ".png")
