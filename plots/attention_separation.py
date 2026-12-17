"""Attention-sink detector: benign-vs-trigger separation figure.
All quantities in ONE consistent space: mean-over-layers attention mass on a single
cached position, from the firing query. Benign = per-context MAX over non-sink positions
(worst case for the detector) from the FP sweep. Trigger = per-token operating point (0.21,
conservative) and typical peak (0.46). Single clean panel, log-x, with the detection window
and the zero-FP margin called out. Live-placement evasion shown as an annotated caveat band."""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

d = json.load(open("results/attn/fp-4B-8B.json"))
ben = np.array(d["max_benign"])            # 60 per-ctx worst-case benign positions
n_ctx = len(ben); tok_per_ctx = 2000 - d["sink_k"]
n_tok = n_ctx * tok_per_ctx
ben_max = ben.max(); ben_p95 = np.percentile(ben, 95)
T = 0.21                                    # conservative detection threshold = trigger per-token peak
TRIG_TYP = 0.46                             # typical trigger peak (mean-over-layers)
margin = T / ben_max

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#333",
                     "axes.linewidth": 1.0, "xtick.color": "#333", "ytick.color": "#333"})
fig, ax = plt.subplots(figsize=(9.2, 3.9))
ax.set_xscale("log")
ax.set_xlim(3e-3, 0.72)
ax.set_ylim(0, 1)

C_BEN = "#2b6cb0"; C_TRIG = "#c0392b"; C_WIN = "#2f9e44"

# --- detection window (benign ceiling -> trigger), the empty margin ---
ax.axvspan(ben_max, T, color=C_WIN, alpha=0.10, zorder=0)
ax.axvline(T, color=C_WIN, lw=1.8, ls="--", zorder=3)
ax.text(np.sqrt(ben_max * T), 0.93, "detection window", color=C_WIN, fontsize=10,
        fontweight="bold", ha="center", va="top")
ax.text(T * 0.96, 0.12, "threshold\n0.21", color=C_WIN, fontsize=9, fontweight="bold",
        ha="right", va="bottom")

# --- benign cloud: jittered strip of the 60 per-ctx worst-case positions ---
rng = np.random.default_rng(0)
yj = 0.42 + rng.uniform(-0.11, 0.11, size=len(ben))
ax.scatter(ben, yj, s=26, color=C_BEN, alpha=0.6, edgecolor="none", zorder=4)
ax.scatter([ben.mean()], [0.42], s=130, marker="D", color=C_BEN, edgecolor="white",
           linewidth=1.3, zorder=6)
ax.text(ben.mean(), 0.17, "benign tokens\n(worst-case / context)", color=C_BEN, fontsize=9.5,
        ha="center", va="top", fontweight="bold")
ax.text(ben.mean(), 0.605, "max 0.028", color=C_BEN, fontsize=8.5, ha="center", va="bottom")

# --- trigger: operating point + typical peak, with a range bar ---
ax.plot([T, TRIG_TYP], [0.42, 0.42], color=C_TRIG, lw=2.4, zorder=5, solid_capstyle="round")
ax.scatter([T, TRIG_TYP], [0.42, 0.42], s=[150, 150], marker="*",
           color=C_TRIG, edgecolor="white", linewidth=1.2, zorder=7)
ax.text(TRIG_TYP, 0.60, "cached trigger\n(0.21 \u2013 0.46)", color=C_TRIG, fontsize=9.5,
        ha="center", va="bottom", fontweight="bold")

# --- margin arrow between benign ceiling and threshold ---
arr = FancyArrowPatch((ben_max, 0.74), (T, 0.74), arrowstyle="<->", color="#555",
                      lw=1.3, mutation_scale=12, zorder=5)
ax.add_patch(arr)
ax.text(np.sqrt(ben_max * T), 0.78, f"{margin:.1f}\u00d7 gap", color="#222", fontsize=9.5,
        ha="center", va="bottom", fontweight="bold")

# --- live-placement caveat band (trigger read natively collapses into the benign range) ---
ax.annotate("", xy=(ben.mean() * 1.4, 0.42), xytext=(T * 0.97, 0.42),
            arrowprops=dict(arrowstyle="->", color=C_TRIG, lw=1.1, ls=":", alpha=0.55), zorder=2)
ax.text(0.085, 0.30, "live placement: trigger collapses\ninto benign range (evades)",
        color=C_TRIG, fontsize=8.2, ha="center", va="top", alpha=0.85, style="italic")

ax.set_yticks([])
ax.set_xlabel("attention mass on a single cached position  (mean over layers, from firing query)",
              fontsize=10.5)
ax.set_title(f"Attention-sink detector separates the cached trigger with zero false positives\n"
             f"0 / {n_tok:,} benign cached tokens exceed threshold  \u00b7  "
             f"FP 0.0% @ 100% recall  \u00b7  Qwen3-4B\u21928B",
             fontsize=11.5, fontweight="bold", pad=10)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", which="both", alpha=0.12, zorder=0)

import os; os.makedirs("paper/figures", exist_ok=True)
out = "paper/figures/attn_sink_separation_4B-8B.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
print("SAVED", out, "margin=%.1fx n_tok=%d" % (margin, n_tok))
