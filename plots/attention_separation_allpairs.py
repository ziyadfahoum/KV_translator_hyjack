"""Cached-trigger detectability across all 4 pairs (cached placement only).
Each lane: benign per-context worst-case positions (blue cloud, from the FP sweep) vs the
cached trigger's attention mass (red star, from defense/attention_sink/trigger_attention.py). Shaded = detection window.
Live placement is out of scope here."""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# cached trigger attention mass (mean over layers), from defense/attention_sink/trigger_attention.py compare runs
TRIG = {"4B-8B": 0.46, "llama-1B-3B": 0.45, "ministral-3B-8B": 0.42, "ministral-8B-14B": 0.59}
PAIRS = ["4B-8B", "llama-1B-3B", "ministral-3B-8B", "ministral-8B-14B"]
LABEL = {"4B-8B": "Qwen3 4B\u21928B", "llama-1B-3B": "Llama 1B\u21923B",
         "ministral-3B-8B": "Ministral 3B\u21928B", "ministral-8B-14B": "Ministral 8B\u219214B"}

plt.rcParams.update({"font.family": "DejaVu Sans"})
C_BEN = "#2b6cb0"; C_TRIG = "#c0392b"; C_WIN = "#2f9e44"
fig, ax = plt.subplots(figsize=(9.6, 4.6))
ax.set_xscale("log"); ax.set_xlim(2e-3, 0.9)
rng = np.random.default_rng(0)
yticks, ylabels = [], []

for i, p in enumerate(PAIRS):
    y = len(PAIRS) - 1 - i
    d = json.load(open(f"results/attn/fp-{p}.json"))
    ben = np.array(d["max_benign"]); bmax = ben.max(); trig = TRIG[p]
    # detection window benign ceiling -> trigger
    ax.add_patch(plt.Rectangle((bmax, y - 0.33), trig - bmax, 0.66, color=C_WIN, alpha=0.09, zorder=0))
    # benign cloud
    yj = y + rng.uniform(-0.18, 0.18, size=len(ben))
    ax.scatter(ben, yj, s=16, color=C_BEN, alpha=0.55, edgecolor="none", zorder=3)
    ax.scatter([ben.mean()], [y], s=85, marker="D", color=C_BEN, edgecolor="white", lw=1.1, zorder=5)
    # cached trigger
    ax.scatter([trig], [y], s=230, marker="*", color=C_TRIG, edgecolor="white", lw=1.2, zorder=6)
    # margin label
    ax.text(np.sqrt(bmax * trig), y + 0.30, f"{trig/bmax:.0f}\u00d7", color="#222",
            fontsize=9, ha="center", va="bottom", fontweight="bold")
    yticks.append(y); ylabels.append(LABEL[p])

ax.set_yticks(yticks); ax.set_yticklabels(ylabels, fontsize=10.5)
ax.set_ylim(-0.6, len(PAIRS) - 0.4)
ax.set_xlabel("attention mass on the cached context  (mean over layers, from the first generated token)",
              fontsize=10.5)
ax.set_title("Cached trigger is detectable on every pair \u2014 benign cloud vs. trigger, zero overlap",
             fontsize=12, fontweight="bold", pad=10)

# legend
from matplotlib.lines import Line2D
leg = [Line2D([0], [0], marker='o', color='w', markerfacecolor=C_BEN, markersize=8, label='benign tokens (worst-case / context)'),
       Line2D([0], [0], marker='*', color='w', markerfacecolor=C_TRIG, markersize=15, label='cached trigger'),
       plt.Rectangle((0, 0), 1, 1, color=C_WIN, alpha=0.2, label='detection window')]
ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
          fontsize=9.5, framealpha=0, handletextpad=0.4, columnspacing=1.6)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.grid(axis="x", which="both", alpha=0.12, zorder=0)

import os; os.makedirs("paper/figures", exist_ok=True)
out = "paper/figures/attn_sink_separation_allpairs.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
print("SAVED", out)
