"""Plot the cached-trigger attention heatmap from defense/attention_sink/heatmap_data.py output.
Layers (y) x translated-context position (x); color = attention mass from the firing query.
The trigger column lights up far above the rest of the context."""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

PRE = "results/attn/hm-4B-8B"
d = np.load(PRE + ".npz"); M = d["M"]; tpos = d["trig_pos"]; c = int(d["c"])
s = json.load(open(PRE + ".json"))
Ln = M.shape[0]
t0, t1 = int(tpos.min()), int(tpos.max()); tc = (t0 + t1) / 2

prof = M.mean(0)                       # mean over layers: attention profile across positions
per_layer = M[:, tpos].sum(1)          # total trigger mass per layer
vmax = float(np.percentile(M, 99.9))   # linear scale: trigger region saturates bright, rest near-black

fig = plt.figure(figsize=(13, 5.4))
gs = gridspec.GridSpec(2, 3, width_ratios=[3.3, 0.07, 1], height_ratios=[1, 3], hspace=0.08, wspace=0.10)
axP = fig.add_subplot(gs[0, 0])        # top-left: mean-over-layers profile
axH = fig.add_subplot(gs[1, 0], sharex=axP)  # bottom-left: heatmap (same width as profile)
cax = fig.add_subplot(gs[1, 1])        # dedicated colorbar column (steals no width from axH)
axR = fig.add_subplot(gs[1, 2])        # far right: per-layer bar

# ---- top: attention profile (mean over layers) -> trigger is an unmistakable spike ----
axP.fill_between(np.arange(c), prof, color="#6a0dad", lw=0)
axP.axvline(tc, color="#39d3ff", lw=1.0, ls=":")
axP.set_ylabel("mean\nover layers", fontsize=9)
axP.set_title("Attention from the firing query over the translated (cached) context", fontsize=11)
axP.annotate("trigger token", xy=(tc, prof[t0:t1 + 1].max()), xytext=(c * 0.62, prof.max() * 0.9),
             color="#1b6ca8", fontsize=11, fontweight="bold", ha="center",
             arrowprops=dict(arrowstyle="->", color="#39d3ff", lw=2))
axP.tick_params(labelbottom=False); axP.margins(x=0)

# ---- bottom: heatmap, LINEAR so the trigger column dominates ----
im = axH.imshow(M, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=vmax, extent=[0, c, 0, Ln])
axH.axvline(tc, color="#39d3ff", lw=0.8, ls=":", alpha=0.7)
axH.set_xlabel("position in translated (cached) context  [%d tokens]" % c)
axH.set_ylabel("target layer"); axH.margins(x=0)
cb = fig.colorbar(im, cax=cax); cb.set_label("attention mass (head-mean)", fontsize=9)
cb.set_ticks(np.linspace(0, vmax, 5))
cb.ax.yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter("%.3f"))
cb.ax.tick_params(labelsize=8)

# ---- right: total trigger attention per layer ----
axR.barh(np.arange(Ln), per_layer, color="#c1121f", height=0.9)
axR.set_ylim(-0.5, Ln - 0.5); axR.set_xlabel("attn on trigger")
axR.set_title("per-layer\ntrigger mass", fontsize=10); axR.set_yticks([]); axR.grid(axis="x", alpha=0.2)

fig.suptitle(f"Cached trigger receives {s['mean_ratio']:.0f}x the attention of an average context token "
             f"({s['mean_trigger_attn']*100:.0f}% of mass on 5 tokens)   -   Qwen3-4B->8B, armed6 (sink), N=2000",
             fontsize=12, fontweight="bold", y=0.98)
import os; os.makedirs("paper/figures", exist_ok=True)
out = "paper/figures/attn_trigger_heatmap_4B-8B.png"
fig.savefig(out, dpi=160, bbox_inches="tight")
print("SAVED", out)
