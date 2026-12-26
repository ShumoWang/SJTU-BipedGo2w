"""Histogram of per-motion 10 cm task success from an eval_hoi.py CSV.
Usage: python plot_success_hist.py <eval.csv> <out.png> <label> [set_name] [bin_width]"""
import csv, collections, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
src, out, label = sys.argv[1], sys.argv[2], sys.argv[3]
set_name = sys.argv[4] if len(sys.argv) > 4 else "training motions"
bw = float(sys.argv[5]) if len(sys.argv) > 5 else 2.5
d = collections.defaultdict(lambda: [0, 0])
for x in csv.DictReader(open(src)):
    d[x["motion"]][0] += 1; d[x["motion"]][1] += x["task_success_10cm"] == "True"
rates = np.array([100 * k / n for n, k in d.values()]); n_att = sum(n for n, _ in d.values())
overall = 100 * sum(k for _, k in d.values()) / n_att
TXT, TXT2, GRID, BLUE, SURF = "#191919", "#666666", "#e6e6e6", "#257de0", "#ffffff"
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2})
lo = min(75, bw * np.floor(rates.min() / bw)); bins = np.arange(lo, 100.01, bw)
fig, ax = plt.subplots(figsize=(8, 4.4), facecolor=SURF); ax.set_facecolor(SURF)
cnt, edges, patches = ax.hist(rates, bins=bins, color=BLUE, edgecolor=SURF, linewidth=2, zorder=2)
for c, e in zip(cnt, edges[:-1]):
    if c: ax.text(e + bw / 2, c + max(cnt) * 0.015, f"{int(c)}", ha="center", va="bottom", fontsize=9, color=TXT)
ax.axvline(80, color=TXT2, lw=1, ls=(0, (4, 3)), zorder=3)
ax.text(79.6, max(cnt) * 1.1, "80% target", fontsize=8.5, color=TXT2, va="top", ha="right")
ax.set_xlabel("Per-motion 10 cm task success (%)"); ax.set_ylabel("Number of motions")
ax.set_xlim(lo, 100); ax.set_ylim(0, max(cnt) * 1.15)
from matplotlib.ticker import MaxNLocator
ax.yaxis.set_major_locator(MaxNLocator(integer=True))
ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#bbbbbb"); ax.tick_params(length=0)
fig.suptitle(f"{label}: per-motion success on the {len(rates)} {set_name}", x=0.02, ha="left", fontsize=12, fontweight="bold")
fig.text(0.02, 0.9, f"Overall {overall:.1f}% · median {np.median(rates):.1f}% · min {rates.min():.1f}% · "
         f"{n_att:,} attempts (~{n_att // len(rates)} per motion) · {bw:g}-point bins", ha="left", fontsize=9, color=TXT2)
fig.tight_layout(rect=(0, 0, 1, 0.89)); fig.savefig(out, dpi=150, facecolor=SURF)
print(f"overall {overall:.2f} median {np.median(rates):.1f} min {rates.min():.1f} max {rates.max():.1f}")
print(dict(zip([f"{e:g}" for e in edges[:-1]], cnt.astype(int))))
