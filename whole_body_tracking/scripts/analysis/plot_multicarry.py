"""Multi-carry (carry3) outcome figure from an eval_hoi.py CSV.
Left: share of runs still on track over the episode, with the reference's phases shaded.
Right: per-segment failure rate among runs that reached the segment, split by failure type.
Usage: python plot_multicarry.py <eval.csv> <carry3.npz> <carry3.episode.json> <out.png> <label>"""
import csv, json, sys, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

src, npz, meta, out, label = sys.argv[1:6]
T = lambda v: v.strip().lower() in ("1", "true")
rows = list(csv.DictReader(open(src)))
N = len(rows)
ref = np.load(npz); fps = float(np.asarray(ref["fps"]).item()); S = len(ref["object_pos_w"])
z = ref["object_pos_w"][:, 2]
info = json.load(open(meta)); k = fps / info["fps"]
segs = [(s["kind"], round(s["start"] * k), round(s["end"] * k)) for s in info["segments"]]
segs[-1] = (segs[-1][0], segs[-1][1], S)
carries = [(a, b) for kind, a, b in segs if kind == "carry"]

def segment_of(f):
    for i, (a, b) in enumerate(carries):
        if f < b: return f"Carry {i + 1}" if f >= a else f"Move {i}"
    return f"Carry {len(carries)}"

def ftype(t):
    t = set(t.split(","))
    if {"object_far", "object_ori"} <= t: return "both"
    if "object_ori" in t: return "ori"
    if "object_far" in t: return "far"
    return "robot"

fails = [(int(x["end_frame"]), x["termination_terms"]) for x in rows if not T(x["task_success_10cm"])]
succ = N - len(fails)
end = np.array([f for f, _ in fails])
alive = np.array([N - np.sum(end <= t) for t in range(S)]) / N * 100

TXT, TXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, PURPLE, GRAY = "#257de0", "#e0862c", "#8a5cd1", "#9a9a9a"
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURF, gridspec_kw={"width_ratios": [1.55, 1]})

# Left: survival over time
t = np.arange(S) / fps
ylo = max(0, 5 * np.floor((alive.min() - 4) / 5))
for i, (a, b) in enumerate(carries):
    lifted = np.where(z[a:b] > 0.15)[0]
    ax.axvspan(a / fps, b / fps, color="#f2f2f2", lw=0, zorder=0)
    if len(lifted): ax.axvspan((a + lifted[0]) / fps, (a + lifted[-1]) / fps, color="#dcdcdc", lw=0, zorder=0)
    ax.text((a + b) / 2 / fps, 100.6, f"Carry {i + 1}", ha="center", va="bottom", fontsize=9, color=TXT2)
ax.plot(t, alive, color=BLUE, lw=2, zorder=3)
prev = 100.0
for i, (a, b) in enumerate(carries):
    v = alive[b - 1]
    ax.text(b / fps - 0.3, v - 0.6, f"{v:.1f}%", ha="right", va="top", fontsize=9, color=TXT)
ax.set_xlim(0, S / fps); ax.set_ylim(ylo, 102.5); ax.set_yticks(np.arange(ylo, 100.01, 5))
ax.set_xlabel("Reference time (s)"); ax.set_ylabel("Runs still on track (%)")
ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#bbbbbb"); ax.tick_params(length=0)
ax.legend(handles=[Patch(color="#f2f2f2", label="carry segment"), Patch(color="#dcdcdc", label="box lifted")],
          loc="lower left", frameon=False, fontsize=8.5)

# Right: per-segment conditional failure rate by type
names = [f"Carry {i + 1}" for i in range(len(carries))] + [f"Move {i + 1}" for i in range(len(carries) - 1)]
order = [n for pair in zip([f"Carry {i + 1}" for i in range(len(carries))], [f"Move {i + 1}" for i in range(len(carries) - 1)] + [None]) for n in pair if n]
by = collections.defaultdict(collections.Counter)
for f, terms in fails: by[segment_of(f)][ftype(terms)] += 1
entered = {}; remaining = N
for n in order:
    entered[n] = remaining; remaining -= sum(by[n].values())
types = [("far", "box > 30 cm off", BLUE), ("ori", "box tipped > 80°", ORANGE), ("both", "both", PURPLE), ("robot", "robot fell", GRAY)]
y = np.arange(len(order))[::-1]
for yi, n in zip(y, order):
    left = 0.0
    for key, _, col in types:
        w = 100 * by[n][key] / entered[n]
        if w: bx.barh(yi, w, left=left, color=col, height=0.6, edgecolor=SURF, linewidth=2, zorder=2)
        left += w
    tot = sum(by[n].values())
    bx.text(left + 0.25, yi, f"{left:.1f}%  ({tot}/{entered[n]})", va="center", fontsize=9, color=TXT)
bx.set_yticks(y); bx.set_yticklabels(order)
xmax = max(100 * sum(by[n].values()) / entered[n] for n in order)
bx.set_xlim(0, max(4, xmax * 1.45)); bx.set_xlabel("Failure rate among runs that reached the segment (%)")
bx.grid(axis="x", color=GRID, lw=1); bx.set_axisbelow(True)
for s in ("top", "right", "left"): bx.spines[s].set_visible(False)
bx.spines["bottom"].set_color("#bbbbbb"); bx.tick_params(length=0)
bx.legend(handles=[Patch(color=c, label=l) for k_, l, c in types if any(by[n][k_] for n in order)],
          loc="upper right", frameon=False, fontsize=8.5)

fig.suptitle(f"{label}: three chained carries ({S / fps:.1f} s reference)", x=0.015, ha="left", fontsize=12, fontweight="bold")
fig.text(0.015, 0.905, f"Success {100 * succ / N:.1f}% ({succ}/{N} runs, 10 cm criterion, box upright) · "
         f"left: share of runs not yet failed · right: where and how the {len(fails)} failures happened", ha="left", fontsize=9, color=TXT2)
fig.tight_layout(rect=(0, 0, 1, 0.89)); fig.savefig(out, dpi=150, facecolor=SURF)
for n in order: print(n, entered[n], dict(by[n]))
