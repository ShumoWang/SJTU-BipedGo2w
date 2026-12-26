"""Systematic gap between measured state and reference, per phase (from a trace_gap *_gap.pt file).

Usage: python plot_ref_gap.py <train_gap.pt> <unseen_gap.pt> <out.png> <label>
Dots: mean (measured - reference); bars: +-1 std over all alive samples in that phase.
"""
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TXT, TXT2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#e0862c"
plt.rcParams.update({"font.size": 9.5, "text.color": TXT, "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2})
PHASES = ["Box on ground (approach / after place)", "Gripped, not yet lifted", "Box lifted (carry)"]


def quantities(d):
    f = d["feat"].float().numpy(); ph = d["phase"].numpy(); al = d["alive"].numpy()
    m, r = f[..., 0, :], f[..., 1, :]
    j = {n: 16 + i for i, n in enumerate(d["leg_joints"])}
    deg = 57.2958
    def dj(*names):
        return np.mean([m[..., j[n]] - r[..., j[n]] for n in names], 0) * deg
    yaw = ((m[..., 8] - r[..., 8]) + 180) % 360 - 180
    cm = {
        "Box fwd of robot": (m[..., 3] - r[..., 3]) * 100,
        "Box left of robot": (m[..., 4] - r[..., 4]) * 100,
        "Box height": (m[..., 5] - r[..., 5]) * 100,
        "Front wheel spacing": (m[..., 9] - r[..., 9]) * 100,
        "Front wheels height (box frame)": ((m[..., 12] - r[..., 12]) + (m[..., 15] - r[..., 15])) * 50,
        "Front wheels inward (box frame)": (-(m[..., 11] - r[..., 11]) + (m[..., 14] - r[..., 14])) * 50,
    }
    ang = {
        "Base pitch": m[..., 1] - r[..., 1],
        "Box tilt fwd/back": m[..., 6] - r[..., 6],
        "Box tilt sideways": m[..., 7] - r[..., 7],
        "Box yaw vs robot": yaw,
        "Front thigh joints": dj("FL_thigh_joint", "FR_thigh_joint"),
        "Front calf joints": dj("FL_calf_joint", "FR_calf_joint"),
        "Rear thigh joints": dj("RL_thigh_joint", "RR_thigh_joint"),
        "Rear calf joints": dj("RL_calf_joint", "RR_calf_joint"),
    }
    return cm, ang, ph, al


def main():
    tr, un, out, label = sys.argv[1:5]
    sets = [("training 72", BLUE, quantities(torch.load(tr))), ("unseen 12", ORANGE, quantities(torch.load(un)))]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), gridspec_kw={"height_ratios": [6, 8]}, sharey="row")
    for row, (key, unit, lim) in enumerate([(0, "cm", 8), (1, "deg", 30)]):
        names = list(sets[0][2][key].keys())
        for p in range(3):
            ax = axes[row, p]
            for k, (sname, col, (cmq, angq, ph, al)) in enumerate(sets):
                q = (cmq, angq)[key]; mk = (ph == p) & al
                for i, n in enumerate(names):
                    x = q[n][mk]; y = i + (k - 0.5) * 0.3
                    mu, sd = x.mean(), x.std()
                    ax.plot([mu - sd, mu + sd], [y, y], color=col, lw=2, alpha=0.35, solid_capstyle="round")
                    ax.plot(mu, y, "o", color=col, ms=6, mec="white", mew=1.2, label=sname if i == 0 else None)
            ax.axvline(0, color="#bbbbbb", lw=1, zorder=0)
            ax.set_yticks(range(len(names)), names); ax.invert_yaxis() if p == 0 else None
            ax.set_xlim(-lim, lim); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
            for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color("#bbbbbb"); ax.tick_params(length=0)
            ax.set_xlabel(f"measured − reference ({unit})")
            if row == 0: ax.set_title(PHASES[p], fontsize=10.5, loc="left", color=TXT)
    axes[0, 2].legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle(f"{label}: systematic gap between the executed motion and its reference", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.935, "dot = mean offset (bias), bar = ±1 std across all alive samples; deterministic actions, friction 0.6", ha="left", fontsize=9, color=TXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=160)


main()
