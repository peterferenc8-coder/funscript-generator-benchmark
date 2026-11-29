import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, sys
BG, INK, DIM, SCRIPT, DEV = "#1b1e24", "#dddddd", "#8b93a1", "#dddddd", "#4da3ff"
pts = [(0, 0), (300, 100), (600, 0), (900, 100)]
def seg(u, a=0.3):                      # accelerate for a, cruise, brake for a (fractions of the stroke)
    v = 1 / (1 - a)
    return np.where(u < a, v * u * u / (2 * a), np.where(u > 1 - a, 1 - v * (1 - u) ** 2 / (2 * a), v * (u - a / 2)))
fig, ax = plt.subplots(figsize=(6.9, 3.3), dpi=200, facecolor=BG); ax.set_facecolor(BG)
T, P = [], []
for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
    u = np.linspace(0, 1, 200); T += list(t0 + u * (t1 - t0)); P += list(p0 + (p1 - p0) * seg(u))
ax.plot(T, P, color=DEV, lw=2, solid_capstyle="round", zorder=3)
ax.plot(*zip(*pts), color=SCRIPT, lw=1.5, ls=(0, (4, 3)), marker="o", ms=7, mfc=SCRIPT, mec=BG, mew=2, zorder=4)
ax.annotate("what the script says:\nstraight lines between actions", (450, 50), (505, 86), color=INK, fontsize=9, va="center",
            arrowprops=dict(arrowstyle="-", color=DIM, lw=0.8, shrinkB=3))
ax.annotate("what the device does:\nspeeds up, holds speed, slows down", (62, 9), (95, 2), color=INK, fontsize=9, va="center",
            arrowprops=dict(arrowstyle="-", color=DEV, lw=0.8, shrinkB=3))
ax.set_xlim(-25, 925); ax.set_ylim(-9, 109); ax.set_yticks([0, 50, 100]); ax.set_xticks([0, 300, 600, 900])
ax.set_xlabel("time (ms)", color=DIM, fontsize=9); ax.set_ylabel("position", color=DIM, fontsize=9)
ax.tick_params(colors=DIM, labelsize=8, length=0); ax.grid(axis="y", color="#2c313a", lw=0.8); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(sys.argv[1], facecolor=BG)
