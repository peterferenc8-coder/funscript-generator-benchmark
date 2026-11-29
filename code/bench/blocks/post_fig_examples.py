"""Example pictures for the forum post: what agreement and disagreement look like, human vs human and tool vs human.
Run: python bench/blocks/post_fig_examples.py   -> bench/post/img/ex_*.png"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench.blocks.score_blocks as sb  # noqa: E402
from bench.timing_check import load, local_period, signed_turns  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "post" / "img"
BG, INK, DIM, GRID = "#1b1e24", "#dddddd", "#8b93a1", "#2c313a"
REF, C1, C2, C3, C4 = "#e6e6e6", "#4da3ff", "#f2a03d", "#5fd39a", "#ff7a66"
ALT = sb.E / "out" / "human_alt"
TOOL = lambda d, pat="{id}.funscript": (lambda cid: sb.E / "out" / d / pat.format(id=cid))  # noqa: E731
HUM = lambda who: (lambda cid: ALT / f"{cid}__{who}.funscript")  # noqa: E731
# name -> (clip, window start s, window length s, title, reference label, [(label, path function, colour)])
FIGS = {
    "ex_humans_agree": ("sladki_secretary_b01", 6, 8, "Two humans who agree", "roa", [("DJKong", HUM("DJKong"), C1)]),
    "ex_humans_delay": ("luxury_breakfast_b01", 4.5, 5, "Two humans, same strokes, one about 120 ms earlier", "Lostvector", [("spaceguy4820", HUM("spaceguy4820"), C1)]),
    "ex_humans_detail": ("daisy_rae_b01", 0, 11.7, "Two humans, same movement, different detail", "GoonerScriptz", [("Mixer", HUM("Mixer"), C1)]),
    "ex_tool_agrees": ("brattysis_b01", 6, 8, "A tool that follows the human script", "Human", [("GoblinScript 0.6.0", TOOL("goblin_raw"), C1)]),
    "ex_tool_differs": ("brattysis_b02", 6, 8, "Same clip, one tool follows, one does not", "Human", [("GoblinScript 0.6.0", TOOL("goblin_raw"), C1), ("FunAutoScripter", TOOL("fas"), C2)]),
    "ex_goblin_agrees2": ("comatozzeshe_had_nowhere_b02", 5, 5, "GoblinScript and the human script, another clip", "Human", [("GoblinScript 0.6.0", TOOL("goblin_raw"), C1)]),
    # names starting with ex_size print the typical stroke size instead of F1 and Pearson
    "ex_size_deovr": ("canelitta_celebration_fu_b01", 4, 8, "Same clip, three tools: who gets the stroke size right?", "Human",
                      [("DeoVR", TOOL("deovr"), C4), ("GoblinScript 0.6.0", TOOL("goblin_raw"), C1), ("FunGen 2", TOOL("fungen2"), C3)]),
    # a list inside the list = several scripts drawn in one panel
    "ex_goblin_versions": ("your_favorite_handsfree__b03", 8, 8, "Three GoblinScript versions on the same clip", "Human",
                           [[("0.6.0", TOOL("goblin_raw"), C1), ("0.5.1", TOOL("goblin_raw", "{id}.v0.5.1.funscript"), C2), ("0.3.0", TOOL("goblin_raw", "{id}.v0.3.0.funscript"), C3)]]),
}


def draw(name, cid, a, w, title, reflab, others):
    t, v = load(sb.CLIPS / f"{cid}.funscript")
    B = signed_turns(t, v, sb.MINAMP); per = local_period(*B)
    n = len(others)
    fig, axes = plt.subplots(n, 1, figsize=(6.9, 2.3 * n + 0.35), dpi=200, facecolor=BG, sharex=True, squeeze=False)
    for ax, grp in zip(axes[:, 0], others):
        grp = grp if isinstance(grp, list) else [grp]
        ax.set_facecolor(BG)
        ax.plot(t, v, color=REF, lw=1.6, ls=(0, (4, 2.5)), label=reflab, zorder=3)
        g = np.arange(0, t[-1], 0.04); fs = []
        for lab, pf, col in grp:
            tt, vv = load(pf(cid)); A = signed_turns(tt, vv, sb.MINAMP)
            fs.append(sb.f1(*sb.match(A, B, per)))
            r = float(np.corrcoef(np.interp(g, t, v), np.interp(g, tt, vv))[0, 1])
            ax.plot(tt, vv, color=col, lw=2 if len(grp) == 1 else 1.5, label=lab, zorder=4, solid_joinstyle="round")
        f = fs[0]
        ax.set_xlim(a, a + w); ax.set_ylim(-6, 106); ax.set_yticks([0, 50, 100])
        ax.tick_params(colors=DIM, labelsize=8, length=0); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_ylabel("position", color=DIM, fontsize=9)
        leg = ax.legend(loc="upper left", bbox_to_anchor=(0, 1.17), ncol=4, frameon=False, fontsize=9, handlelength=2.2, columnspacing=1.5)
        for x in leg.get_texts():
            x.set_color(INK)
        if name.startswith("ex_size"):
            med = lambda x, y: float(np.median(np.abs(np.diff(np.interp(signed_turns(x, y, sb.MINAMP)[0], x, y)))))  # noqa: E731
            k = (tt >= 0) & (tt <= t[-1])
            note = f"typical stroke size: {med(tt[k], vv[k]):.0f}, human {med(t, v):.0f}"
        else:
            note = f"whole clip: F1 {f:.2f} · Pearson {r:.2f}" if len(grp) == 1 else "whole clip, F1: " + " · ".join(f"{x:.2f}" for x in fs)
        ax.text(1, 1.06, note.replace("-", "−"), transform=ax.transAxes, ha="right", color=DIM, fontsize=9)
    axes[-1, 0].set_xlabel("seconds into the clip", color=DIM, fontsize=9)
    fig.suptitle(title, color=INK, fontsize=11, x=0.012, y=0.995, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1.03 if n == 1 else 1.0)); fig.savefig(OUT / f"{name}.png", facecolor=BG); plt.close(fig)
    print(name, cid)


if __name__ == "__main__":
    for k, a in FIGS.items():
        if len(sys.argv) < 2 or k in sys.argv:
            draw(k, *a)
