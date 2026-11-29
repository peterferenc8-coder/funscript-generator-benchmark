"""Two tables for the forum post: (1) the four measures on the six whole videos, (2) recent scripts against older ones.
Run: python bench/blocks/post_whole_and_fresh.py"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench.blocks.multi_metric as mm  # noqa: E402
import bench.blocks.score_blocks as sb  # noqa: E402
from bench.timing_check import load, local_period, signed_turns  # noqa: E402

FULL = {"GoblinScript 0.6.0": ("goblin_raw", "{}.funscript"), "GoblinScript 0.5.1": ("goblin_raw", "{}.v0.5.1.funscript"), "GoblinScript 0.3.0": ("goblin_raw", "{}.v0.3.0.funscript"),
        "DeoVR": None, "FunAutoScripter": ("fas", "{}.funscript"), "FunGen 1": ("fungen1", "{}.funscript"),
        "Funscript-Flow, default": ("fsflow_def", "{}.funscript"), "Funscript-Flow, POV": ("fsflow_pov", "{}.funscript")}


def whole(tv, ref):
    A, B = signed_turns(*tv, sb.MINAMP), signed_turns(*ref, sb.MINAMP); per = local_period(*B)
    ta, da = A; tb, db = B
    k = (ta >= tb[0] - 1) & (ta <= tb[-1] + 1); ta, da = ta[k], da[k]      # the scripted span of the reference
    used, pairs, j0 = np.zeros(len(tb), bool), [], 0
    for i in range(len(ta)):
        while j0 < len(tb) and tb[j0] < ta[i] - 3:
            j0 += 1
        best, bj = 1e9, -1
        for j in range(j0, len(tb)):
            if tb[j] > ta[i] + 3:
                break
            d = abs(ta[i] - tb[j]) / per[j]
            if da[i] == db[j] and not used[j] and d <= sb.FRAC and d < best:
                best, bj = d, j
        if bj >= 0:
            used[bj] = True; pairs.append((i, bj))
    i, j = np.array(pairs).T
    q = 1 / (0.2 * float(np.median(per)))
    vp = sum(mm._vp(np.ascontiguousarray(ta[da == d]), np.ascontiguousarray(tb[db == d]), q) for d in (1, -1)) / len(tb)
    g = np.arange(tb[0], tb[-1], 1 / 25)
    return [sb.f1(len(pairs), len(ta), len(tb)), vp, float(np.corrcoef(np.interp(g, *tv), np.interp(g, *ref))[0, 1]),
            float(np.mean(np.abs(np.interp(ta[i], *tv) - np.interp(tb[j], *ref))))]


def main():
    rows = list(csv.reader(open(Path(__file__).with_name("full_videos.tsv")), delimiter="\t"))
    print("| Script | F1 | Victor–Purpura | Pearson | Depth error | videos |\n|---|---|---|---|---|---|")
    for n, spec in FULL.items():
        R = []
        for slug, video, human, deovr in rows:
            p = Path(deovr) if spec is None else sb.E / "full" / "out" / spec[0] / spec[1].format(slug)
            if p.exists():
                R.append(whole(load(p), load(human)))
        m = np.mean(R, 0); print(f"| {n} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {m[3]:.1f} | {len(R)} |")
    # recent scripts (folder Tests/Fresh, posted Sept-Nov 2026) against the older ones, from the offset_removed-style clip scores
    man = json.loads((sb.CLIPS / "manifest.json").read_text())
    print("\n| Script | group | videos | F1 | Victor–Purpura | Pearson | Depth error |\n|---|---|---|---|---|---|---|")
    for n in ["Goblin 0.6.0", "Goblin 0.5.1", "Goblin 0.3.0", "FunAutoScripter", "FunGen 1"]:
        d, pat = sb.TOOLS[n]; G = {"recent": defaultdict(list), "older": defaultdict(list)}
        for c in man:
            if "/Multi/" in c["source_video"]:
                continue
            p = sb.E / "out" / d / pat.format(id=c["id"])
            if p.exists():
                x = mm.measures(*load(p), mm.prepare(c))
                G["recent" if "/Fresh/" in c["source_video"] else "older"][c["video_slug"]].append([x[k] for k in ("f1", "vp", "pearson", "depth")])
        for g, vids in G.items():
            m = np.nanmean([np.nanmean(v, 0) for v in vids.values()], 0)
            print(f"| {n} | {g} | {len(vids)} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {m[3]:.1f} |")


if __name__ == "__main__":
    main()
