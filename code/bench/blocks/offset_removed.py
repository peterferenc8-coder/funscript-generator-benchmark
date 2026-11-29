"""The four measures of the forum post with each script's constant time offset removed, humans and tools by the same rule:
per video and per script, ONE shift (-300..+300 ms, 10 ms steps) chosen to give the best timing F1 pooled over that
video's hand-picked clips; then every clip is scored with that shift.
Run: python bench/blocks/offset_removed.py  -> $E/offset_removed.{md,json}"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench.blocks.multi_metric as mm  # noqa: E402
import bench.blocks.score_blocks as sb  # noqa: E402
from bench.timing_check import load, signed_turns  # noqa: E402

LAGS = np.arange(-0.30, 0.3001, 0.01)
K = ["f1", "vp", "pearson", "depth"]
TOOLS = ["Goblin 0.6.0", "Goblin 0.5.1", "Goblin 0.3.0", "FunAutoScripter", "Ours", "FunGen 1", "FunGen 2", "DeoVR (whole video)", "FSFlow default", "FSFlow POV"]


def main():
    man = json.loads((sb.CLIPS / "manifest.json").read_text())
    S = defaultdict(lambda: defaultdict(list))            # (group, script name) -> video -> [(H, t, v)]
    for c in man:
        H = mm.prepare(c)
        if "/Multi/" in c["source_video"]:
            for p in (sb.E / "out" / "human_alt").glob(f"{c['id']}__*.funscript"):
                S[("Human against human", p.stem.split("__")[1])][c["video_slug"]].append((H, *load(p)))
            for n in TOOLS:
                d, pat = sb.TOOLS[n]
                p = sb.E / "out" / d / pat.format(id=c["id"])
                if p.exists():
                    S[(n + " [human videos]", n)][c["video_slug"]].append((H, *load(p)))
        else:
            for n in TOOLS:
                d, pat = sb.TOOLS[n]
                p = sb.E / "out" / d / pat.format(id=c["id"])
                if p.exists():
                    S[(n, n)][c["video_slug"]].append((H, *load(p)))
            S[("Metronome", "Metronome")][c["video_slug"]].append((H, *mm.baselines(H)["Metronome"]))
    res = defaultdict(lambda: defaultdict(list))          # group -> video -> [(raw, shifted, offset)]
    for (g, n), vids in S.items():
        for vid, clips in vids.items():
            hits = np.zeros((len(LAGS), 3))
            for H, t, v in clips:
                A = signed_turns(t, v, sb.MINAMP)
                hits += np.array([sb.match(A, H["B"], H["per"], lag) for lag in LAGS])
            f = np.array([sb.f1(*h) for h in hits])
            ok = LAGS[f >= f.max() - 0.005]
            off = float(ok[np.argmin(np.abs(ok - np.median(ok)))])
            raw = np.nanmean([[mm.measures(t, v, H)[k] for k in K] for H, t, v in clips], 0)
            sh = np.nanmean([[mm.measures(t - off, v, H)[k] for k in K] for H, t, v in clips], 0)
            res[g][vid].append((raw, sh, off))
        print(g, n, file=sys.stderr)
    out, lines = {}, ["| script | videos | " + " | ".join(f"{k} as posted | {k} offset removed" for k in K) + " | median offset ms | largest ms |", "|" + "---|" * (2 * len(K) + 4)]
    for g, vids in res.items():
        raw = np.nanmean([np.nanmean([r[0] for r in rr], 0) for rr in vids.values()], 0)
        sh = np.nanmean([np.nanmean([r[1] for r in rr], 0) for rr in vids.values()], 0)
        offs = np.array([1000 * r[2] for rr in vids.values() for r in rr])
        out[g] = dict(videos=len(vids), clips=sum(len(S[k][v]) for k in S if k[0] == g for v in S[k]) if g != "Human against human" else None, raw=dict(zip(K, raw.tolist())), shifted=dict(zip(K, sh.tolist())), offsets_ms=offs.tolist())
        lines.append(f"| {g} | {len(vids)} | " + " | ".join(f"{a:.2f} | {b:.2f}" for a, b in zip(raw, sh)) + f" | {np.median(np.abs(offs)):.0f} (signed {np.median(offs):+.0f}) | {np.abs(offs).max():.0f} |")
    (sb.E / "offset_removed.json").write_text(json.dumps(out))
    (sb.E / "offset_removed.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
