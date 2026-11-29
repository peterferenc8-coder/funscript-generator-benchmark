"""Whole-video comparison: every tool ran on the full video, like DeoVR did (full_videos.tsv).
Same metric as score_blocks (no amplitude filter). Also scores only inside the span the human
scripted, and after the best constant shift. Run: python bench/blocks/score_full.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench.blocks.score_blocks as sb  # noqa: E402
from bench.timing_check import load, local_period, metronome, signed_turns  # noqa: E402

F = sb.E / "full" / "out"
TOOLS = {"DeoVR": None, "Goblin 0.6.0": ("goblin_raw", "{s}.funscript"), "Goblin 0.5.1": ("goblin_raw", "{s}.v0.5.1.funscript"),
         "Goblin 0.3.0": ("goblin_raw", "{s}.v0.3.0.funscript"), "FunAutoScripter": ("fas", "{s}.funscript"),
         "FSFlow default": ("fsflow_def", "{s}.funscript"), "FSFlow POV": ("fsflow_pov", "{s}.funscript"), "FunGen 1": ("fungen1", "{s}.funscript")}
acc = {n: [] for n in TOOLS}
for line in (Path(__file__).parent / "full_videos.tsv").read_text().splitlines():
    s, v, h, d = line.split("\t")
    tb, vb = load(h); B = signed_turns(tb, vb, sb.MINAMP); per = local_period(*B)
    print(f"\n## {s}: {len(B[0])} human turns, scripted {tb[0]:.0f}-{tb[-1]:.0f} s, metronome {sb.f1(*sb.match(metronome(B), B, per)):.3f}")
    print("| tool | F1 | flipped | best shift | hit % | emitted | F1 in scripted span |\n|---|---|---|---|---|---|---|")
    for n, spec in TOOLS.items():
        p = Path(d) if spec is None else F / spec[0] / spec[1].format(s=s)
        if not p.exists():
            continue
        t, x = load(p); A = signed_turns(t, x, sb.MINAMP); An = signed_turns(t, 100 - x, sb.MINAMP)
        hit, na, nb = sb.match(A, B, per); f = sb.f1(hit, na, nb); fn = sb.f1(*sb.match(An, B, per))
        fl = [sb.f1(*sb.match(A, B, per, l)) for l in sb.LAGS]; i = int(np.argmax(fl))
        k = (A[0] >= tb[0] - 1) & (A[0] <= tb[-1] + 1); fin = sb.f1(*sb.match((A[0][k], A[1][k]), B, per))
        acc[n].append((f, fl[i], fin, max(f, fn)))
        print(f"| {n} | {f:.3f} | {fn:.3f} | {fl[i]:.3f} @ {sb.LAGS[i] * 1000:+.0f} ms | {100 * hit / nb:.0f} | {na} | {fin:.3f} |")
print("\n## mean over videos\n| tool | videos | F1 | best shift | in scripted span | better polarity |\n|---|---|---|---|---|---|")
for n, a in acc.items():
    if a:
        m = np.mean(a, axis=0); print(f"| {n} | {len(a)} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.3f} | {m[3]:.3f} |")
