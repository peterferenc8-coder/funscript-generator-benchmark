"""Score every generator on the hand-picked 100-action blocks.

Metric: turning-point timing F1, tolerance 20% of the local human stroke period, same-direction
one-to-one matching (bench.timing_check). NO amplitude filter here: a turn is any change of
direction of at least MINAMP = 0.5 units, so a hold counts once and nothing else is dropped.
(Everything before this benchmark was scored with a 15-unit filter; those numbers are not
comparable to these.)

Per clip and tool it records F1 as emitted, F1 at the better polarity, F1 after the best constant
lag (+-200 ms), how many human turns were hit, and how many tool turns matched nothing.

Run:  python bench/blocks/score_blocks.py            -> prints tables, writes $E/scores.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.timing_check import load, local_period, metronome, signed_turns  # noqa: E402

CLIPS = Path("/path/to/Tests/Blocks100")
E = Path("/path/to/Fast/blocks_eval")
MINAMP = 0.5
FRAC = 0.20
LAGS = np.arange(-0.20, 0.2001, 0.01)
# column name -> (folder under $E/out, file name pattern)
TOOLS = {
    "Goblin 0.6.0": ("goblin_raw", "{id}.funscript"),
    "Goblin 0.5.1": ("goblin_raw", "{id}.v0.5.1.funscript"),
    "Goblin 0.3.0": ("goblin_raw", "{id}.v0.3.0.funscript"),
    "FunAutoScripter": ("fas", "{id}.funscript"),
    "FSFlow POV": ("fsflow_pov", "{id}.funscript"),
    "FSFlow default": ("fsflow_def", "{id}.funscript"),
    "FunGen 1": ("fungen1", "{id}.funscript"),
    "FunGen 2": ("fungen2", "{id}.funscript"),
    "Ours": ("ours", "{id}.funscript"),
    "DeoVR (whole video)": ("deovr", "{id}.funscript"),
}


def match(A, B, per, lag=0.0):
    """(hits, n_tool, n_human) for tool turns A against human turns B."""
    ta, da = A
    tb, db = B
    if len(ta) == 0 or len(tb) == 0:
        return 0, len(ta), len(tb)
    D = np.abs((ta - lag)[:, None] - tb[None, :])
    ok = (da[:, None] == db[None, :]) & (D <= FRAC * per[None, :])
    ii, jj = np.nonzero(ok)
    order = np.argsort((D / per[None, :])[ii, jj], kind="stable")
    ua, ub, hit = set(), set(), 0
    for i, j in zip(ii[order], jj[order]):
        if i not in ua and j not in ub:
            ua.add(i); ub.add(j); hit += 1
    return hit, len(ta), len(tb)


def f1(h, na, nb):
    p, r = (h / na if na else 0.0), (h / nb if nb else 0.0)
    return 2 * p * r / (p + r) if p + r else 0.0


def score(pred, B, per, dur):
    t, v = load(pred)
    k = (t >= 0) & (t <= dur + 0.05)
    t, v = t[k], v[k]
    A, An = signed_turns(t, v, MINAMP), signed_turns(t, 100.0 - v, MINAMP)
    h, na, nb = match(A, B, per)
    hn = match(An, B, per)[0]
    best = A if h >= hn else An
    lag_f1 = max(f1(*match(best, B, per, lag)) for lag in LAGS)
    return dict(f1=f1(h, na, nb), f1_best=f1(max(h, hn), na, nb), f1_lag=lag_f1, flipped=bool(hn > h),
                hits=h, tool_turns=na, human_turns=nb, extra=na - h, actions=int(len(t)))


def main():
    man = json.loads((CLIPS / "manifest.json").read_text())
    # blocks from the multi-scripter videos (Tests/Multi) are a separate set: human-vs-human
    man = [c for c in man if ("/Multi/" in c["source_video"]) == ("--multi" in sys.argv)]
    rows = []
    for c in man:
        tb, vb = load(CLIPS / f"{c['id']}.funscript")
        B = signed_turns(tb, vb, MINAMP)
        per = local_period(*B)
        r = dict(id=c["id"], video=c["video_slug"], category=c["category"], hard=c["hard"],
                 duration=c["duration_s"], human_turns=int(len(B[0])), tools={},
                 metronome=f1(*match(metronome(B), B, per)))
        for name, (d, pat) in TOOLS.items():
            p = E / "out" / d / pat.format(id=c["id"])
            if p.exists():
                try:
                    r["tools"][name] = score(p, B, per, c["duration_s"])
                except Exception as e:  # noqa: BLE001  (an empty or broken script scores zero)
                    r["tools"][name] = dict(f1=0.0, f1_best=0.0, f1_lag=0.0, flipped=False, hits=0,
                                            tool_turns=0, human_turns=int(len(B[0])), extra=0, actions=0, error=str(e))
        rows.append(r)
    (E / "scores.json").write_text(json.dumps(rows, indent=1))

    names = [n for n in TOOLS if any(n in r["tools"] for r in rows)]
    cell = lambda r, n, k="f1": r["tools"][n][k] if n in r["tools"] else np.nan  # noqa: E731
    hdr = "| clip | category | s | " + " | ".join(names) + " | Metronome |"
    print(hdr); print("|" + "---|" * (len(names) + 4))
    for r in rows:
        vals = [cell(r, n) for n in names]
        top = np.nanmax(vals) if np.isfinite(vals).any() else -1
        print(f"| {r['id']} | {r['category']}{' (hard)' if r['hard'] else ''} | {r['duration']:.0f} | " +
              " | ".join("—" if np.isnan(x) else (f"**{x:.2f}**" if x == top else f"{x:.2f}") for x in vals) +
              f" | {r['metronome']:.2f} |")

    def summary(title, key, sel=lambda r: True):
        sub = [r for r in rows if sel(r)]
        if not sub:
            return
        print(f"| **{title}** (n={len(sub)}) | | | " + " | ".join(
            "—" if not any(n in r["tools"] for r in sub) else f"{np.nanmean([cell(r, n, key) for r in sub]):.3f}"
            for n in names) + f" | {np.mean([r['metronome'] for r in sub]):.3f} |")

    print("\n" + hdr.replace("| clip | category | s |", "| summary | | |")); print("|" + "---|" * (len(names) + 4))
    summary("mean F1, as emitted", "f1")
    summary("mean F1, better polarity", "f1_best")
    summary("mean F1, best lag per clip", "f1_lag")
    byv = defaultdict(list)
    for r in rows:
        byv[r["video"]].append(r)
    print(f"| **mean over {len(byv)} videos** | | | " + " | ".join(
        f"{np.nanmean([np.nanmean([cell(r, n) for r in rr]) for rr in byv.values()]):.3f}" for n in names) +
        f" | {np.mean([np.mean([r['metronome'] for r in rr]) for rr in byv.values()]):.3f} |")
    summary("without povcreamy (sync suspect)", "f1", lambda r: r["video"] != "povcreamy")
    summary("blocks under 20 s", "f1", lambda r: r["duration"] < 20)
    summary("blocks 20 s and over", "f1", lambda r: r["duration"] >= 20)
    summary("marked hard", "f1", lambda r: r["hard"])
    for cat in ("blowjob", "handjob", "reverse cowgirl", "doggy", "missionary"):
        summary(f"category contains '{cat}'", "f1", lambda r, cat=cat: cat in r["category"])
    print("\nhits per 100 human turns / extra turns per 100 human turns:")
    for n in names:
        sub = [r["tools"][n] for r in rows if n in r["tools"]]
        H = sum(s["human_turns"] for s in sub)
        print(f"  {n:16s} hits {100 * sum(s['hits'] for s in sub) / H:5.1f}   extra {100 * sum(s['extra'] for s in sub) / H:6.1f}"
              f"   flipped clips {sum(s['flipped'] for s in sub)}/{len(sub)}")
    print(f"\nhuman turns per block: min {min(r['human_turns'] for r in rows)}, "
          f"median {int(np.median([r['human_turns'] for r in rows]))}, max {max(r['human_turns'] for r in rows)}")


if __name__ == "__main__":
    main()
