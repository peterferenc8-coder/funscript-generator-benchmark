"""Human-against-human agreement: independent scripts of the same video by different scripters,
scored with the same measures as the tools (bench/blocks/multi_metric.py).

Each script in turn is the reference. Its scripted part is cut into consecutive 100-action blocks
(like the benchmark's hand-picked blocks, but taken automatically, so pauses and messy parts are
included), and the other scripter's script over the same seconds is scored against it.
Reported as emitted and after removing the pair's constant time offset.

Run: python bench/blocks/human_ceiling.py   -> prints tables, writes $E/human_ceiling.json
"""
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench.blocks.multi_metric as mm  # noqa: E402
from bench.blocks.multi_metric import METRICS, load, sb  # noqa: E402
from bench.timing_check import local_period, signed_turns  # noqa: E402

H = sb.E / "humans"
# video -> {scripter: (thread, filename pattern)}; only scripts verified independent (few shared
# timestamps, not edits of each other) and for the same cut
SETS = {
    "Kate Kuray - Barbie in Socks": {"dude69": ("4913", "*"), "TdotONY": ("37207", "*"), "qweer": ("196440", "*")},
    "SladkiSlivki - Secretary": {"anon12036825": ("28004", "*"), "DJKong": ("30175", "*"), "roa": ("281371", "*rescript_roa*")},
    "Luxury Girl - Rock Paper Scissors": {"Nodude": ("19946", "*Vibro-less*"), "qweer": ("100729", "*")},
    "Eva Elfie - Titjob": {"Cimmy3111": ("147951", "*Eva_Elfie.funscript"), "Slibowitz": ("181343", "*")},
    "Luxury Girl - Breakfast": {"spaceguy4820": ("43872", "*"), "Lostvector": ("319025", "Luxury Girl - Sloppy Deep Blowjob.funscript")},
    "SladkiSlivki - Hard DeepThroat": {"Cerbere": ("7548", "*"), "Lostvector": ("318073", "SladkiSlivki - Deep Throat.funscript")},
    "Daisy Rae - HeavenPOV": {"GoonerScriptz": ("112464", "HeavenPOV Daisy Rae POV Blowjob.funscript"), "Mixer": ("218602", "*")},
}
DIRS = {"Kate Kuray - Barbie in Socks": "kuray_barbie", "SladkiSlivki - Secretary": "sladki_secretary", "Luxury Girl - Rock Paper Scissors": "luxury_rps",
        "Eva Elfie - Titjob": "eva_titjob", "Luxury Girl - Breakfast": "luxury_breakfast", "SladkiSlivki - Hard DeepThroat": "sladki_hard",
        "Daisy Rae - HeavenPOV": "daisy_rae"}
N = 100


def cut(t, v, a, b):
    g = np.concatenate([[a], t[(t > a) & (t < b)], [b]])
    return g - a, np.interp(g, t, v)


def _f1_at(A, B, per, lag):
    """timing F1 of turns A moved by -lag against B; banded greedy match, for whole videos"""
    ta, da = A[0] - lag, A[1]
    tb, db = B
    used, hit, j0 = np.zeros(len(tb), bool), 0, 0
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
            used[bj] = True; hit += 1
    return sb.f1(hit, len(ta), len(tb))


def offset(ref, oth):
    """constant time offset (other minus reference): the shift, -300..+300 ms, that gives the best timing F1
    over the whole two scripts. (The earlier version took the median time difference of the turns that
    already matched, which underestimates any offset near or beyond the matching window.)"""
    B = signed_turns(*ref, sb.MINAMP); A = signed_turns(*oth, sb.MINAMP)
    if len(A[0]) == 0 or len(B[0]) == 0:
        return 0.0
    per = local_period(*B)
    lags = np.arange(-0.30, 0.3001, 0.01)
    fs = np.array([_f1_at(A, B, per, lag) for lag in lags])
    best = lags[fs >= fs.max() - 0.005]              # centre of the plateau, not its first sample
    return float(best[np.argmin(np.abs(best - np.median(best)))])


def main():
    out = []
    for video, who in SETS.items():
        S = {}
        for name, (thread, pat) in who.items():
            f = sorted(glob.glob(str(H / DIRS[video] / thread / pat)))
            assert f, (video, name)
            S[name] = load(f[0])
        for a, b in itertools.permutations(S, 2):       # a = reference, b = scored
            (ta, va), (tb, vb) = S[a], S[b]
            lo, hi = max(ta[0], tb[0]), min(ta[-1], tb[-1])
            idx = np.where((ta >= lo) & (ta <= hi))[0]
            off = offset(S[a], S[b])
            blocks = []
            for s in range(0, len(idx) - N + 1, N):
                t0, t1 = ta[idx[s]], ta[idx[s + N - 1]]
                if not 5 <= t1 - t0 <= 120:
                    continue
                Hh = mm.prepare_tv(*cut(ta, va, t0, t1), t1 - t0)
                if len(Hh["B"][0]) < 10:
                    continue
                r = dict(start=float(t0), dur=float(t1 - t0), raw=mm.measures(*cut(tb, vb, t0, t1), Hh),
                         shifted=mm.measures(*cut(tb - off, vb, t0, t1), Hh))
                bt, bv = mm.baselines(Hh)["Metronome"]
                r["metronome"] = mm.measures(bt, bv, Hh)
                blocks.append(r)
            out.append(dict(video=video, reference=a, scored=b, offset_ms=1000 * off, blocks=blocks))
            print(f"\r{video}: {b} against {a}: {len(blocks)} blocks", end=" " * 20, file=sys.stderr)
    (sb.E / "human_ceiling.json").write_text(json.dumps(out))

    m = lambda rows, k, w: float(np.mean([r[w][k] for r in rows]))  # noqa: E731
    fmt = {"f1": "{:.2f}", "pearson": "{:.2f}", "vp": "{:.2f}", "dtw": "{:.1f}", "el_amp": "{:.2f}", "el_phase": "{:.2f}", "phase": "{:.2f}", "w_speed": "{:.0f}", "w_pos": "{:.1f}"}
    hd = ["F1", "Pearson", "V-P", "DTW", "el amp", "el phase", "phase", "W speed", "W pos"]
    print("\n\n| video | scored against reference | blocks | offset | " + " | ".join(hd) + " | F1 offset removed | metronome F1 |")
    print("|" + "---|" * (len(hd) + 6))
    per_video = {}
    for o in out:
        if not o["blocks"]:
            continue
        b = o["blocks"]
        print(f"| {o['video']} | {o['scored']} vs {o['reference']} | {len(b)} | {o['offset_ms']:+.0f} ms | " +
              " | ".join(fmt[k].format(m(b, k, "raw")) for k in METRICS) + f" | {m(b, 'f1', 'shifted'):.2f} | {m(b, 'f1', 'metronome'):.2f} |")
        per_video.setdefault(o["video"], []).append(o)
    print("\n| summary (mean over videos of the mean over scripter pairs) | " + " | ".join(hd) + " |"); print("|" + "---|" * (len(hd) + 1))
    for w, lab in (("raw", "human vs human, as posted"), ("shifted", "human vs human, constant offset removed"), ("metronome", "metronome on the same blocks")):
        print(f"| {lab} | " + " | ".join(fmt[k].format(np.mean([np.mean([m(o['blocks'], k, w) for o in os_]) for os_ in per_video.values()])) for k in METRICS) + " |")
    f1s = [m(o["blocks"], "f1", "raw") for o in out if o["blocks"]]
    print(f"\npairs (directed): {len(f1s)}; F1 as posted ranges {min(f1s):.2f} to {max(f1s):.2f}; "
          f"absolute offsets between scripters: median {np.median([abs(o['offset_ms']) for o in out]):.0f} ms, max {max(abs(o['offset_ms']) for o in out):.0f} ms")


REF = {"kuray_barbie": "qweer", "sladki_secretary": "roa", "luxury_rps": "qweer", "eva_titjob": "Slibowitz", "luxury_breakfast": "Lostvector",
       "sladki_hard": "Lostvector", "daisy_rae": "GoonerScriptz"}   # whose script the clip picker showed
SEL = Path(__file__).resolve().parents[1] / "clip_picker" / "selections.json"


def picked():
    """Same comparison on the hand-picked 100-action blocks (clip picker, folder Tests/Multi): the
    block is 100 actions of the reference scripter, the other scripter(s) are scored on the same seconds."""
    sel = json.loads(SEL.read_text())
    sel = sel if isinstance(sel, list) else sel.get("selections", list(sel.values()))
    slug2video = {v: k for k, v in DIRS.items()}
    mf = sb.CLIPS / "manifest.json"
    by_uid = {c["picker_uid"]: c["id"] for c in json.loads(mf.read_text())} if mf.exists() else {}
    alt = sb.E / "out" / "human_alt"; alt.mkdir(parents=True, exist_ok=True)
    rows = []
    for x in sel:
        if "/Multi/" not in x["video"]:
            continue
        slug = Path(x["video"]).stem
        who = SETS[slug2video[slug]]
        S = {n: load(sorted(glob.glob(str(H / slug / th / pat)))[0]) for n, (th, pat) in who.items()}
        ref = REF[slug]
        a, b = x["start_s"], x["end_s"]
        Hh = mm.prepare_tv(*cut(*S[ref], a, b), b - a)
        bt, bv = mm.baselines(Hh)["Metronome"]
        r = dict(video=slug, start=a, dur=b - a, category=x.get("category", ""), hard=bool(x.get("hard")), reference=ref,
                 metronome=mm.measures(bt, bv, Hh), others={})
        for n in S:
            if n == ref:
                continue
            off = offset(S[ref], S[n])
            r["others"][n] = dict(offset_ms=1000 * off, raw=mm.measures(*cut(*S[n], a, b), Hh),
                                  shifted=mm.measures(*cut(S[n][0] - off, S[n][1], a, b), Hh))
        cid = by_uid.get(x.get("uid"))
        if cid:   # the other scripters, cut to this block as posted, for the compare page
            for n in r["others"]:
                t, v = cut(*S[n], a, b)
                (alt / f"{cid}__{n}.funscript").write_text(json.dumps(dict(version="1.0", actions=[dict(at=int(round(1000 * q)), pos=int(round(w))) for q, w in zip(t, v)],
                                                                         metadata=dict(creator=n, reference=ref))))
        rows.append(r)
    (sb.E / "human_ceiling_picked.json").write_text(json.dumps(rows))
    K = ["f1", "pearson", "vp", "depth", "dtw", "el_amp", "phase"]
    print(f"{len(rows)} hand-picked blocks on {len({r['video'] for r in rows})} videos\n")
    print("| block | s | reference | other scripter | F1 | F1 offset removed | Pearson | DTW | metronome F1 |"); print("|" + "---|" * 9)
    for r in rows:
        for n, m in r["others"].items():
            print(f"| {r['video']} @{r['start']:.0f}s {r['category']}{' (hard)' if r['hard'] else ''} | {r['dur']:.0f} | {r['reference']} | {n} ({m['offset_ms']:+.0f} ms) | "
                  f"{m['raw']['f1']:.2f} | {m['shifted']['f1']:.2f} | {m['raw']['pearson']:.2f} | {m['raw']['dtw']:.1f} | {r['metronome']['f1']:.2f} |")
    print("\n| per video (mean over blocks and other scripters) | blocks | " + " | ".join(K) + " | F1 offset removed | Pearson offset removed | metronome F1 |"); print("|" + "---|" * (len(K) + 5))
    tot = {}
    for v in dict.fromkeys(r["video"] for r in rows):
        rr = [r for r in rows if r["video"] == v]
        g = lambda w, k: float(np.nanmean([m[w][k] for r in rr for m in r["others"].values()]))  # noqa: E731
        tot[v] = ([g("raw", k) for k in K], g("shifted", "f1"), g("shifted", "pearson"), float(np.mean([r["metronome"]["f1"] for r in rr])))
        print(f"| {v} | {len(rr)} | " + " | ".join(f"{x:.2f}" for x in tot[v][0]) + f" | {tot[v][1]:.2f} | {tot[v][2]:.2f} | {tot[v][3]:.2f} |")
    print("| **mean over videos** | | " + " | ".join(f"**{np.mean([t[0][i] for t in tot.values()]):.2f}**" for i in range(len(K))) +
          f" | **{np.mean([t[1] for t in tot.values()]):.2f}** | **{np.mean([t[2] for t in tot.values()]):.2f}** | **{np.mean([t[3] for t in tot.values()]):.2f}** |")


if __name__ == "__main__":
    picked() if "--picked" in sys.argv else main()
