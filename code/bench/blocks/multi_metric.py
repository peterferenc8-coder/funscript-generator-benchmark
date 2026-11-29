"""Several similarity measures per tool on the 100-action blocks, not only timing F1.

Per block and script (as emitted, no polarity or time correction):
  f1          timing F1 of turns (20% of local period tolerance, same direction)           higher better
  pearson     Pearson r of position on a 25 Hz grid                                       higher better
  vp          Victor-Purpura distance between turn trains (peaks and valleys kept apart),
              shifting a turn by 20% of the block's stroke period costs 1, adding or
              deleting one costs 1; divided by the number of human turns                  lower better
  dtw         dynamic time warping, band = 25% of the stroke period; mean absolute
              position difference along the warping path (position units)                lower better
  el_amp      Srivastava-Klassen elastic AMPLITUDE distance (L2 between square-root
              velocity functions after optimal warping, warp limited to +-1 s), as a
              fraction of the human script's own norm: 0 = same shape, 1 = a still script  lower better
  el_phase    Srivastava-Klassen PHASE distance (how much warping that took, radians)     lower better
  phase       mean cos of the phase difference; phase runs 0 at a peak, pi at a valley.
              1 = in step, 0 = unrelated, -1 = upside down                                higher better
  w_speed     Wasserstein distance between speed distributions (units/s)                  lower better
  w_pos       Wasserstein distance between position distributions (units)                 lower better
plus plain descriptives (strokes per second, median stroke time and size, mean speed).

Baselines scored the same way: a metronome (right count, even tempo, human's typical top and
bottom), a still script, and three altered copies of the human script (100 ms late, half size,
upside down) that show what each measure reacts to.

Run: python bench/blocks/multi_metric.py   -> prints tables, writes $E/multimetric.{json,csv}
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from numba import njit
from scipy.stats import wasserstein_distance

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench.blocks.score_blocks as sb  # noqa: E402
from bench.timing_check import load, local_period, signed_turns  # noqa: E402

HZ = 25.0
SKIP = {"FunGen 2", "DeoVR (whole video)"}
HIGHER = {"f1", "pearson", "phase"}
METRICS = ["f1", "pearson", "vp", "dtw", "el_amp", "el_phase", "phase", "w_speed", "w_pos"]
FAMILY = {"f1": "Timing F1", "pearson": "Pearson", "vp": "Victor-Purpura", "dtw": "DTW", "el_amp": "Elastic", "el_phase": "Elastic",
          "phase": "Phase", "w_speed": "Wasserstein", "w_pos": "Wasserstein"}


@njit(cache=True)
def _vp(a, b, q):
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1))
    for i in range(n + 1):
        D[i, 0] = i
    for j in range(m + 1):
        D[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + q * abs(a[i - 1] - b[j - 1]))
    return D[n, m]


@njit(cache=True)
def _dtw(x, y, band):
    n, m = len(x), len(y)
    INF = 1e18
    D = np.full((n + 1, m + 1), INF)
    L = np.zeros((n + 1, m + 1))
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            c = abs(x[i - 1] - y[j - 1])
            best, bl = D[i - 1, j - 1], L[i - 1, j - 1]
            if D[i - 1, j] < best:
                best, bl = D[i - 1, j], L[i - 1, j]
            if D[i, j - 1] < best:
                best, bl = D[i, j - 1], L[i, j - 1]
            D[i, j] = best + c
            L[i, j] = bl + 1
    return D[n, m] / max(1.0, L[n, m])


@njit(cache=True)
def _elastic(q1, q2, band, MV):
    """min over warps g of ||q1 - (q2 o g) sqrt(g')||^2 on a unit interval, and int sqrt(g')"""
    n = len(q1)
    INF = 1e18
    E = np.full((n, n), INF)
    S = np.zeros((n, n))            # accumulated int sqrt(g') along the best path
    E[0, 0] = 0.0
    dt = 1.0 / (n - 1)
    for i in range(1, n):
        for j in range(max(1, i - band), min(n - 1, i + band) + 1):
            for k in range(MV.shape[0]):
                di, dj = MV[k, 0], MV[k, 1]
                pi, pj = i - di, j - dj
                if pi < 0 or pj < 0 or E[pi, pj] >= INF:
                    continue
                sl = dj / di
                rt = np.sqrt(sl)
                c = 0.0
                for s in range(1, di + 1):
                    g = pj + s * sl
                    g0 = int(g)
                    if g0 >= n - 1:
                        v = q2[n - 1]
                    else:
                        v = q2[g0] + (g - g0) * (q2[g0 + 1] - q2[g0])
                    d = q1[pi + s] - v * rt
                    c += d * d * dt
                if E[pi, pj] + c < E[i, j]:
                    E[i, j] = E[pi, pj] + c
                    S[i, j] = S[pi, pj] + rt * di * dt
    return E[n - 1, n - 1], S[n - 1, n - 1]


MOVES = np.array([(a, b) for a in range(1, 6) for b in range(1, 6) if np.gcd(a, b) == 1], dtype=np.int64)


def srvf(f, n):
    d = np.gradient(f) * (n - 1)
    return np.sign(d) * np.sqrt(np.abs(d))


def phase_of(t, v, grid):
    tt, dd = signed_turns(t, v, sb.MINAMP)
    if len(tt) < 2:
        return None
    ph = (0.0 if dd[0] > 0 else np.pi) + np.pi * np.arange(len(tt))
    out = np.interp(grid, tt, ph)
    out[(grid < tt[0]) | (grid > tt[-1])] = np.nan
    return out


def describe(t, v, dur):
    tt, _ = signed_turns(t, v, sb.MINAMP)
    pv = np.interp(tt, t, v) if len(tt) else np.empty(0)
    g = np.concatenate([[0.0], t[(t > 0) & (t < dur)], [dur]])
    return dict(strokes_per_s=len(tt) / dur, stroke_time=float(np.median(np.diff(tt))) if len(tt) > 1 else np.nan,
                stroke_size=float(np.median(np.abs(np.diff(pv)))) if len(tt) > 1 else 0.0,
                speed=float(np.abs(np.diff(np.interp(g, t, v))).sum() / dur))


def depth_error(t, v, A, H):
    """mean |height difference| (0-100 units) at the turns that the timing match paired up; nan below 4 pairs"""
    (ta, da), (tb, db), per = A, H["B"], H["per"]
    if len(ta) == 0 or len(tb) == 0:
        return float("nan")
    D = np.abs(ta[:, None] - tb[None, :])
    ii, jj = np.nonzero((da[:, None] == db[None, :]) & (D <= sb.FRAC * per[None, :]))
    ua, ub, pa = set(), set(), []
    for k in np.argsort((D / per[None, :])[ii, jj], kind="stable"):
        if ii[k] not in ua and jj[k] not in ub:
            ua.add(ii[k]); ub.add(jj[k]); pa.append((ii[k], jj[k]))
    if len(pa) < 4:
        return float("nan")
    i, j = np.array(pa).T
    return float(np.mean(np.abs(np.interp(ta[i], t, v) - np.interp(tb[j], H["t"], H["v"]))))


def measures(t, v, H):
    """all measures of script (t, v) against the prepared human block H"""
    dur, grid, B, per, P = H["dur"], H["grid"], H["B"], H["per"], H["P"]
    if len(t) < 2:
        t, v = np.array([0.0, dur]), np.array([v[0] if len(v) else 50.0] * 2)
    k = (t >= -1e-6) & (t <= dur + 0.05)
    t, v = t[k], v[k]
    if len(t) < 2:
        t, v = np.array([0.0, dur]), np.array([50.0, 50.0])
    x = np.interp(grid, t, v)
    A = signed_turns(t, v, sb.MINAMP)
    out = dict(f1=sb.f1(*sb.match(A, B, per)), depth=depth_error(t, v, A, H))
    out["pearson"] = float(np.corrcoef(x, H["x"])[0, 1]) if x.std() > 1e-9 and H["x"].std() > 1e-9 else 0.0
    q = 1.0 / (0.2 * P)
    out["vp"] = float(sum(_vp(np.ascontiguousarray(A[0][A[1] == d]), np.ascontiguousarray(B[0][B[1] == d]), q) for d in (1, -1)) / max(1, len(B[0])))
    out["dtw"] = float(_dtw(x, H["x"], max(1, int(round(0.25 * P * HZ)))))
    n = H["n_el"]
    ge = np.linspace(0, dur, n)
    e, s = _elastic(H["q"], srvf(np.interp(ge, t, v) / 100.0, n), max(2, int(round(1.0 / dur * (n - 1)))), MOVES)
    out["el_amp"], out["el_phase"] = float(np.sqrt(max(e, 0.0)) / H["qn"]), float(np.arccos(np.clip(s, -1, 1)))
    ph = phase_of(t, v, grid)
    ok = np.isfinite(H["ph"])
    if ph is None or not ok.any():
        out["phase"] = 0.0
    else:
        c = np.where(np.isfinite(ph[ok]), np.cos(np.nan_to_num(ph[ok]) - H["ph"][ok]), 0.0)
        out["phase"] = float(c.mean())
    out["w_speed"] = float(wasserstein_distance(np.abs(np.diff(x)) * HZ, H["sp"]))
    out["w_pos"] = float(wasserstein_distance(x, H["x"]))
    out.update(describe(t, v, dur))
    return out


def prepare(c):
    return prepare_tv(*load(sb.CLIPS / f"{c['id']}.funscript"), c["duration_s"])


def prepare_tv(t, v, dur):
    """reference block from any script slice that starts at 0 and lasts `dur` seconds"""
    grid = np.arange(0, dur + 1e-9, 1 / HZ)
    B = signed_turns(t, v, sb.MINAMP)
    per = local_period(*B)
    x = np.interp(grid, t, v)
    n = int(np.clip(round(dur * 20), 200, 700))
    q = srvf(np.interp(np.linspace(0, dur, n), t, v) / 100.0, n)
    return dict(t=t, v=v, dur=dur, grid=grid, B=B, per=per, P=float(np.median(per)), x=x, ph=phase_of(t, v, grid), sp=np.abs(np.diff(x)) * HZ,
                n_el=n, q=q, qn=float(np.sqrt((q * q).sum() / (n - 1))) or 1.0)


def baselines(H):
    t, v, B = H["t"], H["v"], H["B"]
    pv = np.interp(B[0], t, v)
    hi, lo = np.median(pv[B[1] > 0]), np.median(pv[B[1] < 0])
    mt = np.linspace(B[0][0], B[0][-1], len(B[0]))
    mv = np.where((np.arange(len(mt)) % 2 == 0) == (B[1][0] > 0), hi, lo)
    m = v.mean()
    return {"Metronome": (mt, mv), "Still": (np.array([0.0, H["dur"]]), np.array([m, m])),
            "Human 100 ms late": (t + 0.1, v), "Human half size": (t, m + 0.5 * (v - m)), "Human upside down": (t, 100.0 - v)}


def main():
    man = json.loads((sb.CLIPS / "manifest.json").read_text())
    man = [c for c in man if ("/Multi/" in c["source_video"]) == ("--multi" in sys.argv)]
    tools = [n for n in sb.TOOLS if n not in SKIP]
    rows = []
    for i, c in enumerate(man):
        H = prepare(c)
        r = dict(id=c["id"], video=c["video_slug"], human=describe(H["t"], H["v"], H["dur"]), scores={})
        for name, (d, pat) in sb.TOOLS.items():
            p = sb.E / "out" / d / pat.format(id=c["id"])
            if name in SKIP or not p.exists():
                continue
            try:
                r["scores"][name] = measures(*load(p), H)
            except Exception as e:  # noqa: BLE001
                print("FAIL", c["id"], name, e, file=sys.stderr)
        for name, (t, v) in baselines(H).items():
            r["scores"][name] = measures(t, v, H)
        rows.append(r)
        print(f"\r{i + 1}/{len(man)}", end="", file=sys.stderr)
    (sb.E / "multimetric.json").write_text(json.dumps(rows))

    names = tools + ["Metronome", "Still", "Human 100 ms late", "Human half size", "Human upside down"]
    byv = defaultdict(list)
    for r in rows:
        byv[r["video"]].append(r)

    def agg(name, key, human=False):   # mean over videos of the per-video mean
        vals = []
        for rr in byv.values():
            x = [(r["human"][key] if human else r["scores"][name][key]) for r in rr if human or name in r["scores"]]
            x = [a for a in x if a is not None and np.isfinite(a)]
            if x:
                vals.append(np.mean(x))
        return float(np.mean(vals)) if vals else float("nan")

    T = {n: {k: agg(n, k) for k in METRICS + ["strokes_per_s", "stroke_time", "stroke_size", "speed"]} for n in names}
    rank = {n: {} for n in tools}
    for k in METRICS:
        order = sorted(tools, key=lambda n: -T[n][k] if k in HIGHER else T[n][k])
        for i, n in enumerate(order):
            rank[n][k] = i + 1
    fam = sorted(set(FAMILY.values()), key=list(FAMILY.values()).index)
    for n in tools:
        fr = [np.mean([rank[n][k] for k in METRICS if FAMILY[k] == f]) for f in fam]
        T[n]["mean_rank"] = float(np.mean(fr))
    print(f"\n\n{len(rows)} blocks, {len(byv)} videos. Mean over videos. Arrow = better direction.\n")
    hd = ["script", "F1 ↑", "Pearson ↑", "V-P ↓", "DTW ↓", "elastic amp ↓", "elastic phase ↓", "phase ↑", "W speed ↓", "W position ↓", "mean rank"]
    print("| " + " | ".join(hd) + " |"); print("|" + "---|" * len(hd))
    fmt = {"f1": "{:.3f}", "pearson": "{:.3f}", "vp": "{:.3f}", "dtw": "{:.1f}", "el_amp": "{:.3f}", "el_phase": "{:.3f}", "phase": "{:.3f}", "w_speed": "{:.1f}", "w_pos": "{:.1f}"}
    for n in sorted(tools, key=lambda n: T[n]["mean_rank"]) + names[len(tools):]:
        cells = [(("**" if n in tools and rank[n][k] == 1 else "") + fmt[k].format(T[n][k]) + ("**" if n in tools and rank[n][k] == 1 else "")) for k in METRICS]
        print(f"| {n} | " + " | ".join(cells) + f" | {T[n]['mean_rank']:.1f} |" if n in tools else f"| *{n}* | " + " | ".join(cells) + " | |")
    print("\n| script | strokes per s | median stroke time (s) | median stroke size | mean speed (units/s) |"); print("|---|---|---|---|---|")
    print(f"| Human | {agg('', 'strokes_per_s', True):.2f} | {agg('', 'stroke_time', True):.2f} | {agg('', 'stroke_size', True):.0f} | {agg('', 'speed', True):.0f} |")
    for n in tools + ["Metronome"]:
        print(f"| {n} | {T[n]['strokes_per_s']:.2f} | {T[n]['stroke_time']:.2f} | {T[n]['stroke_size']:.0f} | {T[n]['speed']:.0f} |")
    with open(sb.E / "multimetric.csv", "w", newline="") as f:
        w = csv.writer(f); keys = METRICS + ["strokes_per_s", "stroke_time", "stroke_size", "speed"]
        w.writerow(["block", "video", "script"] + keys)
        for r in rows:
            w.writerow([r["id"], r["video"], "Human"] + [""] * len(METRICS) + [r["human"][k] for k in keys[len(METRICS):]])
            for n, m in r["scores"].items():
                w.writerow([r["id"], r["video"], n] + [m[k] for k in keys])
    (sb.E / "multimetric_summary.json").write_text(json.dumps(dict(table=T, rank=rank)))


if __name__ == "__main__":
    main()
