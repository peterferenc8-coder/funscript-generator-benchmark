"""Does the generated funscript put its strokes WHERE the human put theirs?

Pearson r conflates three failures: wrong shape, wrong amplitude, wrong timing. A script can
score r=0.6 by having the right rhythm at half the depth, or by being a smooth blur that happens
to drift the right way. For a device, only one of those is acceptable. So this ignores amplitude
entirely and asks the device-relevant question: for every direction change the human authored,
did we change direction at the same moment?

Method: reduce both scripts to signed turning points (peak = top of stroke, valley = bottom),
drop wiggles below `minamp` so noise does not manufacture strokes, then greedily match
ours -> GT nearest-first, requiring the SAME direction (a peak may not satisfy a valley).
Reported at four tolerances because the honest number depends on what you consider "on time":

    +-0.15 s  a device would feel anything looser
    +-0.25 s  ~1/8 of a 2 s stroke cycle
    +-0.50 s  generous
    +-1.00 s  what bench/score.py uses (too loose to mean much)

Also reported: `rate` = our strokes / their strokes (0.5 = we found half the strokes; 2.0 = we
invented twice as many), and `err` = median signed timing error of matched pairs, which separates
a constant lag (fixable) from jitter (not).

Run:  python bench/timing_check.py [--datasets onen_dofull,ns_shaiden] [--tol 0.25]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/path/to/Desktop/Dev/SAM2")
from bench.datasets import DATASETS, DATA_ROOT, clips as resolve_clips  # noqa: E402

BASE = Path("/path/to/Desktop/Dev/SAM2")
TOLS = (0.15, 0.25, 0.50, 1.00)


def load(p):
    a = sorted(json.load(open(p))["actions"], key=lambda x: x["at"])
    return (np.array([x["at"] for x in a], float) / 1000.0,
            np.array([x["pos"] for x in a], float))


def signed_turns(t, v, minamp=15.0):
    """(time, +1 peak / -1 valley) after collapsing runs smaller than `minamp`.

    A funscript is already close to a list of turning points, but both ours and the human's
    contain small intermediate actions; without the amplitude filter a 3-unit jitter counts as a
    stroke and precision becomes meaningless."""
    if len(v) < 3:
        return np.empty(0), np.empty(0)
    keep = [0]
    for i in range(1, len(v)):
        if abs(v[i] - v[keep[-1]]) >= minamp:
            keep.append(i)
        elif len(keep) > 1 and (v[i] - v[keep[-1]]) * (v[keep[-1]] - v[keep[-2]]) > 0:
            keep[-1] = i          # extend a monotone run rather than starting a new stroke
    k = np.array(keep)
    tv, vv = t[k], v[k]
    ts, ds = [], []
    for i in range(1, len(vv) - 1):
        a, b, c = vv[i - 1], vv[i], vv[i + 1]
        if b >= a and b >= c and not (a == b == c):
            ts.append(tv[i]); ds.append(+1)
        elif b <= a and b <= c and not (a == b == c):
            ts.append(tv[i]); ds.append(-1)
    return np.array(ts), np.array(ds)


def local_period(ts, ds):
    """For each GT turning point, the time to the next turn of the SAME direction = one full
    stroke cycle there. Needed because a fixed tolerance is meaningless when the median human
    stroke period is 0.53 s: +-0.25 s is then nearly half a cycle, and a fixed-tempo metronome
    scores as well as the pipeline does. Tolerance must be a FRACTION of the local period."""
    per = np.full(len(ts), np.nan)
    for d in (+1, -1):
        idx = np.where(ds == d)[0]
        if len(idx) < 2:
            continue
        dt = np.diff(ts[idx])
        per[idx[:-1]] = dt
        per[idx[-1]] = dt[-1]
    med = np.nanmedian(per) if np.isfinite(per).any() else 1.0
    return np.where(np.isfinite(per), per, med)


def f1_rel(A, Bt, per, frac):
    """Same-direction greedy match with a per-GT-point tolerance of `frac` x local period."""
    ta, da = A
    tb, db = Bt
    if len(ta) == 0 or len(tb) == 0:
        return 0.0
    cand = []
    for i in range(len(ta)):
        for j in range(len(tb)):
            if da[i] == db[j] and abs(ta[i] - tb[j]) <= frac * per[j]:
                cand.append((abs(ta[i] - tb[j]) / per[j], i, j))
    cand.sort()
    ua, ub, hit = set(), set(), 0
    for _, i, j in cand:
        if i not in ua and j not in ub:
            ua.add(i); ub.add(j); hit += 1
    p, r = hit / len(ta), hit / len(tb)
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def metronome(Bt):
    """Uniform-tempo, right stroke count, right span: the baseline any timing claim must beat."""
    k = len(Bt[0])
    return (np.linspace(Bt[0][0], Bt[0][-1], k),
            np.array([Bt[1][0] * (1 if i % 2 == 0 else -1) for i in range(k)]))


def match(ta, da, tb, db, tol):
    """Greedy nearest-first, same-direction, one-to-one. Returns (n_hit, signed errors)."""
    if len(ta) == 0 or len(tb) == 0:
        return 0, np.empty(0)
    cand = []
    for i in range(len(ta)):
        for j in range(len(tb)):
            if da[i] == db[j] and abs(ta[i] - tb[j]) <= tol:
                cand.append((abs(ta[i] - tb[j]), i, j, ta[i] - tb[j]))
    cand.sort()
    ua, ub, errs = set(), set(), []
    for _, i, j, e in cand:
        if i not in ua and j not in ub:
            ua.add(i); ub.add(j); errs.append(e)
    return len(errs), np.array(errs)


def report(gen_path, gt_path, minamp=15.0, flip=True):
    ta, va = load(gen_path)
    tb, vb = load(gt_path)
    if flip:
        va = 100.0 - va
    A = signed_turns(ta, va, minamp)
    B = signed_turns(tb, vb, minamp)
    out = dict(n_ours=len(A[0]), n_gt=len(B[0]),
               rate=(len(A[0]) / len(B[0])) if len(B[0]) else float("nan"))
    for tol in TOLS:
        hit, errs = match(*A, *B, tol)
        p = hit / len(A[0]) if len(A[0]) else 0.0
        r = hit / len(B[0]) if len(B[0]) else 0.0
        out[f"f1_{tol}"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
        out[f"rec_{tol}"] = r
        if tol == 0.25:
            out["err_ms"] = float(np.median(errs) * 1000) if len(errs) else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--minamp", type=float, default=15.0)
    A = ap.parse_args()

    print("Timing-only agreement: same direction change, same moment. Amplitude ignored.")
    print("rate = our strokes / their strokes.  f1@X = F1 of turning points within +-X s.")
    print("err = median signed error of +-0.25 s matches (+ = we are late).\n")
    hdr = (f"{'dataset':17s} {'clip':6s} {'ship r':>6s} {'ours':>5s} {'gt':>5s} {'rate':>5s} | "
           + " ".join(f"{'f1@' + str(t):>7s}" for t in TOLS) + f" | {'err ms':>7s}")
    print(hdr); print("-" * len(hdr))

    rows = []
    for tag in [t.strip() for t in A.datasets.split(",") if t.strip()]:
        ds_dir = DATASETS[tag][0]
        for C in resolve_clips(tag, A.n):
            gen = BASE / "bench" / f"DS_{tag}_{C.name}.funscript"
            if not gen.exists():
                continue
            d = report(gen, DATA_ROOT / ds_dir / f"{C.name}.funscript", A.minamp)
            print(f"{tag:17s} {C.short:6s} {C.shipped:6.3f} {d['n_ours']:5d} {d['n_gt']:5d} "
                  f"{d['rate']:5.2f} | "
                  + " ".join(f"{d['f1_' + str(t)]:7.3f}" for t in TOLS)
                  + f" | {d['err_ms']:7.0f}")
            rows.append(dict(dataset=tag, clip=C.name, shipped=C.shipped, **d))
    print("-" * len(hdr))
    for tag in [t.strip() for t in A.datasets.split(",") if t.strip()]:
        sel = [r for r in rows if r["dataset"] == tag]
        if not sel:
            continue
        g = lambda k: np.nanmean([r[k] for r in sel])  # noqa: E731
        print(f"{tag:17s} {'mean':6s} {g('shipped'):6.3f} {'':5s} {'':5s} {g('rate'):5.2f} | "
              + " ".join(f"{g('f1_' + str(t)):7.3f}" for t in TOLS) + f" | {g('err_ms'):7.0f}")
    if rows:
        g = lambda k: np.nanmean([r[k] for r in rows])  # noqa: E731
        print(f"\n{'OVERALL':17s} {len(rows):6d} {g('shipped'):6.3f} {'':5s} {'':5s} "
              f"{g('rate'):5.2f} | "
              + " ".join(f"{g('f1_' + str(t)):7.3f}" for t in TOLS) + f" | {g('err_ms'):7.0f}")
        rr = np.array([r["shipped"] for r in rows]); ff = np.array([r["f1_0.25"] for r in rows])
        print(f"\ncorr(shipped r, f1@0.25) = {np.corrcoef(rr, ff)[0, 1]:.3f}  "
              f"over {len(rows)} clips")
    json.dump(rows, open(BASE / "bench" / "timing_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
