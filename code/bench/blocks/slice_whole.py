"""Cut a WHOLE-VIDEO tool script down to our blocks, for tools that cannot be run per clip
(e.g. DeoVR's online service). Put the tool's script in a folder under the SAME basename as the
source video; every block of that video gets <block id>.funscript in $E/out/<tool>/.

Not like for like: such a tool saw the whole video, the others saw only the block.

Run: python bench/blocks/slice_whole.py --dir /path/to/DeoVR --tool deovr
"""
import argparse, json
from pathlib import Path
import numpy as np

CLIPS = Path("/path/to/Tests/Blocks100")
E = Path("/path/to/Fast/blocks_eval")
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--tool", required=True)
A = ap.parse_args()
out = E / "out" / A.tool; out.mkdir(parents=True, exist_ok=True)
n = 0
for c in json.loads((CLIPS / "manifest.json").read_text()):
    src = Path(A.dir) / (Path(c["source_video"]).stem + ".funscript")
    if not src.exists():
        continue
    d = json.loads(src.read_text())
    a = sorted(d["actions"], key=lambda x: x["at"])
    t = np.array([x["at"] for x in a], float) / 1000; p = np.array([x["pos"] for x in a], float)
    if d.get("inverted"): p = 100 - p
    s, e = c["start_s"], c["end_s"]
    k = (t > s) & (t < e)
    tt = np.concatenate([[s], t[k], [e]]); pp = np.concatenate([[np.interp(s, t, p)], p[k], [np.interp(e, t, p)]])
    acts = [dict(at=int(round((x - s) * 1000)), pos=int(round(y))) for x, y in zip(tt, pp)]
    (out / f"{c['id']}.funscript").write_text(json.dumps(dict(version="1.0", inverted=False, range=100, actions=acts)))
    n += 1; print(f"{c['id']}: {len(acts)} actions from {src.name}")
print(n, "blocks ->", out)
