"""Cut the hand-picked 100-action blocks (bench/clip_picker/selections.json) into clip files.

Each block becomes <id>.mp4 + <id>.funscript in OUT, the script shifted so the block starts at 0
and holding exactly the 100 picked actions. No lead-in and no tail: the video is re-encoded so
it starts on the exact frame (a stream copy would snap back to the previous keyframe).

Run: python bench/blocks/cut_blocks.py [--out DIR]     (skips clips that already exist)
"""
import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

SEL = Path(__file__).resolve().parent.parent / "clip_picker" / "selections.json"
OUT = Path("/path/to/Tests/Blocks100")
SLUGS = {"TheLittleRed": "littlered", "Katekuray": "kuray", "Shaiden": "shaiden", "Anna_Ralphs": "anna_ralphs",
         "OneNympho": "onenympho", "Fox Alina": "foxalina", "POV A nice": "povcreamy", "BrattySis": "brattysis",
         "Blake Blossom": "blake_blossom", "Cutie Kim": "cutiekim", "Kandy Lux": "kandylux",
         "LenaDiass": "lenadiass", "ASMR Cute": "asmr_rides", "NoodleDude": "noodledude"}


def slug(name):
    for k, v in SLUGS.items():
        if k in name:
            return v
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:24]


def fps_of(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    a, b = out.strip().split("/")
    return float(a) / float(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    sels = sorted(json.loads(SEL.read_text()), key=lambda s: (s["video"], s["start_s"]))
    # A block keeps the id it was first cut under (matched by the picker's uid), so adding blocks
    # later never renames clips that tools have already been run on. New blocks get the next
    # free number for their video. A block deleted in the picker drops out of the manifest.
    mf = out / "manifest.json"
    old = {m["picker_uid"]: m["id"] for m in json.loads(mf.read_text())} if mf.exists() else {}
    n = defaultdict(int)
    for cid in old.values():
        sg, k = cid.rsplit("_b", 1)
        n[sg] = max(n[sg], int(k))
    manifest = []
    for s in sels:
        sg = slug(s["name"])
        if s["uid"] in old:
            cid = old[s["uid"]]
        else:
            n[sg] += 1
            cid = f"{sg}_b{n[sg]:02d}"
        src = json.loads(Path(s["funscript"]).read_text())
        acts = sorted(src["actions"], key=lambda a: a["at"])[s["first_action"]:s["first_action"] + s["n_actions"]]
        t0 = acts[0]["at"]
        assert len(acts) == s["n_actions"] and abs(t0 / 1000 - s["start_s"]) < 0.002, cid
        fs = dict(version="1.0", inverted=src.get("inverted", False), range=src.get("range", 100),
                  actions=[dict(at=a["at"] - t0, pos=a["pos"]) for a in acts])
        (out / f"{cid}.funscript").write_text(json.dumps(fs))
        mp4 = out / f"{cid}.mp4"
        fps = fps_of(s["video"])
        dur = s["end_s"] - s["start_s"] + 1.0 / fps          # keep the frame the last action sits on
        if not mp4.exists():
            tmp = out / f"{cid}.part.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t0 / 1000:.3f}", "-i", s["video"],
                            "-t", f"{dur:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", str(tmp)], check=True)
            tmp.rename(mp4)
        manifest.append(dict(id=cid, video_slug=sg, source_video=s["video"], source_funscript=s["funscript"],
                             start_s=s["start_s"], end_s=s["end_s"], duration_s=s["duration_s"], fps=round(fps, 3),
                             n_actions=s["n_actions"], category=s["category"], hard=s["hard"], note=s["note"],
                             picker_uid=s["uid"]))
        if s["uid"] not in old:
            print(f"{cid:28s} {s['duration_s']:6.1f}s  {s['category']}", flush=True)
    mf.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"{len(manifest)} clips, {sum(m['duration_s'] for m in manifest) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
