"""Collect everything that can be published into one folder: the tool-generated funscripts per video / clip / tool,
the clip list with sources, the result tables and the scoring code. Human scripts are NOT copied (they belong to
their scripters; clips.csv links to their threads). Run: python bench/blocks/make_public_repo.py [out_dir]"""
import csv
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench.blocks.score_blocks as sb  # noqa: E402
from bench.blocks.human_ceiling import DIRS, REF, SETS  # noqa: E402
from bench.blocks.post_credits import SRC, URL  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else sb.E / "publish" / "funscript-generator-benchmark"
CLIP_TOOLS = {"goblinscript_0.6.0": ("goblin_raw", "{id}.funscript"), "goblinscript_0.5.1": ("goblin_raw", "{id}.v0.5.1.funscript"),
              "goblinscript_0.3.0": ("goblin_raw", "{id}.v0.3.0.funscript"), "deovr": ("deovr", "{id}.funscript"), "funautoscripter_2.0.5": ("fas", "{id}.funscript"),
              "fungen_1": ("fungen1", "{id}.funscript"), "fungen_2.7.1": ("fungen2", "{id}.funscript"),
              "funscript-flow_default": ("fsflow_def", "{id}.funscript"), "funscript-flow_pov": ("fsflow_pov", "{id}.funscript")}
FULL_TOOLS = {"goblinscript_0.6.0": ("goblin_raw", "{}.funscript"), "goblinscript_0.5.1": ("goblin_raw", "{}.v0.5.1.funscript"), "goblinscript_0.3.0": ("goblin_raw", "{}.v0.3.0.funscript"),
              "funautoscripter_2.0.5": ("fas", "{}.funscript"), "fungen_1": ("fungen1", "{}.funscript"), "funscript-flow_default": ("fsflow_def", "{}.funscript"),
              "funscript-flow_pov": ("fsflow_pov", "{}.funscript")}
CODE = ["score_blocks.py", "multi_metric.py", "human_ceiling.py", "offset_removed.py", "post_whole_and_fresh.py", "post_fig_examples.py", "post_fig_device_motion.py",
        "post_credits.py", "cut_blocks.py", "slice_whole.py", "run_tools.sh", "run_full.sh", "score_full.py", "make_public_repo.py"]
RESULTS = ["multimetric.md", "multimetric.json", "multimetric.csv", "offset_removed.md", "offset_removed.json", "human_ceiling_picked.md", "human_ceiling_picked.json", "full_table.md"]
PRIVATE = re.compile(r"/home/\w+|/mnt/[\w-]+|/media/\w+")


def main():
    for d in ("generated", "code", "results"):
        shutil.rmtree(OUT / d, ignore_errors=True)
    man = json.loads((sb.CLIPS / "manifest.json").read_text())
    slug2video = {v: k for k, v in DIRS.items()}
    n = 0
    with open(OUT.mkdir(parents=True, exist_ok=True) or OUT / "clips.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "set", "video", "reference_scripter", "reference_thread", "other_scripters", "start_s", "end_s", "duration_s", "category", "hard"])
        for c in man:
            multi = "/Multi/" in c["source_video"]
            if multi:
                slug = Path(c["source_video"]).stem; who = SETS[slug2video[slug]]; ref = REF[slug]
                title, scripter, thread = slug2video[slug], ref, URL.format(who[ref][0])
                others = "; ".join(f"{k} {URL.format(v[0])}" for k, v in who.items() if k != ref)
            else:
                stem = Path(c["source_funscript"]).stem; k = [x for x in SRC if stem.startswith(x)][0]
                title, scripter, thread, others = stem, SRC[k][1] + (f" ({SRC[k][2]})" if SRC[k][2] else ""), URL.format(SRC[k][0]), ""
            w.writerow([c["id"], "human_vs_human" if multi else "tools_vs_human", title, scripter, thread, others, round(c["start_s"], 3), round(c["end_s"], 3),
                        round(c["duration_s"], 3), c["category"], int(bool(c.get("hard")))])
            for tool, (d, pat) in CLIP_TOOLS.items():
                p = sb.E / "out" / d / pat.format(id=c["id"])
                if p.exists():
                    q = OUT / "generated" / "clips" / c["video_slug"] / c["id"] / f"{tool}.funscript"
                    q.parent.mkdir(parents=True, exist_ok=True); shutil.copy(p, q); n += 1
    for slug, video, human, deovr in csv.reader(open(HERE / "full_videos.tsv"), delimiter="\t"):
        d = OUT / "generated" / "whole_videos" / slug.replace("_full", ""); d.mkdir(parents=True, exist_ok=True)
        (d / "VIDEO.txt").write_text(Path(human).stem + "\n")
        if Path(deovr).exists():
            shutil.copy(deovr, d / "deovr.funscript"); n += 1
        for tool, (dd, pat) in FULL_TOOLS.items():
            p = sb.E / "full" / "out" / dd / pat.format(slug)
            if p.exists():
                shutil.copy(p, d / f"{tool}.funscript"); n += 1
    (OUT / "code" / "bench" / "blocks").mkdir(parents=True)
    for name in CODE:
        (OUT / "code" / "bench" / "blocks" / name).write_text(PRIVATE.sub("/path/to", (HERE / name).read_text()))
    (OUT / "code" / "bench" / "timing_check.py").write_text(PRIVATE.sub("/path/to", (HERE.parent / "timing_check.py").read_text()))
    (OUT / "results").mkdir()
    for name in RESULTS:       # my own unpublished tool ("Ours") is left out of the published tables
        if not (sb.E / name).exists():
            continue
        t = PRIVATE.sub("/path/to", (sb.E / name).read_text())
        if name.endswith(".json"):
            d = json.loads(t)
            for r in (d if isinstance(d, list) else [d]):
                for k in (r, r.get("scores", {}) if isinstance(r, dict) else {}):
                    if isinstance(k, dict):
                        k.pop("Ours", None)
            t = json.dumps(d)
        else:
            t = "\n".join(x for x in t.split("\n") if not re.match(r"\| Ours \||[^,|]*,[^,|]*,Ours,", x)) + "\n"
        (OUT / "results" / name).write_text(t)
    print(n, "generated funscripts ->", OUT)


if __name__ == "__main__":
    main()
