"""Credits for the forum post: every reference script with its scripter, EroScripts thread and the clip timestamps.
Thread ids and scripters were looked up on EroScripts on 2026-11-29 (first post's attachment unless noted).
Run: python bench/blocks/post_credits.py  -> prints Markdown"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench.blocks.score_blocks as sb  # noqa: E402
from bench.blocks.human_ceiling import DIRS, REF, SETS  # noqa: E402

# start of the script file name -> (thread, scripter, note)
SRC = {
    "ASMR Cute girlfriend": (54494, "kinetics", ""), "Anna Ralphs - The Best Blowjob Ever": (234457, "qweer", "the copy re-timed by hentaiprodigy69, post 6"),
    "Eva Elfie - Tries a Big Cock": (15021, "Slibowitz", ""), "Your favorite handsfree blowjob": (234458, "qweer", ""),
    "Anna_Ralphs_bowjob_night": (283995, "happymiel99", ""), "BrattySis - Katie Kush": (148727, "reini910", ""), "Audrey Hempburne POV": (339448, "Gdn87", ""),
    "Canelitta Celebration": (336888, "black.clouds792", ""), "College Slut Gets Creampied": (348508, "flamingo8", ""), "Comatozze": (345240, "Gdn87", ""),
    "Cutie Kim": (338708, "HInamuraSG", ""), "Ev4Evans": (345848, "ZurMount", ""), "Fox Alina": (338115, "paranormal", "the edit by roa, post 4"),
    "Genshin Impact Layla": (336075, "lambdaa", ""), "Kandy Lux": (339060, "HInamuraSG", ""), "Larkin Love": (344279, "Mr_Bilson", ""),
    "LenaDiass": (337929, "HInamuraSG", ""), "Meana Wolfe": (337485, "AvoidantHades", ""), "Meng Ruoyu": (336577, "Gdn87", ""),
    "MollyRedWolf - Femdom": (344978, "HInamuraSG", ""), "POV A nice big cock": (339293, "POVScripter", ""), "Pufffypink": (336541, "HInamuraSG", ""),
    "She Gives the Perfect Massage": (348255, "fun-editor", ""), "TRY NOT TO CUM": (344718, "flamingo8", ""), "Teasing my stepbrother": (348778, "flamingo8", ""),
    "Violet Moreau": (337345, "HInamuraSG", ""), "You're not going anywhere": (349400, "flamingo8", ""), "Yuiwoo": (341979, "HInamuraSG", ""),
    "[X-Art] [Silvie]": (344662, "ZurMount", ""), "🔥 Stepmom Caught": (346529, "flamingo8", ""), "Katekuray - I Am Your Naughty Rabbit": (158199, "qweer", ""),
    "OneNymphoLatina": (25043, "SlowScripter", "the Rework version"), "Shaiden Rogue": (51299, "qweer", ""), "TheLittleRed": (291873, "happymiel99", ""),
    "[Primal's Fantasy POV] Blake Blossom": (7727, "Jamned", ""),
}
URL = "https://discuss.eroscripts.com/t/{}"
mmss = lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"  # noqa: E731
esc = lambda s: s.replace("|", "/").replace("[", "\\[").replace("]", "\\]")  # noqa: E731


def main():
    man = json.loads((sb.CLIPS / "manifest.json").read_text())
    by = {}
    for c in man:
        by.setdefault(c["source_funscript"], []).append(c)
    print("**Tools against human: 35 videos, 115 clips**\n\n| Video (script file name) | Scripter | Clips (minute:second in the video) |\n|---|---|---|")
    for f, cs in by.items():
        if "/Multi/" in cs[0]["source_video"]:
            continue
        stem = Path(f).stem
        k = [x for x in SRC if stem.startswith(x)]
        assert len(k) == 1, stem
        th, who, note = SRC[k[0]]
        print(f"| {esc(stem[:60]).strip()} | [{who}]({URL.format(th)}){' (' + note + ')' if note else ''} | "
              + ", ".join(f"{mmss(c['start_s'])}–{mmss(c['end_s'])}" for c in sorted(cs, key=lambda c: c["start_s"])) + " |")
    print("\n**Human against human: 7 videos, 42 clips.** The first scripter is the reference.\n\n| Video | Scripters | Clips (minute:second in the video) |\n|---|---|---|")
    slug2video = {v: k for k, v in DIRS.items()}
    for f, cs in by.items():
        if "/Multi/" not in cs[0]["source_video"]:
            continue
        slug = Path(cs[0]["source_video"]).stem
        who = SETS[slug2video[slug]]
        order = [REF[slug]] + [n for n in who if n != REF[slug]]
        print(f"| {slug2video[slug]} | " + ", ".join(f"[{n}]({URL.format(who[n][0])})" for n in order) + " | "
              + ", ".join(f"{mmss(c['start_s'])}–{mmss(c['end_s'])}" for c in sorted(cs, key=lambda c: c["start_s"])) + " |")


if __name__ == "__main__":
    main()
