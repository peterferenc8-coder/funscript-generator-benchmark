# Auto funscript generators against human scripts: data and code

Everything behind the EroScripts post "I benchmarked 6 auto funscript generators against human scripts".

## What is here

| Folder | Content |
|---|---|
| `generated/clips/<video>/<clip>/<tool>.funscript` | What each tool produced for each hand-picked clip (about 100 actions of the human script). Times start at 0 at the start of the clip. |
| `generated/whole_videos/<video>/<tool>.funscript` | What each tool produced for six whole videos. `VIDEO.txt` names the video. |
| `clips.csv` | Every clip: video, reference scripter, link to the scripter's EroScripts thread, start and end time in the video, category, and whether I marked it hard. |
| `results/` | The score tables behind the post, as Markdown, CSV and JSON. |
| `code/` | The scoring code. |

## What is not here

- **The human scripts.** They belong to their scripters. `clips.csv` links to the thread each one came from, so you can download them there.
- **The videos.**

## The tools

| Name in this repo | Tool and settings |
|---|---|
| `goblinscript_0.6.0`, `_0.5.1`, `_0.3.0` | [GoblinScript](https://github.com/ofs69/GoblinScript) with its three models, shot-cut detection off, run on an AMD GPU build |
| `deovr` | [DeoVR](https://deovr.com)'s online script generator. It only takes whole videos, so the clip files are cut out of its whole-video scripts (6 videos, 32 clips). |
| `funautoscripter_2.0.5` | [FunAutoScripter](https://github.com/pingasAtumas/FunAutoScripter) 2.0.5, default settings |
| `fungen_1` | [FunGen 1](https://github.com/ack00gar/FunGen-AI-Powered-Funscript-Generator) (open source Python version), mode `live_hybrid_flow`, default settings |
| `fungen_2.7.1` | FunGen 2.7.1, run by hand in its GUI on 84 of the 115 clips |
| `funscript-flow_default`, `_pov` | [Funscript-Flow](https://github.com/Funscript-Flow/Funscript-Flow) with default settings and with POV mode |

## The numbers

- 115 clips from 35 videos for tools against human; 42 clips from 7 videos that two or three people scripted, for human against human.
- Four measures: timing F1, Victor–Purpura distance, Pearson correlation and depth error. They are explained in the post; the code is in `code/bench/blocks/multi_metric.py` and `score_blocks.py`.
- Scores are averaged per video first, then over videos.

## Running the code

The code is the code I ran, not a packaged tool. Paths to my disks are replaced by `/path/to`, so set them before running. It needs Python with numpy, scipy, numba and matplotlib.

## Limits

One person made this. The clips were picked by me, the human scripts are references and not ground truth, and nothing was tested on a device. See the post for the full list.
