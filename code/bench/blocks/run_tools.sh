#!/usr/bin/env bash
# Run the unattended generators on the cut blocks. Outputs: $E/out/<tool>/<clip>.funscript
# Tools that write next to the video get their own folder of symlinks, so the human scripts in
# $CLIPS can never be overwritten.  Usage: run_tools.sh fas|fsflow|goblin ...
CLIPS=/path/to/Tests/Blocks100
E=/path/to/Fast/blocks_eval
PY=/path/to/Desktop/Dev/global_venv/bin/python
mkdir -p $E/out $E/logs

links() {  # links <dir> <done-dir>: fresh folder of symlinks to the clips that have no output yet
  rm -rf "$1"; mkdir -p "$1"
  for v in $CLIPS/*.mp4; do s=$(basename "${v%.mp4}"); [ -f "$2/$s.funscript" ] || ln -sf "$v" "$1/$s.mp4"; done
  echo "$(basename $1): $(ls "$1" | wc -l) clips to do"
}

for tool in "$@"; do case $tool in
fas)
  mkdir -p $E/out/fas; links $E/in_fas $E/out/fas
  for v in $E/in_fas/*.mp4; do s=$(basename "${v%.mp4}")
    [ -f $E/out/fas/$s.funscript ] && continue
    t0=$(date +%s.%N)
    $PY /path/to/Fast/thirdparty_eval/FunAutoScripter/funautoscripter.py "$v" -o $E/out/fas/$s.funscript > $E/logs/fas_$s.log 2>&1 || echo "FAIL fas $s"
    echo "$s $(echo "$(date +%s.%N) - $t0" | bc)" >> $E/logs/fas_times.txt
  done
  rm -f $E/in_fas/*.chapters.json; echo "DONE fas $(ls $E/out/fas/*.funscript | wc -l)" ;;
fsflow)
  # --disable_keyframe_reduction is inverted in their CLI: passing it turns reduction ON, which
  # is the GUI default. The turning points are the same either way.
  for preset in def pov; do
    d=$E/in_fsflow_$preset; mkdir -p $E/out/fsflow_$preset; links $d $E/out/fsflow_$preset
    flag=""; [ $preset = pov ] && flag="--pov_mode"
    t0=$(date +%s.%N)
    $PY $E/tools/Funscript-Flow/FunscriptFlow.pyw "$d" --disable_keyframe_reduction $flag >> $E/logs/fsflow_$preset.log 2>&1 || echo "FAIL fsflow $preset"
    echo "$preset $(echo "$(date +%s.%N) - $t0" | bc)" >> $E/logs/fsflow_times.txt
    mv $d/*.funscript $E/out/fsflow_$preset/ 2>/dev/null
    echo "DONE fsflow_$preset $(ls $E/out/fsflow_$preset/*.funscript | wc -l)"
  done ;;
goblin)
  # Same patched AMD build and settings as the earlier benchmark (goblin/run.sh): shot cuts off.
  # v0.6.0 writes <clip>.funscript; v0.5.1 and v0.3.0 come out as <clip>.<model>.funscript.
  G=/path/to/Desktop/Dev/goblin
  export ORT_DYLIB_PATH=/path/to/Desktop/Dev/global_venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.27.1
  export ORT_MIGRAPHX_MODEL_CACHE_PATH=$G/bundle_work/mxcache
  export GOBLIN_NO_CUTS=1
  mkdir -p $E/out/goblin_raw; links $E/in_goblin $E/out/goblin_raw
  t0=$(date +%s.%N)
  $G/src_repo/target/release/goblinscript --bundle $G/amd_bundle --no-crop-edit --cache $E/goblin_cache \
     --out $E/out/goblin_raw --model v0.6.0-noneg --models v0.5.1,v0.3.0 $E/in_goblin/*.mp4 >> $E/logs/goblin.log 2>&1 || echo "FAIL goblin"
  echo "all $(echo "$(date +%s.%N) - $t0" | bc)" >> $E/logs/goblin_times.txt
  echo "DONE goblin $(ls $E/out/goblin_raw/*.funscript | wc -l)" ;;
fungen1)
  # FunGen 1 (open-source Python version), default settings incl. its autotune pass. Its own model
  # download 404s upstream, so settings.json points at the FunGen-12n-pov-1.1.0.onnx that FunGen 2
  # ships. YOLO_AUTOINSTALL=false stops ultralytics from pip-installing into the shared venv.
  mkdir -p $E/out/fungen1 $E/out/fungen1_work; links $E/in_fungen1 $E/out/fungen1
  t0=$(date +%s.%N)
  (cd $E/tools/FunGen1 && YOLO_AUTOINSTALL=false $PY main.py $E/in_fungen1 --mode live_hybrid_flow --output $E/out/fungen1_work >> $E/logs/fungen1.log 2>&1) || echo "FAIL fungen1"
  echo "all $(echo "$(date +%s.%N) - $t0" | bc)" >> $E/logs/fungen1_times.txt
  for v in $E/in_fungen1/*.mp4; do s=$(basename "${v%.mp4}"); [ -f $E/in_fungen1/$s.funscript ] && cp $E/in_fungen1/$s.funscript $E/out/fungen1/; done
  echo "DONE fungen1 $(ls $E/out/fungen1/*.funscript 2>/dev/null | wc -l)" ;;
esac; done
