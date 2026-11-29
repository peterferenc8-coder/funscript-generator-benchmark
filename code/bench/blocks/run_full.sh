#!/usr/bin/env bash
# Run the unattended generators on the WHOLE videos that also have a DeoVR script (full_videos.tsv:
# slug, video, human script, DeoVR script), one video at a time. Outputs: $F/out/<tool>/<slug>*.funscript
# Skips whatever already exists. Videos are reached through symlinks, human scripts are never touched.
HERE=$(cd "$(dirname "$0")" && pwd)
E=/path/to/Fast/blocks_eval; F=$E/full
PY=/path/to/Desktop/Dev/global_venv/bin/python
G=/path/to/Desktop/Dev/goblin
export ORT_DYLIB_PATH=/path/to/Desktop/Dev/global_venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.27.1
export ORT_MIGRAPHX_MODEL_CACHE_PATH=$G/bundle_work/mxcache
export GOBLIN_NO_CUTS=1
mkdir -p $F/out/{fas,fsflow_def,fsflow_pov,fungen1,goblin_raw} $E/logs
while IFS=$'\t' read -r s v h d; do
  echo "== $s $(date +%H:%M)"
  if [ ! -f $F/out/fas/$s.funscript ]; then
    rm -rf $F/in; mkdir -p $F/in; ln -s "$v" $F/in/$s.mp4
    $PY /path/to/Fast/thirdparty_eval/FunAutoScripter/funautoscripter.py $F/in/$s.mp4 -o $F/out/fas/$s.funscript >> $E/logs/full_fas.log 2>&1 || echo "FAIL fas $s"
  fi
  for preset in def pov; do
    [ -f $F/out/fsflow_$preset/$s.funscript ] && continue
    w=$F/in_$preset; rm -rf $w; mkdir -p $w; ln -s "$v" $w/$s.mp4
    flag=""; [ $preset = pov ] && flag="--pov_mode"
    $PY $E/tools/Funscript-Flow/FunscriptFlow.pyw $w --disable_keyframe_reduction $flag >> $E/logs/full_fs$preset.log 2>&1 || echo "FAIL fsflow_$preset $s"
    mv $w/$s.funscript $F/out/fsflow_$preset/ 2>/dev/null
  done
  if [ ! -f $F/out/fungen1/$s.funscript ]; then
    w=$F/in_fg; rm -rf $w; mkdir -p $w; ln -s "$v" $w/$s.mp4
    (cd $E/tools/FunGen1 && YOLO_AUTOINSTALL=false $PY main.py $w --mode live_hybrid_flow --output $F/fg_work >> $E/logs/full_fungen1.log 2>&1) || echo "FAIL fungen1 $s"
    cp $w/$s.funscript $F/out/fungen1/ 2>/dev/null
  fi
  if [ ! -f $F/out/goblin_raw/$s.v0.3.0.funscript ]; then
    w=$F/in_gob; rm -rf $w; mkdir -p $w; ln -s "$v" $w/$s.mp4
    $G/src_repo/target/release/goblinscript --bundle $G/amd_bundle --no-crop-edit --cache $F/goblin_cache \
      --out $F/out/goblin_raw --model v0.6.0-noneg --models v0.5.1,v0.3.0 $w/$s.mp4 >> $E/logs/full_goblin.log 2>&1 || echo "FAIL goblin $s"
  fi
  echo "   done $s: $(ls $F/out/*/$s*.funscript 2>/dev/null | wc -l)/7 scripts"
done < "$HERE/full_videos.tsv"
echo "ALL DONE $(date +%H:%M)"
