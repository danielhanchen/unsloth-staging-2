#!/usr/bin/env bash
# arm.sh LABEL TREE : fresh home and cache, three loads, a restart with one load, then the Hub goes away: a load and a picture, a restart without the Hub: again
set -u; L=$1; T=$2; H=$PWD; W=$H/work/$L; rm -rf "${W:?}"; mkdir -p "$W" "$H/res"; PORT=$((18000 + RANDOM % 2000)); export ENGINE=mlx
export WORK=$W UNSLOTH_STUDIO_HOME=$W/home HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HUGGINGFACE_HUB_CACHE=$W/hf/hub HF_XET_CACHE=$W/hf/xet HF_ASSETS_CACHE=$W/hf/assets HF_MODULES_CACHE=$W/hf/modules HF_DATASETS_CACHE=$W/hf/datasets HF_HUB_DISABLE_TELEMETRY=1 HF_ENDPOINT=http://127.0.0.1:$PORT HUB_LOG=$W/hub.jsonl CUDA_VISIBLE_DEVICES=; unset HF_TOKEN; : > "$HUB_LOG"
export LOAD='{"model_path":"unsloth/Z-Image-Turbo-GGUF","gguf_filename":"z-image-turbo-Q8_0.gguf"}'
"${PY:-python}" -u "$H/hub.py" "$H/work/tiny" $PORT "${DELAY:-0.08}" "$HUB_LOG" > "$W/hub.out" 2>&1 & export HUB_PID=$!
for _ in $(seq 60); do grep -q ready "$W/hub.out" && break; sleep 0.5; done; cat "$W/hub.out"
run() { "${PY:-python}" -u "$H/driver.py" "$T" "$H/res/loads.json" "$L" "$1" 2>> "$H/res/$L.stderr.log"; echo "rc=$?"; }
run load,load,load,wait; run load,pic,off,load,pic; HUB_UP=0 run load,pic; kill $HUB_PID 2>/dev/null; true
