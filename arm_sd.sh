#!/usr/bin/env bash
# arm_sd.sh LABEL TREE : the native engine with real files from the real Hub, no token. Both arms share one file cache (disk space); records are per arm.
set -u; L=$1; T=$2; H=$PWD; W=$H/work/$L; rm -rf "${W:?}"; mkdir -p "$W" "$H/res"; F=$H/work/hf_sd; unset HF_TOKEN HF_ENDPOINT HUB_LOG
export WORK=$H/work ENGINE=sd_cpp UNSLOTH_STUDIO_HOME=$W/home HF_HOME=$F HF_HUB_CACHE=$F/hub HUGGINGFACE_HUB_CACHE=$F/hub HF_XET_CACHE=$F/xet HF_ASSETS_CACHE=$F/assets HF_HUB_DISABLE_TELEMETRY=1 CUDA_VISIBLE_DEVICES=
export LOAD='{"model_path":"unsloth/Z-Image-Turbo-GGUF","gguf_filename":"z-image-turbo-Q2_K.gguf"}'
run() { "${PY:-python}" -u "$H/driver.py" "$T" "$H/res/loads.json" "$L" "$1" 2>> "$H/res/$L.stderr.log"; echo "rc=$?"; }
run load,load,load,wait; run load,pic,off,load,pic; HUB_UP=0 BLOCK=1 run load; df -h "$H" | tail -1; true
