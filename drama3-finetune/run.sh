#!/bin/bash
# prepare -> train -> sample -> merge. Finished stages are skipped, so re-run after a stop.
#   DATASET=org/name HF_TOKEN=... GPUS=0 bash run.sh
#   GPUS=4,5 NAME=r64 bash run.sh --r 64 --epochs 3     # extra flags go to train_lora.py
set -euo pipefail
WORK=${WORK:-/data/drama3}
GPUS=${GPUS:?set GPUS, e.g. GPUS=0}
NAME=${NAME:-r32}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "$HERE/speakers.json" ] || { echo "copy speakers.example.json to speakers.json and fill it in"; exit 1; }
PY=$WORK/venv/bin/python
RUN=$WORK/runs/$NAME
export PYTHONPATH=$WORK/fish-speech:$HERE CUDA_VISIBLE_DEVICES=$GPUS CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$HERE"

# Another container's processes do not show in ps, so go by the memory in use.
for used in $(nvidia-smi -i "$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits); do
  if [ "$used" -gt 2000 ]; then echo "GPU $GPUS is in use ($used MiB)"; exit 1; fi
done

DRAMA3_TOKENIZER=$WORK/ckpt/tokenizer.json $PY -m pytest -q test_finetune.py
if [ ! -f "$WORK/data/default.parquet" ] || [ ! -f "$WORK/data/call_centre.parquet" ]; then
  : "${DATASET:?set DATASET=org/name}"
  $PY prepare_data.py --out "$WORK/data" --codec "$WORK/ckpt/codec.pth"
fi

if [ ! -f "$RUN/done" ]; then
  N=$(echo "$GPUS" | tr ',' '\n' | wc -l)
  RESUME=""
  if [ -f "$RUN/last/trainer.pt" ]; then RESUME=--resume; fi
  LAUNCH=$PY
  if [ "$N" -gt 1 ]; then LAUNCH="$PY -m torch.distributed.run --standalone --nproc_per_node $N"; fi
  $LAUNCH train_lora.py --base "$WORK/ckpt" --data "$WORK/data" --out "$RUN" $RESUME "$@"
  touch "$RUN/done"
fi

[ -f "$RUN/samples/index.tsv" ] || $PY sample.py --base "$WORK/ckpt" --data "$WORK/data" \
  --adapter "$RUN/best" --out "$RUN/samples"
[ -f "$RUN/merged/NOTICE" ] || $PY merge_lora.py --base "$WORK/ckpt" --adapter "$RUN/best" \
  --out "$RUN/merged" --device cuda
echo "listen: $RUN/samples   serve: $RUN/merged"
