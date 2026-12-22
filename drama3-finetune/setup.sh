#!/bin/bash
# Environment + weights for the Drama 3 LoRA run. Safe to re-run: downloads resume.
#   WORK=/data/drama3 bash setup.sh
set -euo pipefail
WORK=${WORK:-/data/drama3}
FISH_COMMIT=0f8a12e8a651062fdee9c33a894bdccd3a8513f1
mkdir -p "$WORK/ckpt"
cd "$WORK"
export UV_CACHE_DIR="$WORK/.uv" UV_PYTHON_INSTALL_DIR="$WORK/.python"

if [ ! -f "fish-speech/.commit-$FISH_COMMIT" ]; then
  mkdir -p fish-speech
  curl -fsSL "https://codeload.github.com/fishaudio/fish-speech/tar.gz/$FISH_COMMIT" |
    tar xz --strip-components 1 -C fish-speech
  touch "fish-speech/.commit-$FISH_COMMIT"
fi

export PATH="$WORK/bin:$PATH"
command -v uv > /dev/null ||
  curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR="$WORK/bin" UV_NO_MODIFY_PATH=1 sh
# uv's own Python: Triton compiles a C helper for the FP8 kernels and needs Python.h (and gcc).
[ -x venv/bin/python ] || uv venv --managed-python --python 3.12 venv
# fish-speech itself is used from its checkout: its full install pulls pyaudio / portaudio.
VIRTUAL_ENV=$WORK/venv uv pip install --extra-index-url https://download.pytorch.org/whl/cu129 \
  torch==2.8.0+cu129 torchaudio==2.8.0+cu129 transformers==5.19.0 tokenizers==0.23.2 safetensors \
  numpy loguru tqdm hydra-core pyrootutils click natsort einops "einx[torch]==0.2.2" \
  descript-audio-codec librosa resampy pydantic==2.9.2 cachetools ormsgpack pydub \
  soundfile pyarrow huggingface_hub wandb pytest jiwer

BASE=https://huggingface.co/fishaudio/drama-3
curl -sfL https://huggingface.co/api/models/fishaudio/drama-3/tree/main -o ckpt.json
venv/bin/python - > ckpt.list <<'PY'
import json
for f in json.load(open("ckpt.json")):
    if f["type"] == "file" and not f["path"].startswith("."):
        print(f["size"], f.get("lfs", {}).get("oid", "-"), f["path"])
PY
fetch() {  # size sha256 path
  if [ "$(stat -c %s "ckpt/$3" 2>/dev/null || echo 0)" = "$1" ]; then return; fi
  curl -fsSL --retry 10 --retry-all-errors -C - -o "ckpt/$3" "$BASE/resolve/main/$3"
  if [ "$2" != "-" ]; then echo "$2  ckpt/$3" | sha256sum -c -; fi
}
export -f fetch
export BASE
sort -n ckpt.list | xargs -P 4 -L 1 bash -c 'set -e; fetch "$@"' _
echo "ready: WORK=$WORK GPUS=N bash run.sh"
