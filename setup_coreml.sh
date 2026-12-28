#!/bin/zsh
# Downloads a pinned version of the SD-Turbo model and prepares it for the app.
set -euo pipefail

ROOT="${0:A:h}"
MODEL_DIR="$ROOT/bin/data/coreml-sd-turbo-640x384"
LIVE_DIR="$ROOT/bin/data/sd-turbo-live"
VENV_DIR="$ROOT/.coreml-venv"

MODEL_REVISION="641dd6bbfca335cbb39b44320129519657ae0c36"

/bin/mkdir -p "$MODEL_DIR"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    if [[ -x /opt/homebrew/bin/python3 ]]; then
        /opt/homebrew/bin/python3 -m venv "$VENV_DIR"
    else
        /usr/bin/python3 -m venv "$VENV_DIR"
    fi
fi
PYTHON="$VENV_DIR/bin/python"
"$PYTHON" -m pip install --quiet "huggingface-hub<2"

print "Downloading the SD-Turbo model (about 2.2 GB)..."
MODEL_DIR="$MODEL_DIR" MODEL_REVISION="$MODEL_REVISION" "$PYTHON" - <<'PY'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="keijiro-tk/coreml-sd-turbo-640x384",
    revision=os.environ["MODEL_REVISION"],
    local_dir=os.environ["MODEL_DIR"],
    allow_patterns=[
        "original/compiled/TextEncoder.mlmodelc/**",
        "original/compiled/Unet.mlmodelc/**",
        "original/compiled/merges.txt",
        "original/compiled/vocab.json",
    ],
)
PY

# The app loads this folder: SD-Turbo with the much faster TAESD image encoder
# and decoder from models/taesd in place of the originals, and a denoiser that
# skips the half of each pass SD-Turbo does not need.
/bin/mkdir -p "$LIVE_DIR"
SINGLE_PASS_DIR="$ROOT/bin/data/sd-turbo-single-pass"
/bin/mkdir -p "$SINGLE_PASS_DIR"
"$PYTHON" "$ROOT/models/sd-turbo/single_pass.py" \
    "$MODEL_DIR/original/compiled/Unet.mlmodelc" "$SINGLE_PASS_DIR/Unet.mlmodelc"
/bin/ln -sfn "../sd-turbo-single-pass/Unet.mlmodelc" "$LIVE_DIR/Unet.mlmodelc"
for file in TextEncoder.mlmodelc merges.txt vocab.json; do
    /bin/ln -sfn "../coreml-sd-turbo-640x384/original/compiled/$file" "$LIVE_DIR/$file"
done
for file in VAEEncoder.mlmodelc VAEDecoder.mlmodelc; do
    /bin/ln -sfn "../../../models/taesd/$file" "$LIVE_DIR/$file"
done

print "Core ML SD-Turbo is ready."
