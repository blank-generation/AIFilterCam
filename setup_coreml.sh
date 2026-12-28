#!/bin/zsh
# Downloads the Core ML plugin and the SD-Turbo model, both at pinned versions.
set -euo pipefail

ROOT="${0:A:h}"
PLUGIN_DIR="$ROOT/vendor/CoreML"
PLUGIN="$PLUGIN_DIR/libStableDiffusionPlugin.dylib"
MODEL_DIR="$ROOT/bin/data/coreml-sd-turbo-640x384"
LIVE_DIR="$ROOT/bin/data/sd-turbo-live"
VENV_DIR="$ROOT/.coreml-venv"

# To update the plugin, change the commit and the checksum together.
PLUGIN_COMMIT="3795c08fd8a9fe9942dfc45c3bc3257704a7cb2e"
PLUGIN_SHA256="0e5b90cbc24403d07669fbd5401d6101ec5885f2e29882851d8500cd354c4101"
PLUGIN_URL="https://raw.githubusercontent.com/keijiro/UnityMLStableDiffusion/$PLUGIN_COMMIT/Packages/jp.keijiro.ml-stable-diffusion/Runtime/macOS/libStableDiffusionPlugin.dylib"
MODEL_REVISION="641dd6bbfca335cbb39b44320129519657ae0c36"

plugin_matches() {
    [[ -f "$1" ]] && print -r -- "$PLUGIN_SHA256  $1" | /usr/bin/shasum -a 256 --check --status
}

/bin/mkdir -p "$PLUGIN_DIR" "$MODEL_DIR"

if ! plugin_matches "$PLUGIN"; then
    print "Downloading the Core ML plugin..."
    /usr/bin/curl -L --fail --output "$PLUGIN.download" "$PLUGIN_URL"
    if ! plugin_matches "$PLUGIN.download"; then
        /bin/rm -f "$PLUGIN.download"
        print -u2 "Plugin checksum mismatch; the download was discarded."
        exit 1
    fi
    /bin/mv -f "$PLUGIN.download" "$PLUGIN"
fi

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
