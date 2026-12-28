#!/bin/zsh
# Installs AIFilterCam and its model in ~/Applications/AIFilterCam.
#
#   curl -fsSL https://raw.githubusercontent.com/blank-generation/AIFilterCam/main/install.sh | zsh
#
# Run it again to update, or to continue a download that was interrupted. Set
# AIFILTERCAM_DIR to install somewhere else. To uninstall, delete the folder.
set -euo pipefail

# release/package.sh reads the version and fills in the checksum.
VERSION="0.1.0"
ZIP_SHA256="82344f0bd46e4f48ea002bc3186a69a26a806c38266f338141a1509695d3b492"
ZIP_URL="https://github.com/blank-generation/AIFilterCam/releases/download/v$VERSION/AIFilterCam-$VERSION.zip"

MODEL_REVISION="641dd6bbfca335cbb39b44320129519657ae0c36"
MODEL_URL="https://huggingface.co/keijiro-tk/coreml-sd-turbo-640x384/resolve/$MODEL_REVISION/original/compiled"
MODEL_FILES=(
    f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85 merges.txt
    5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363 vocab.json
    0f6e265aa4f87a6e1b08fd1bdf20a2f0590e25dc98e8811ffd048ef3e699259b TextEncoder.mlmodelc/metadata.json
    378358dbe0597ece0598aa1aa3fabd97dce020789e9c2be2bd9025ae907948a4 TextEncoder.mlmodelc/model.mil
    74e23873394ad211ea22dcd3653e626f57353af8b938ffc07899daf1e44596a4 TextEncoder.mlmodelc/coremldata.bin
    920ce4c4b8e64b36950857debdfb2c770c3cbfccdde2c7b5088411f96163e1e2 TextEncoder.mlmodelc/analytics/coremldata.bin
    4b462f569021a6c18123a53ace80df1bf3ebb7d76c830b5394e37463af5a3969 TextEncoder.mlmodelc/weights/weight.bin
    8679eecc6eb9650d756f5eccbe737bea7c170edeff4dd7b29e056895edea8e69 Unet.mlmodelc/weights/weight.bin
)

fail() {
    print -u2 -r -- "AIFilterCam was not installed: $1"
    exit 1
}

matches() {
    [[ -f "$2" ]] && print -r -- "$1  $2" | /usr/bin/shasum -a 256 --check --status
}

# download <sha256> <url> <file>: skips a finished file and resumes a partial one.
download() {
    matches "$1" "$3" && return
    /bin/mkdir -p "${3:h}"
    if ! matches "$1" "$3.part"; then
        /usr/bin/curl -fL --progress-bar --retry 3 -C - -o "$3.part" "$2" ||
            fail "could not download $2. Run this again to continue."
        if ! matches "$1" "$3.part"; then
            /bin/rm -f "$3.part"
            fail "${3:t} did not match its checksum, so it was discarded. Run this again."
        fi
    fi
    /bin/mv -f "$3.part" "$3"
}

# Everything runs from here, so a script that is cut off mid-download does nothing.
main() {
    [[ "$(/usr/sbin/sysctl -n hw.optional.arm64 2>/dev/null || true)" == 1 ]] ||
        fail "it needs a Mac with Apple silicon (M1 or later)."
    autoload -Uz is-at-least
    local macos="$(/usr/bin/sw_vers -productVersion)"
    is-at-least 13.1 "$macos" || fail "it needs macOS 13.1 or later, and this Mac has $macos."

    local dir="${AIFILTERCAM_DIR:-$HOME/Applications/AIFilterCam}"
    dir="${dir:a}"
    local app="$dir/AIFilterCam.app"
    local model="$dir/data/sd-turbo-live"
    local running="$(/bin/ps -axo command=)"
    if [[ "$running" == *"$app/Contents/MacOS/"* ]]; then
        fail "it is running. Quit it and run this again."
    fi

    /bin/mkdir -p "$dir"
    local needed=200
    [[ -f "$model/Unet.mlmodelc/weights/weight.bin" ]] || needed=3000
    local free="$(/bin/df -m "$dir" | /usr/bin/awk 'NR == 2 { print $4 }')"
    (( free >= needed )) || fail "it needs $needed MB of free disk space, and there is $free MB."

    typeset -g staging="$(/usr/bin/mktemp -d "$dir/.install.XXXXXX")"
    trap '/bin/rm -rf "$staging"' EXIT

    print "Downloading AIFilterCam $VERSION..."
    download "$ZIP_SHA256" "$ZIP_URL" "$staging/AIFilterCam.zip"
    /usr/bin/ditto -x -k "$staging/AIFilterCam.zip" "$staging"

    print "Downloading the SD-Turbo model (2.4 GB, only needed once)..."
    local sum file
    for sum file in $MODEL_FILES; do
        download "$sum" "$MODEL_URL/$file" "$model/$file"
    done

    # Adds the edited model files next to the downloaded ones.
    /usr/bin/ditto "$staging/AIFilterCam/data" "$dir/data"
    /usr/bin/ditto "$staging/AIFilterCam/licenses" "$dir/licenses"
    /bin/rm -rf "$app"
    /bin/mv "$staging/AIFilterCam/AIFilterCam.app" "$app"

    print
    print -r -- "AIFilterCam $VERSION is in $dir"
    print "Keep the app and its data folder together."
    print
    print "SD-Turbo is powered by Stability AI and has its own licence, which limits"
    print "commercial use for larger organisations. See the licenses folder."
    print
    print "To start it:"
    print -r -- "  open ${(q-)app}"
}

main "$@"
