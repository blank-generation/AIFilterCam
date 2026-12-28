#!/bin/zsh
# Builds the app and packages it as dist/AIFilterCam-<version>.zip, then writes
# the zip's checksum into install.sh. Run setup_coreml.sh first.
#
# To release: set VERSION in install.sh, run this, upload the zip to a GitHub
# release tagged v<version>, then push install.sh. Packaging again gives a new
# checksum, so the zip and install.sh must come from the same run.
set -euo pipefail

ROOT="${0:A:h:h}"
OF_ROOT="${ROOT:h:h:h}"
UNET="$ROOT/bin/data/sd-turbo-single-pass/Unet.mlmodelc"
VERSION="$(/usr/bin/sed -n 's/^VERSION="\(.*\)"$/\1/p' "$ROOT/install.sh")"
DIST="$ROOT/dist"
OUT="$DIST/AIFilterCam"
ZIP="$DIST/AIFilterCam-$VERSION.zip"
APP="$OUT/AIFilterCam.app"
MODEL="$OUT/data/sd-turbo-live"
LICENSES="$OUT/licenses"

[[ -n "$VERSION" ]] || { print -u2 "No VERSION in install.sh"; exit 1; }
[[ -f "$UNET/model.mil" ]] || { print -u2 "Run setup_coreml.sh first"; exit 1; }

cd "$ROOT"
PATH="/usr/bin:/bin:/usr/sbin:/sbin" /usr/bin/make Release

/bin/rm -rf "$OUT" "$ZIP"
/bin/mkdir -p "$MODEL/Unet.mlmodelc" "$LICENSES/openFrameworks"
/usr/bin/ditto --norsrc --noextattr --noqtn "$ROOT/bin/AIFilterCam.app" "$APP"

PLIST="$APP/Contents/Info.plist"
/usr/bin/plutil -replace CFBundleShortVersionString -string "$VERSION" "$PLIST"
/usr/bin/plutil -replace CFBundleVersion -string "$VERSION" "$PLIST"

# openFrameworks compiles in the path of its source folder. Blank it out,
# keeping its length so nothing in the binary moves.
OF_ROOT="$OF_ROOT" /usr/bin/perl -0777 -pi -e 's/\Q$ENV{OF_ROOT}\E/"_" x length($&)/ge' \
    "$APP/Contents/MacOS/AIFilterCam"

# An ad hoc signature: free, but without a paid Apple certificate macOS blocks
# copies downloaded with a browser until the user allows them.
for item in "$APP/Contents/Frameworks/libStableDiffusionPlugin.dylib" \
            "$APP/Contents/Frameworks/Syphon.framework" "$APP"; do
    /usr/bin/codesign --force --sign - "$item"
done
/usr/bin/codesign --verify --deep --strict "$APP"

# The model files made for AIFilterCam. install.sh downloads the rest.
for file in model.mil metadata.json coremldata.bin analytics; do
    /bin/cp -R "$UNET/$file" "$MODEL/Unet.mlmodelc/"
done
/bin/cp -R "$ROOT"/models/taesd/VAE{Encoder,Decoder}.mlmodelc "$MODEL/"

/bin/cp "$ROOT/LICENSE" "$LICENSES/AIFilterCam.txt"
/bin/cp "$ROOT/THIRD_PARTY.md" "$ROOT"/release/licenses/* "$LICENSES/"
/bin/cp "$ROOT/models/taesd/LICENSE" "$LICENSES/TAESD.txt"
/bin/cp "$OF_ROOT/addons/ofxSyphon/License.txt" "$LICENSES/ofxSyphon and Syphon.txt"
/bin/cp "$OF_ROOT/LICENSE.md" "$LICENSES/openFrameworks/openFrameworks.md"
for folder in "$OF_ROOT"/libs/*/license; do
    /bin/cp -R "$folder" "$LICENSES/openFrameworks/${folder:h:t}"
done

/bin/cat > "$OUT/READ ME FIRST.txt" <<TXT
AIFilterCam $VERSION

This zip does not include the AI model (2.4 GB). To install the app with the
model, paste this line into Terminal:

curl -fsSL https://raw.githubusercontent.com/blank-generation/AIFilterCam/main/install.sh | zsh

https://github.com/blank-generation/AIFilterCam
TXT

/usr/bin/find "$OUT" -name .DS_Store -delete
if /usr/bin/grep -rqF "$HOME" "$OUT"; then
    print -u2 "The package still contains $HOME"
    exit 1
fi
/usr/bin/ditto -c -k --norsrc --noextattr --noqtn --keepParent "$OUT" "$ZIP"

SUM="$(/usr/bin/shasum -a 256 "$ZIP" | /usr/bin/cut -d ' ' -f 1)"
/usr/bin/sed -i '' "s/^ZIP_SHA256=.*/ZIP_SHA256=\"$SUM\"/" "$ROOT/install.sh"
print
/usr/bin/du -h "$ZIP"
print "SHA-256 $SUM, written to install.sh"
