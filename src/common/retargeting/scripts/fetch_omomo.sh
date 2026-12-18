#!/usr/bin/env bash
# Fetch OMOMO as processed by InterMimic (the version holosoma uses: SMPL-H joints + object
# poses, one .pt per clip) into data/omomo/. Source: the Google Drive link in holosoma's README.
# Usage: scripts/fetch_omomo.sh [dest]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
URL="https://drive.usercontent.google.com/download?id=141YoPOd2DlJ4jhU2cpZO5VU5GzV_lm5j&export=download&confirm=t"
ZIP_BYTES=929217048   # OMOMO_new.zip
N_CLIPS=4421
DEST="${1:-$REPO_ROOT/data/omomo}"

if [ -d "$DEST" ] && [ "$(find "$DEST" -maxdepth 1 -name '*.pt' | wc -l)" -eq "$N_CLIPS" ]; then
    echo "$DEST already has the $N_CLIPS clips."
    exit 0
fi

TMP="$(mktemp -d "$(dirname "$DEST")/.omomo.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
curl -L --fail --progress-bar -o "$TMP/OMOMO_new.zip" "$URL"
if [ "$(stat -c %s "$TMP/OMOMO_new.zip")" -ne "$ZIP_BYTES" ]; then
    echo "error: OMOMO_new.zip is $(stat -c %s "$TMP/OMOMO_new.zip") bytes, expected $ZIP_BYTES" >&2
    exit 1
fi
unzip -q "$TMP/OMOMO_new.zip" -d "$TMP"
mkdir -p "$DEST"
mv "$TMP"/OMOMO_new/*.pt "$DEST"/
echo "$(find "$DEST" -maxdepth 1 -name '*.pt' | wc -l) clips in $DEST"
