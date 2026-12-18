#!/usr/bin/env bash
# Fetch the BEHAVE test split (Date03: 90 sequences, human + object interaction) into data/behave/:
# colour videos of one Kinect view, 30 fps SMPL-H and object fits, object meshes, calibrations,
# frame times and the split. Used for evaluation only.
#
# Licence: BEHAVE dataset licence (MPG), non-commercial research only; downloading means accepting it:
#   https://virtualhumans.mpi-inf.mpg.de/behave/license.html
# Data derived from BEHAVE (e.g. retargeted motions) must not be shared without MPG's permission.
#
# Usage: scripts/fetch_behave.sh [dest]   (env VIEWS="1" picks the Kinect views to keep, 0-3)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE=https://datasets.d2.mpi-inf.mpg.de/cvpr22behave
DEST="${1:-$REPO_ROOT/data/behave}"
VIEWS="${VIEWS:-1}"
DL="$DEST/_downloads"

# Already extracted (the downloads are deleted after extraction): 92 videos (90 sequences + 2 empty) per view.
expected=$((92 * $(wc -w <<<"$VIEWS")))
if [ -d "$DEST/params" ] && [ "$(find "$DEST/videos" -name '*.mp4' 2>/dev/null | wc -l)" -ge "$expected" ]; then
    echo "$DEST already has the BEHAVE test split (views: $VIEWS)."
    exit 0
fi

# file  size in bytes (Content-Length, checked 2026-12-16)
FILES=(
    "split.json 10555"
    "behave-30fps-error_frames.json 13376"
    "objects.zip 196462227"
    "calibs.zip 395854758"
    "behave-30fps-params-v1.tar 159016960"
    "video/date03_time.tar 16455680"
    "video/date03_color.tar 17733017600"
)

mkdir -p "$DL"
for entry in "${FILES[@]}"; do
    read -r file size <<<"$entry"
    out="$DL/$(basename "$file")"
    if [ ! -f "$out" ] || [ "$(stat -c %s "$out")" -ne "$size" ]; then
        echo "downloading $file"
        curl -L --fail -C - --progress-bar -o "$out" "$BASE/$file"
    fi
    if [ "$(stat -c %s "$out")" -ne "$size" ]; then
        echo "error: $out is $(stat -c %s "$out") bytes, expected $size" >&2
        exit 1
    fi
done

cp "$DL/split.json" "$DL/behave-30fps-error_frames.json" "$DEST/"
unzip -q -o "$DL/objects.zip" -d "$DEST"   # -> objects/<object>/
unzip -q -o "$DL/calibs.zip" -d "$DEST"    # -> calibs/<date>/, calibs/intrinsics/
mkdir -p "$DEST/params" "$DEST/times" "$DEST/videos"
tar -xf "$DL/behave-30fps-params-v1.tar" -C "$DEST/params"
tar -xf "$DL/date03_time.tar" -C "$DEST/times"
patterns=()
for v in $VIEWS; do patterns+=("*.$v.color.mp4"); done
tar -xf "$DL/date03_color.tar" -C "$DEST/videos" --wildcards "${patterns[@]}"

rm -rf "$DL"
echo "BEHAVE Date03 in $DEST: $(find "$DEST/videos" -name '*.mp4' | wc -l) videos (views: $VIEWS)"
