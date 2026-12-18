#!/usr/bin/env bash
# Fetch holosoma (OmniRetarget) into thirdparty/holosoma at a pinned upstream commit and apply
# patches/holosoma/*.patch. It is only the comparison baseline: not part of the package, not in git.
# Usage: scripts/fetch_holosoma.sh [dest]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
URL=https://github.com/amazon-far/holosoma.git
REV=4ffe24712297a48709032d6f3211b487f81c8566
DEST="${1:-$REPO_ROOT/thirdparty/holosoma}"

if [ -e "$DEST" ]; then
    echo "$DEST already exists (HEAD $(git -C "$DEST" rev-parse --short HEAD)); leaving it as is."
    exit 0
fi

git init -q "$DEST"
git -C "$DEST" remote add origin "$URL"
git -C "$DEST" fetch -q --depth 1 origin "$REV"
git -C "$DEST" checkout -q FETCH_HEAD
for patch in "$REPO_ROOT"/patches/holosoma/*.patch; do
    git -C "$DEST" apply "$patch"
    echo "applied $(basename "$patch")"
done
echo "holosoma at ${REV:0:7} (+ patches) in $DEST"
