#!/usr/bin/env bash
# Fetch NVIDIA's soma-retargeter (per-frame GPU IK retargeting, Apache-2.0) into thirdparty/soma-retargeter
# at a pinned commit. A comparison baseline: not part of the package, not in git.
# Usage: scripts/fetch_soma_retargeter.sh [dest]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
URL=https://github.com/NVIDIA/soma-retargeter.git
REV=cbdb2b494a2af82137bf9b6f15122d60167281c4   # 2026-10-01, v0.2.0 docs
DEST="${1:-$REPO_ROOT/thirdparty/soma-retargeter}"

if [ -e "$DEST" ]; then
    echo "$DEST already exists (HEAD $(git -C "$DEST" rev-parse --short HEAD)); leaving it as is."
    exit 0
fi

git init -q "$DEST"
git -C "$DEST" remote add origin "$URL"
git -C "$DEST" fetch -q --depth 1 origin "$REV"
git -C "$DEST" checkout -q FETCH_HEAD
echo "soma-retargeter at ${REV:0:7} in $DEST"
