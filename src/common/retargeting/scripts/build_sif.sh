#!/usr/bin/env bash
# Build the Apptainer image for Euler from the dev Docker image (run `./docker.sh build dev` first).
# Uses a local apptainer if there is one, otherwise the official apptainer container.
#
#   scripts/build_sif.sh [out.sif]        # default: runs/mhe-retarget.sif
#
# Copy the .sif to Euler (one file), then, in the repo checkout there:
#   apptainer exec --nv --bind src:/workspace/mhe-retarget/src runs/mhe-retarget.sif mhe-retarget --help
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE=mhe-retarget/dev:latest
APPTAINER_IMAGE=ghcr.io/apptainer/apptainer:1.4.5
OUT="$(realpath -m "${1:-$REPO_ROOT/runs/mhe-retarget.sif}")"
DIR="$(dirname "$OUT")"
TAR="$DIR/.mhe-retarget-dev.tar"

mkdir -p "$DIR"
trap 'rm -f "$TAR"; rm -rf "$DIR/.apptainer"' EXIT
docker save -o "$TAR" "$IMAGE"
if command -v apptainer >/dev/null; then
    apptainer build --force "$OUT" "docker-archive://$TAR"
else
    # apptainer needs a known user, so build as the container's root and hand the file back to you.
    docker run --rm -v "$DIR":/work \
        -e APPTAINER_CACHEDIR=/work/.apptainer/cache -e APPTAINER_TMPDIR=/work/.apptainer/tmp \
        "$APPTAINER_IMAGE" sh -c "mkdir -p /work/.apptainer/cache /work/.apptainer/tmp && \
            apptainer build --force /work/$(basename "$OUT") docker-archive:///work/$(basename "$TAR") && \
            chown $(id -u):$(id -g) /work/$(basename "$OUT") && rm -rf /work/.apptainer"
fi
echo "built $OUT ($(du -h "$OUT" | cut -f1))"
