#!/usr/bin/env bash
set -euo pipefail

SOURCEROBOTICS_REPO=https://github.com/Source-Robotics/robot_descriptions.git
SOURCEROBOTICS_REV=15a3b7e0f6dac387af26ba628a3072ba036f3a58   # v2.15.1
DEST="${MODELS_DIR:-thirdparty/robot_descriptions}"

if [ "$(git -C "$DEST" rev-parse HEAD 2>/dev/null)" = "$SOURCEROBOTICS_REV" ]; then exit 0;
fi
rm -rf "$DEST" && git init -q "$DEST" && cd "$DEST"
git remote add origin "$SOURCEROBOTICS_REPO"
git sparse-checkout set urdf/parol6_description
git fetch -q --depth 1 origin "$SOURCEROBOTICS_REV" && git checkout -q FETCH_HEAD
touch COLCON_IGNORE
test -f urdf/parol6_description/parol6_flange.urdf
