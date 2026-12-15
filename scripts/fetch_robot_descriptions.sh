#!/usr/bin/env bash
set -euo pipefail

fetch() {  # repo rev dest sparse_path check_file
    local repo=$1 rev=$2 dest=$3 sparse=$4 check=$5
    # Up to date only if this commit was fetched with this sparse path (a changed path alone refetches).
    if [ "$(cat "$dest/.fetched" 2>/dev/null)" = "$rev $sparse" ] &&
        [ "$(git -C "$dest" rev-parse HEAD 2>/dev/null)" = "$rev" ]; then return 0; fi
    rm -rf "$dest" && git init -q "$dest"
    git -C "$dest" remote add origin "$repo"
    git -C "$dest" sparse-checkout set "$sparse"
    git -C "$dest" fetch -q --depth 1 origin "$rev" && git -C "$dest" checkout -q FETCH_HEAD
    test -f "$dest/$check"
    echo "$rev $sparse" >"$dest/.fetched"
}

# The repo's thirdparty/ (gitignored), wherever the script is run from.
BASE="${MODELS_DIR:-$(cd "$(dirname "$0")/.." && pwd)/thirdparty/robot_descriptions}"
LIST="$(dirname "$0")/robot_descriptions.json"
# The old layout was one checkout in $BASE itself, with a COLCON_IGNORE that would hide every repo
# fetched below it. Stop rather than delete it here.
if [ -e "$BASE/.git" ]; then
    echo "$BASE holds the old single-repo checkout. Delete it (rm -rf $BASE) and run this script again." >&2
    exit 1
fi
jq -r '.[] | [.name, .repo, .rev, .sparse, .check, .colcon_ignore] | @tsv' "$LIST" |
while IFS=$'\t' read -r name repo rev sparse check ignore; do
    fetch "$repo" "$rev" "$BASE/$name" "$sparse" "$check"
    if [ "$ignore" = true ]; then touch "$BASE/$name/COLCON_IGNORE"; fi
done
# Patching the MiR100 CMakeLists.txt due to not having the gazebo package
sed -i '/find_package(gazebo_ros REQUIRED)/d' "$BASE/mir100/mir_description/CMakeLists.txt"
