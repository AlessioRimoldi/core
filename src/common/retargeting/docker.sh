#!/bin/bash
# Dev stack (docker/docker-compose.yaml): the dev container, MLflow, and the OmniRetarget baseline.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
mkdir -p data runs docker/data/mlflow   # created as you, so the containers can write to them
HOST_UID="$(id -u)"
HOST_GID="$(id -g)"
export HOST_UID HOST_GID
compose=(docker compose -f docker/docker-compose.yaml)

command="${1:-}"
[ $# -gt 0 ] && shift
case "$command" in
    start) "${compose[@]}" up -d dev mlflow
           echo "MLflow UI: http://localhost:${MLFLOW_PORT:-5001}" ;;
    stop)  "${compose[@]}" --profile baseline down ;;
    enter) "${compose[@]}" exec dev bash ;;
    build) "${compose[@]}" --profile baseline build "$@" ;;
    run)   "${compose[@]}" run --rm dev "$@" ;;
    baseline) "${compose[@]}" run --rm baseline "$@" ;;
    *)
        echo "Usage: $0 {start|stop|enter|build|run <cmd>|baseline <cmd>}"
        echo ""
        echo "  start           Start the dev container and MLflow (UI on port \${MLFLOW_PORT:-5001})"
        echo "  stop            Stop everything"
        echo "  enter           Open a shell in the dev container"
        echo "  build [svc]     Build the images (dev, baseline)"
        echo "  run <cmd>       Run a command in a fresh dev container"
        echo "  baseline <cmd>  Run a command in the OmniRetarget container (scripts/fetch_holosoma.sh first)"
        exit 1 ;;
esac
