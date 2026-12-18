# syntax=docker/dockerfile:1.7
# Slim image for holosoma_retargeting (OmniRetarget). CPU-only: the retargeter is
# MuJoCo + CVXPY/Clarabel; torch is only used to load SMPL data.
# Replaces upstream's CI image (Isaac Sim 5.1 base + Miniconda + CUDA torch).
#
# Build context: thirdparty/holosoma/src/holosoma_retargeting (scripts/fetch_holosoma.sh).
# Source is bind-mounted at runtime (see docker-compose.yaml); only dependencies live in the image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# git: robot_descriptions fetches models on demand; libgl/libegl: trimesh/pyopengl/mujoco imports
RUN apt-get update && apt-get install -y --no-install-recommends \
        git libgl1 libegl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/holosoma_retargeting

# CPU torch first so the package's plain "torch" requirement doesn't pull CUDA wheels.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install deps from package metadata only, with a stub module; the real source is mounted
# over /workspace/holosoma_retargeting/holosoma_retargeting at runtime.
COPY pyproject.toml README.md ./
# Upstream leaves mujoco unpinned; pin the version our results were verified with.
# (Newer MuJoCo enum semantics silently froze all joints before the fix on
# fix/mujoco-enum-jacobian in the holosoma submodule.)
ARG MUJOCO_VERSION=3.17.0
RUN --mount=type=cache,target=/root/.cache/pip \
    mkdir holosoma_retargeting && touch holosoma_retargeting/__init__.py && \
    pip install -e . "mujoco==${MUJOCO_VERSION}"

WORKDIR /workspace/holosoma_retargeting/holosoma_retargeting
CMD ["bash"]
