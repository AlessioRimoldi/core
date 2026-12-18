# syntax=docker/dockerfile:1.7
# Dev image for mhe-retarget: the pixi env (all extras) plus EGL/OSMesa for headless MuJoCo rendering.
# Only the environment lives in the image; src/, tests/, scripts/, data/ and runs/ are bind-mounted
# (docker/docker-compose.yaml). The same image becomes the Euler Apptainer image (scripts/build_sif.sh).
# No CUDA base: GPU libraries come with the Python wheels, and the driver from the host.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git unzip libegl1 libgl1 libglvnd0 libosmesa6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/prefix-dev/pixi:0.81.0 /usr/local/bin/pixi /usr/local/bin/pixi

WORKDIR /workspace/mhe-retarget
# Install from the lock file with a stub package; the editable install points at src/, which is
# mounted at runtime. A change to pyproject.toml or pixi.lock needs a rebuild.
COPY pyproject.toml pixi.lock README.md LICENSE NOTICE ./
RUN mkdir -p src/mhe_retarget && touch src/mhe_retarget/__init__.py \
    && pixi install --frozen \
    && rm -rf /root/.cache/rattler

# The env's bin on PATH instead of `pixi run`, so it also works in Apptainer and as a non-root user.
ENV PATH=/workspace/mhe-retarget/.pixi/envs/default/bin:$PATH \
    CONDA_PREFIX=/workspace/mhe-retarget/.pixi/envs/default \
    MUJOCO_GL=egl
CMD ["bash"]
