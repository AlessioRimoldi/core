# mhe-retarget

Interaction-preserving humanoid motion retargeting as constrained moving-horizon estimation (MHE).
The noisy human reconstruction, from mocap or monocular video, is a measurement of the robot trajectory;
the interaction-mesh Laplacian is the measurement model; contact anchors and kinematic limits are hard constraints.

**Status:** early development. The plan is in [TO-DO.md](TO-DO.md).

## Development

The package lives in the core monorepo at `src/common/retargeting/`, with its own pixi workspace, lock file and dev
container, separate from core's Isaac Lab environment. Run the commands below from this directory.

```bash
pixi install            # dev environment (Python 3.12, the package in editable mode with all extras)
pixi run test
pixi run lint
pixi run mhe-retarget --help
```

Docker (dev container with the same env, MLflow on port 5001, and the OmniRetarget baseline):

```bash
./docker.sh build && ./docker.sh start && ./docker.sh enter
```

Data and baselines are not in git:

```bash
pixi run fetch-omomo     # OMOMO (InterMimic's processed version, 0.9 GB download) into data/omomo/
pixi run fetch-holosoma  # holosoma / OmniRetarget, the comparison baseline, into thirdparty/holosoma/
pixi run fetch-soma-retargeter  # NVIDIA soma-retargeter, a second baseline, into thirdparty/soma-retargeter/
```

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
