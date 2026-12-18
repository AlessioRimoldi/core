# mhe-retarget

Interaction-preserving humanoid motion retargeting as constrained moving-horizon estimation (MHE).
The noisy human reconstruction, from mocap or monocular video, is a measurement of the robot trajectory;
the interaction-mesh Laplacian is the measurement model; contact anchors and kinematic limits are hard constraints.

**Status:** early development. The plan is in [TO-DO.md](TO-DO.md).

## Development

```bash
pixi install            # dev environment (Python 3.12, the package in editable mode with all extras)
pixi run test
pixi run lint
pixi run mhe-retarget --help
```

Data and baselines are not in git:

```bash
pixi run fetch-omomo     # OMOMO (InterMimic's processed version, 0.9 GB download) into data/omomo/
pixi run fetch-holosoma  # holosoma / OmniRetarget, the comparison baseline, into thirdparty/holosoma/
```

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
