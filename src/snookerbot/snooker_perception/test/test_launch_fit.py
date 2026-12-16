"""The launch-state fit: with the commanded side and height as a prior, the result does not depend on
where the fit starts (without it, side and azimuth trade off along a straight track)."""

import numpy as np

from snooker_perception.launch_fit import Observation, fit_launch, predict

TRUTH = np.array([0.0, 1.0, np.pi / 2, 0.0, 0.0])  # t0, cue speed, azimuth, side, height
STARTS = [TRUTH + [0.002, 0.02, 0.003, 0.0, 0.0], TRUTH + [-0.004, -0.04, -0.005, 0.0, 0.0], TRUTH]


def track(outliers: bool):
    rng = np.random.default_rng(0)
    pos = np.zeros((22, 2))
    pos[0] = [0.0, -1.0]
    on = np.zeros(22, bool)
    on[0] = True
    t = np.arange(0.02, 0.45, 1 / 60)
    ball = np.zeros(len(t), int)
    xy = predict(pos, on, 0.0, TRUTH[None], t, ball)[0] + rng.normal(size=(len(t), 2)) * 1e-3
    if outliers:
        xy[rng.choice(len(t), 3, replace=False)] += [0.0, 0.012]  # 12-sigma outliers
    return pos, on, Observation(t, ball, xy, np.repeat(np.eye(2)[None] * 1e-6, len(t), 0))


def test_fits_from_different_starts_agree_with_a_prior_on_the_tip_offsets():
    prior = (TRUTH, np.array([np.inf, np.inf, np.inf, 0.02, 0.02]))  # commanded side and height, 0.02 R
    for outliers in (False, True):
        pos, on, obs = track(outliers)
        fits = [fit_launch(pos, on, 0.0, obs, s, prior=prior) for s in STARTS]
        sigma = np.sqrt(np.diag(fits[-1].cov))
        spread = np.ptp(np.array([f.theta for f in fits]), axis=0)
        assert np.all(spread < 0.1 * sigma), (outliers, spread / sigma)
