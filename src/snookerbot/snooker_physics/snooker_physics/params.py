"""Physical parameters with their starting values and where each value comes from.

Status of each value:
- ``legacy``: estimated by Luzian (2019-20) from overhead-camera footage of the real table
  (deepgreen ``catkin_ws/src/ui/src/simulator.py``). Used as the starting point.
- ``literature``: no legacy value exists; taken from a published source.
- ``nominal``: assumed.
- ``estimate``: must be measured on the real table before results can be trusted.
"""

from dataclasses import dataclass, field, fields

import numpy as np

from . import types as T


def _p(default: float, column: int, status: str, source: str):
    return field(default=default, metadata={"column": column, "status": status, "source": source})


@dataclass
class BallParams:
    """One set of physical parameters. ``to_array`` gives the per-environment array the kernels read."""

    # Ball
    R: float = _p(0.02625, T.P_R, "legacy", "agrees with WPBSA 52.5 mm +/- 0.05 mm")
    m: float = _p(0.155, T.P_M, "legacy, suspect", "literature 0.1406 kg (Mathavan 2010); weigh the set")
    g: float = _p(9.81, T.P_G, "nominal", "")
    # Cloth
    mu_s: float = _p(0.15889, T.P_MU_S, "legacy", "literature 0.178-0.245 on snooker cloth (Mathavan 2009)")
    mu_r: float = _p(0.010348, T.P_MU_R, "legacy", "deceleration / g; literature 0.0127-0.0129 (Mathavan 2009)")
    alpha_sp: float = _p(10.9, T.P_ALPHA_SP, "literature, estimate", "vertical-axis spin decay, rad/s^2; range 5-15")
    k_slide: float = _p(1.0, T.P_K_SLIDE, "nominal", "spin-decay multiplier while sliding (FastFiz uses 0.25)")
    k_roll: float = _p(1.0, T.P_K_ROLL, "nominal", "spin-decay multiplier while rolling")
    nap_x: float = _p(0.0, T.P_NAP_X, "official", "nap runs from the baulk cushion to the top cushion (WPBSA)")
    nap_y: float = _p(1.0, T.P_NAP_Y, "official", "")
    k_nap: float = _p(0.0, T.P_K_NAP, "nominal, estimate", "mu_r(heading) = mu_r * (1 - k_nap * cos(heading - nap))")
    # Ball-ball
    e_bb: float = _p(0.963, T.P_E_BB, "legacy", "pool 0.92-0.98; 0.89 fitted on snooker balls (Mathavan 2014)")
    ke_bb: float = _p(0.0, T.P_KE_BB, "nominal", "e = e_bb - ke_bb * v_n")
    mu_bb_a: float = _p(0.009951, T.P_MU_BB_A, "literature, estimate", "mu(s) = a + b*exp(-c*s), Alciatore TP A-14")
    mu_bb_b: float = _p(0.108, T.P_MU_BB_B, "literature, estimate", "pool balls, three data points (Marlow)")
    mu_bb_c: float = _p(1.088, T.P_MU_BB_C, "literature, estimate", "s in m/s")
    # Cushion (Mathavan 2010)
    sin_theta: float = _p(0.4, T.P_SIN_THETA, "literature, estimate", "(h - R)/R with nose height h = 7R/5")
    e_cushion: float = _p(0.98, T.P_E_CUSHION, "literature, estimate", "energetic restitution at low speed")
    ke_cushion: float = _p(
        0.056, T.P_KE_CUSHION, "estimate", "e = e_cushion - ke_cushion * v_n; first guess to match rebound 0.81"
    )
    mu_w: float = _p(0.14, T.P_MU_W, "literature, estimate", "ball-cushion friction (Mathavan 2010)")
    e_mirror: float = _p(0.81, T.P_E_MIRROR, "legacy", "rebound ratio for the mirror-reflection debug model")
    # Cue
    m_cue: float = _p(0.340, T.P_M_CUE, "legacy, estimate", "effective axial moving mass of the cue assembly")
    e_tip: float = _p(0.74, T.P_E_TIP, "legacy", "agrees with leather tips 0.71-0.75")
    m_end: float = _p(0.155 / 30.0, T.P_M_END, "nominal, estimate", "lateral end-mass; <= 0 disables squirt")
    mu_tip: float = _p(0.6, T.P_MU_TIP, "literature", "tip-ball friction; miscue above this ratio")
    max_offset: float = _p(0.5, T.P_MAX_OFFSET, "literature", "largest tip offset as a fraction of R")

    def to_array(self, num_envs: int) -> np.ndarray:
        """Return a ``(num_envs, NUM_PARAMS)`` float64 array with this parameter set in every row."""
        row = np.zeros(T.NUM_PARAMS, dtype=np.float64)
        for f in fields(self):
            row[f.metadata["column"]] = getattr(self, f.name)
        return np.tile(row, (num_envs, 1))

    @classmethod
    def column(cls, name: str) -> int:
        """Column of parameter ``name`` in the per-environment array."""
        for f in fields(cls):
            if f.name == name:
                return f.metadata["column"]
        raise KeyError(name)
