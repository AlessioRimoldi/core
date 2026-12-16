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
    m: float = _p(0.1406, T.P_M, "literature", "Mathavan 2010; the set weighs 140 g a ball, cue ball included (2026-11-23)")
    g: float = _p(9.81, T.P_G, "nominal", "")
    # Cloth
    mu_s: float = _p(0.15889, T.P_MU_S, "legacy", "literature 0.178-0.245 on snooker cloth (Mathavan 2009)")
    mu_r: float = _p(0.010348, T.P_MU_R, "legacy", "deceleration / g; literature 0.0127-0.0129 (Mathavan 2009)")
    alpha_sp: float = _p(10.9, T.P_ALPHA_SP, "literature, estimate", "vertical-axis spin decay, rad/s^2; range 5-15")
    k_slide: float = _p(1.0, T.P_K_SLIDE, "nominal", "spin-decay multiplier while sliding (FastFiz uses 0.25)")
    k_roll: float = _p(1.0, T.P_K_ROLL, "nominal", "spin-decay multiplier while rolling")
    nap_x: float = _p(0.0, T.P_NAP_X, "official", "nap runs from the baulk cushion to the top cushion (WPBSA)")
    nap_y: float = _p(1.0, T.P_NAP_Y, "official", "")
    k_nap: float = _p(
        0.15,
        T.P_K_NAP,
        "literature prior, estimate",
        "rolling: a = -mu_r g v_hat + k_nap mu_r g nap_dir (nap as a gentle slope; slow balls curve "
        "downstream). Must be in [0, 1). Prior: a slow plain ball rolled across the table (to rest "
        "~1.5 m across) curves 3-6 in downstream (R. Shepard, rec.sport.billiard 1996), which the "
        "model gives for k_nap 0.10-0.20 (drift ~ k_nap * distance / 2); 0.15 is the midpoint. It also "
        "makes a straight roll 1/(1-k) longer with the nap and 1/(1+k) shorter against it.",
    )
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
    m_cue: float = _p(
        0.351,
        T.P_M_CUE,
        "measured",
        "axial moving mass: LinMot slider 340 g (datasheet) + cue piece 11 g (weighed 2026-11-30), docs/cue_info.md",
    )
    e_tip: float = _p(0.74, T.P_E_TIP, "legacy", "agrees with leather tips 0.71-0.75")
    m_end: float = _p(
        0.155 / 30.0,
        T.P_M_END,
        "nominal, estimate",
        "lateral end-mass of a normal cue; <= 0 disables squirt. Our short piece on a steel slider is likely heavier",
    )
    mu_tip: float = _p(0.6, T.P_MU_TIP, "literature", "tip-ball friction; miscue above this ratio")
    max_offset: float = _p(
        0.70,
        T.P_MAX_OFFSET,
        "literature, estimate",
        "largest cue-axis offset as a fraction of R. 0.70 is the 0.5 R contact offset used before 2026-12-15 "
        "(0.5 (R + r_tip) / R); check whether Alciatore's ~0.5 R miscue rule means the cue axis or the contact",
    )
    r_tip: float = _p(
        0.0106045,
        T.P_R_TIP,
        "nominal",
        "tip dome radius, nickel shape (Alciatore TP B-1); cues.yaml tip.shape. 0 = point tip, no edge limit",
    )
    d_tip: float = _p(0.010, T.P_D_TIP, "measured", "tip diameter of the cue piece sawn_tip_120 (2026-11-30)")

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


def validate(params: np.ndarray) -> None:
    """Raise ValueError if any row of a (num_envs, NUM_PARAMS) parameter array breaks the models'
    assumptions (a frozen or never-stopping ball, restitution above 1, a missing tip edge)."""
    params = np.asarray(params, dtype=np.float64)

    def col(name: str) -> np.ndarray:
        return params[:, BallParams.column(name)]

    k_nap = col("k_nap")
    checks = [
        (~np.isfinite(params).all(axis=1), "every parameter must be finite"),
        (
            (k_nap < 0.0) | (k_nap >= 1.0),
            "k_nap must be in [0, 1): at 1 or above the nap push balances rolling resistance and balls never stop",
        ),
        (
            (k_nap > 0.0) & (col("nap_x") ** 2 + col("nap_y") ** 2 == 0.0),
            "nap_x, nap_y must not both be 0 while k_nap > 0 (rolling balls would freeze)",
        ),
        (
            np.any([col(n) <= 0.0 for n in ("R", "m", "g", "mu_s", "mu_r", "alpha_sp", "m_cue")], axis=0),
            "R, m, g, mu_s, mu_r, alpha_sp and m_cue must be positive (a zero friction or decay never stops a ball)",
        ),
        (
            np.any([(col(n) < 0.0) | (col(n) > 1.0) for n in ("e_bb", "e_cushion", "e_tip", "e_mirror")], axis=0),
            "e_bb, e_cushion, e_tip and e_mirror must be in [0, 1]",
        ),
        ((col("sin_theta") < 0.0) | (col("sin_theta") >= 1.0), "sin_theta must be in [0, 1)"),
        ((col("r_tip") < 0.0) | ((col("r_tip") > 0.0) & (col("d_tip") <= 0.0)), "r_tip must be >= 0, and d_tip > 0 when r_tip > 0"),
    ]
    for bad, message in checks:
        if np.any(bad):
            raise ValueError(f"{message} (environments {np.flatnonzero(bad)[:8].tolist()})")
