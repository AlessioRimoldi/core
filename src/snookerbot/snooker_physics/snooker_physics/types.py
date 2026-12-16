"""Shared types, enums and numerical constants for the snooker ball simulator.

Conventions (used everywhere in this package):
- SI units. Table plane is x, y; z is up. The origin is the centre of the playing area,
  x runs across the width and +y points from the baulk end to the top (black) cushion.
- Balls stay on the bed (planar model) but carry a full 3D spin vector ``omega``.
- Slip of the ball's contact point on the cloth: ``u = v + R * (z_hat x omega)``.
- All floating-point data is float64.
"""

import warp as wp

Scalar = wp.float64
vec2 = wp.vec2d
vec3 = wp.vec3d
mat33 = wp.mat33d

NUM_BALLS = 22
CUE_BALL = 0

# Motion states
STATIONARY = 0
SPINNING = 1
SLIDING = 2
ROLLING = 3
POCKETED = 4
ABSENT = 5

# Event types
EV_NONE = 0
EV_BALL_BALL = 1
EV_CUSHION_LINE = 2
EV_CUSHION_ARC = 3
EV_POCKET = 4
EV_SLIDE_TO_ROLL = 5
EV_ROLL_END = 6
EV_SPIN_END = 7
EV_RECHECK = 8  # internal: a ball's look-ahead horizon has passed; recompute its entry (not logged)

# Per-environment status flags (bit mask)
ST_AT_REST = 1
ST_EVENT_CAP = 2
ST_ZERO_TIME_CASCADE = 4
ST_MISCUE = 8
ST_LOG_OVERFLOW = 16
ST_REFINE_CAP = 32  # a contact on a nap-curved path did not converge; it was re-checked later instead
ST_DOUBLE_HIT = 64  # the cue touched the cue ball again within the same shot (a foul); the shot went on
ST_NO_CUE_BALL = 128  # a strike was asked for, but the cue ball is potted or absent: nothing was struck

# Model selectors
BB_CLOSED_FORM = 0
BB_CLOTH_TERM = 1
BB_MATHAVAN = 2

CUSHION_MATHAVAN = 0
CUSHION_MIRROR = 1

# Columns of the per-environment parameter array (see params.py for meaning and provenance)
P_R = 0
P_M = 1
P_G = 2
P_MU_S = 3
P_MU_R = 4
P_ALPHA_SP = 5
P_K_SLIDE = 6
P_K_ROLL = 7
P_NAP_X = 8
P_NAP_Y = 9
P_K_NAP = 10
P_E_BB = 11
P_KE_BB = 12
P_MU_BB_A = 13
P_MU_BB_B = 14
P_MU_BB_C = 15
P_SIN_THETA = 16
P_E_CUSHION = 17
P_KE_CUSHION = 18
P_MU_W = 19
P_E_MIRROR = 20
P_M_CUE = 21
P_E_TIP = 22
P_M_END = 23
P_MU_TIP = 24
P_MAX_OFFSET = 25
P_R_TIP = 26
P_D_TIP = 27
NUM_PARAMS = 28

# Numerical settings (not physical parameters)
MAX_LOGGED_EVENTS = 256
# Speeds below these are treated as zero when classifying a ball's motion state.
TOL_SPEED = 1.0e-9  # m/s
TOL_SPIN = 1.0e-9  # rad/s
# Two surfaces closer than this are "in contact".
TOL_CONTACT = 1.0e-9  # m
# Closing speeds below this are treated as zero.
TOL_CLOSING = 1.0e-9  # m/s
# Every resolved contact leaves at least this separation speed. This bounds the event rate when
# friction keeps pressing two bodies together (a ball hugging a cushion, a ball pushing another).
V_SEP_MIN = 5.0e-3  # m/s
# More consecutive events than this without time advancing sets ST_ZERO_TIME_CASCADE.
MAX_ZERO_TIME_EVENTS = 64
# "No event" marker for event times.
T_INF = 1.0e30
# Balls curving under the nap (motion.nap_*). A curving ball looks ahead only as far as its path
# stays within NAP_SLACK_MAX of its quadratic expansion, so the cheap distance tests still reject
# most pairs. A candidate contact is refined on the exact path until the expansion error is below
# NAP_TOL (well inside TOL_CONTACT), in at most MAX_REFINE rounds.
NAP_SLACK_MAX = 1.0e-3  # m
NAP_TOL = 1.0e-10  # m
MAX_REFINE = 48
NEWTON_POLISH = 16  # Newton steps on the exact gap once a contact on a curved path is located


@wp.struct
class Params:
    """Physical parameters of one environment, loaded from a row of the parameter array."""

    R: Scalar
    m: Scalar
    g: Scalar
    mu_s: Scalar
    mu_r: Scalar
    alpha_sp: Scalar
    k_slide: Scalar
    k_roll: Scalar
    nap_dir: vec2
    k_nap: Scalar
    e_bb: Scalar
    ke_bb: Scalar
    mu_bb_a: Scalar
    mu_bb_b: Scalar
    mu_bb_c: Scalar
    sin_theta: Scalar
    cos_theta: Scalar
    e_cushion: Scalar
    ke_cushion: Scalar
    mu_w: Scalar
    e_mirror: Scalar
    m_cue: Scalar
    e_tip: Scalar
    m_end: Scalar
    mu_tip: Scalar
    max_offset: Scalar
    r_tip: Scalar
    d_tip: Scalar


@wp.func
def load_params(params: wp.array2d[Scalar], e: int) -> Params:
    p = Params()
    p.R = params[e, P_R]
    p.m = params[e, P_M]
    p.g = params[e, P_G]
    p.mu_s = params[e, P_MU_S]
    p.mu_r = params[e, P_MU_R]
    p.alpha_sp = params[e, P_ALPHA_SP]
    p.k_slide = params[e, P_K_SLIDE]
    p.k_roll = params[e, P_K_ROLL]
    p.nap_dir = vec2(params[e, P_NAP_X], params[e, P_NAP_Y])
    p.k_nap = params[e, P_K_NAP]
    p.e_bb = params[e, P_E_BB]
    p.ke_bb = params[e, P_KE_BB]
    p.mu_bb_a = params[e, P_MU_BB_A]
    p.mu_bb_b = params[e, P_MU_BB_B]
    p.mu_bb_c = params[e, P_MU_BB_C]
    p.sin_theta = params[e, P_SIN_THETA]
    p.cos_theta = wp.sqrt(Scalar(1.0) - p.sin_theta * p.sin_theta)
    p.e_cushion = params[e, P_E_CUSHION]
    p.ke_cushion = params[e, P_KE_CUSHION]
    p.mu_w = params[e, P_MU_W]
    p.e_mirror = params[e, P_E_MIRROR]
    p.m_cue = params[e, P_M_CUE]
    p.e_tip = params[e, P_E_TIP]
    p.m_end = params[e, P_M_END]
    p.mu_tip = params[e, P_MU_TIP]
    p.max_offset = params[e, P_MAX_OFFSET]
    p.r_tip = params[e, P_R_TIP]
    p.d_tip = params[e, P_D_TIP]
    return p
