"""Where on the table can the SnookerBot's UR3 play a shot?

    xacro src/snookerbot/snookerbot_description/urdf/snookerbot.urdf.xacro > /tmp/snookerbot.urdf   # ROS shell
    pixi run python src/snookerbot/snookerbot_description/tools/reach_map.py --urdf /tmp/snookerbot.urdf \
        --out /tmp/reach.npz
    (another UR arm: expand the xacro with ur_type:=ur7e and add --arm UR7e; it only labels the figure)
    pixi run python src/snookerbot/snookerbot_description/tools/reach_map.py --plot /tmp/reach.npz --png reach.png \
        [--sweep reach_sweep.npz] [--mount other_clearance.npz]
    pixi run python src/snookerbot/snookerbot_description/tools/reach_map.py --coverage sweep_a.npz [sweep_b.npz] \
        --png cue_length_coverage.png   (sweeps run with --cumulative and several --reach values)

For every cue-ball position on a grid over the playing area and every shot direction, the script searches
UR3 base positions around the table, cue elevations and rolls of the end effector about the cue axis for an
inverse-kinematics solution that collides with neither the table nor the robot itself. A direction is
playable if any combination works; the lowest elevation that works is stored.

Sources:
- Robot: the UR3 chain with its calibrated kinematics and the base height (MiR top plate + mount box) from the
  expanded snookerbot xacro. Collision capsules are fitted to ur_description's collision meshes.
- Table: snooker_physics TableSpec (playing area) and snooker_table_description collision.yaml (rails, body).
- Cue end effector: the links of cue_end_effector.xacro in the same URDF (printed mount, LinMot stator, slider
  and the cue on it), as capsules. The slider and cue are swept from home to the stroke at impact.
- --clearance (UR base axis to the table's outer edge) defaults to how far the mount box's front stands ahead of
  the UR axis (assembly.yaml: 0.08 m) plus 5 mm, as in the budget runs; unmeasured: the mount's turn on the flange.
  --reach (TCP to cue-ball centre; the default 0.35 m is `shot_distance` in the legacy deepgreen
  robo_communication_node.py) sets how far the LinMot has pushed the cue when it hits.

The table is symmetric about both axes and the robot can stand on any side, so only the quadrant x, y >= 0
is computed; --plot mirrors it.
"""

import argparse
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import yaml

SRC = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SRC / "snookerbot/snooker_physics"))

from snooker_physics.params import BallParams  # noqa: E402
from snooker_physics.table import TableSpec, build_geometry  # noqa: E402

TABLE_COLLISION = SRC / "snookerbot/snooker_table_description/config/collision.yaml"
ASSEMBLY = SRC / "snookerbot/snookerbot_description/config/assembly.yaml"
SAGITTA = 0.5e-3  # the most a sampled capsule may miss an edge passing between two samples [m]


def default_clearance(gap: float = 0.005) -> float:
    """UR base axis to the table's outer edge when the mount box's front stands `gap` from it (assembly.yaml)."""

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("!degrees", lambda loader, node: math.radians(float(loader.construct_scalar(node))))
    a = yaml.load(ASSEMBLY.read_text(), Loader=Loader)
    ur_x = a["support_plate"]["on_frame"][0] + a["ur_on_support_plate"][0]  # UR axis ahead of the box centre
    return a["mount_box"]["size"][0] / 2 - ur_x + gap
ROS_SHARE = Path("/opt/ros/jazzy/share")
PACKAGES = {"snookerbot_description": SRC / "snookerbot/snookerbot_description"}  # read from the source tree
UR = "ur_"
EFFECTOR_FIXED = {"linmot_mount": 10, "linmot_stator": 10}  # links fixed to tool0: capsules per link (least volume)
EFFECTOR_MOVING = ["linmot_slider", "cue"]  # carried by cue_joint; the cue link's origin is the tip
CUE_JOINT = "cue_joint"
ARM_LINKS = [
    "base_link_inertia",
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
]
# Non-adjacent pairs that can touch: (points of, segments of).
SELF_PAIRS = [
    ("effector", "base_link_inertia"),
    ("effector", "shoulder_link"),
    ("effector", "upper_arm_link"),
    ("effector", "forearm_link"),
    ("forearm_link", "base_link_inertia"),
    ("wrist_1_link", "base_link_inertia"),
    ("wrist_2_link", "base_link_inertia"),
    ("wrist_3_link", "base_link_inertia"),
    ("wrist_1_link", "shoulder_link"),
    ("wrist_2_link", "shoulder_link"),
    ("wrist_3_link", "shoulder_link"),
]


def effector(urdf, reach):
    """The cue end effector from the URDF: capsules (A, B, radius) in the tool0 frame, the TCP frame in tool0
    (4, 4) and the cue_joint stroke at impact [m].

    The TCP is the foot of the cue axis under tool0: x along the cue towards the ball, z from the flange to the
    axis. The cue-ball centre is `reach` ahead of it. Before the shot the cue is at home (cue_joint = 0); it hits
    the ball at the stroke q = reach - R - (TCP to the cue tip at home). If q is beyond the joint's upper limit, a
    longer cue is assumed (the sweep over --reach) and the cue rod is extended to the ball.
    """
    tool0, R = UR + "tool0", BallParams().R
    caps = []
    for link, k in EFFECTOR_FIXED.items():
        caps += fit_capsules(transform(urdf.chain_T(tool0, link), collision_points(urdf, link)), k)

    joint = next(j for j in urdf.joint_by_child.values() if j.get("name") == CUE_JOINT)
    Tj = urdf.chain_T(tool0, joint.find("parent").get("link")) @ origin_T(joint.find("origin"))
    a = Tj[:3, :3] @ np.array([float(v) for v in joint.find("axis").get("xyz").split()])
    tcp = Tj[:3, 3] - (Tj[:3, 3] @ a) * a
    z = tcp / np.linalg.norm(tcp)
    T_tcp = np.eye(4)
    T_tcp[:3, 0], T_tcp[:3, 1], T_tcp[:3, 2], T_tcp[:3, 3] = a, np.cross(z, a), z, tcp
    tip_home = (urdf.chain_T(tool0, "cue")[:3, 3] - tcp) @ a
    q = reach - R - tip_home
    if q < 0:
        raise ValueError(f"--reach {reach} m: the cue tip is already {tip_home + R:.3f} m from the TCP at home")
    q_max = float(joint.find("limit").get("upper"))

    pts = []
    for qq in (0.0, min(q, q_max)):  # at home and at impact
        pts += [transform(urdf.chain_T(tool0, link, qq), collision_points(urdf, link)) for link in EFFECTOR_MOVING]
    if q > q_max:  # longer cue: extend the cue rod from its tip to the ball
        r = float(urdf.links["cue"].find("collision/geometry/cylinder").get("radius"))
        rod = cylinder_points(r, q - q_max)[:, ::-1] + [(q - q_max) / 2, 0.0, 0.0]  # axis z -> x, ahead of the tip
        pts.append(transform(urdf.chain_T(tool0, "cue", q_max), rod))
    pts = np.vstack(pts)
    caps += fit_capsules(pts, max(3, math.ceil(np.ptp((pts - tcp) @ a) / 0.15)))
    return caps, T_tcp, q


# --------------------------------------------------------------------------------------------- URDF


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def origin_T(el):
    T = np.eye(4)
    if el is not None:
        T[:3, :3] = rpy_matrix(*[float(v) for v in el.get("rpy", "0 0 0").split()])
        T[:3, 3] = [float(v) for v in el.get("xyz", "0 0 0").split()]
    return T


class Urdf:
    def __init__(self, path):
        root = ET.parse(path).getroot()
        self.joint_by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        self.links = {link.get("name"): link for link in root.findall("link")}

    def path(self, root, tip):
        joints, link = [], tip
        while link != root:
            j = self.joint_by_child[link]
            joints.append(j)
            link = j.find("parent").get("link")
        return joints[::-1]

    def chain_T(self, root, tip, q=0.0):
        """Transform root -> tip; a prismatic joint on the way (the cue joint) is set to q."""
        T = np.eye(4)
        for j in self.path(root, tip):
            T = T @ origin_T(j.find("origin"))
            if j.get("type") == "prismatic":
                T[:3, 3] += T[:3, :3] @ (q * np.array([float(v) for v in j.find("axis").get("xyz").split()]))
            else:
                assert j.get("type") == "fixed", j.get("name")
        return T


def resolve(uri):
    """package://pkg/path -> a file: our own packages from the source tree, the rest from the ROS install."""
    pkg, rel = uri.removeprefix("package://").split("/", 1)
    return PACKAGES.get(pkg, ROS_SHARE / pkg) / rel


def transform(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def cylinder_points(r, h, step=0.005):
    """Points on the side of a cylinder of radius r and length h, centred, along z (URDF convention)."""
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    a, s = np.meshgrid(a, np.linspace(-h / 2, h / 2, math.ceil(h / step) + 1))
    return np.stack([r * np.cos(a).ravel(), r * np.sin(a).ravel(), s.ravel()], 1)


def collision_points(urdf, link):
    """Points on every collision element of a link, in the link frame."""
    import trimesh

    pts = []
    for col in urdf.links[link].findall("collision"):
        geo = col.find("geometry")[0]
        if geo.tag == "mesh":
            mesh = trimesh.load(resolve(geo.get("filename")))
            P = np.vstack([mesh.vertices, trimesh.sample.sample_surface_even(mesh, 1000, seed=0)[0]])
        elif geo.tag == "cylinder":
            P = cylinder_points(float(geo.get("radius")), float(geo.get("length")))
        elif geo.tag == "box":
            g = np.linspace(-0.5, 0.5, 5)
            P = np.stack(np.meshgrid(g, g, g), -1).reshape(-1, 3) * [float(v) for v in geo.get("size").split()]
        else:
            raise ValueError(f"{link}: no points for collision geometry '{geo.tag}'")
        pts.append(transform(origin_T(col.find("origin")), P))
    return np.vstack(pts)


# ----------------------------------------------------------------------------------- kinematics


def rotz(q):
    c, s, z, o = torch.cos(q), torch.sin(q), torch.zeros_like(q), torch.ones_like(q)
    return torch.stack([c, -s, z, z, s, c, z, z, z, z, o, z, z, z, z, o], -1).reshape(q.shape + (4, 4))


def dh(a, alpha, d, th):
    ct, st, z, o = torch.cos(th), torch.sin(th), torch.zeros_like(th), torch.ones_like(th)
    ca, sa = math.cos(alpha), math.sin(alpha)
    rows = [ct, -st * ca, st * sa, a * ct, st, ct * ca, -ct * sa, a * st, z, z + sa, z + ca, z + d, z, z, z, o]
    return torch.stack(rows, -1).reshape(th.shape + (4, 4))


def rinv(T):
    R, p = T[..., :3, :3], T[..., :3, 3:]
    out = torch.zeros_like(T)
    out[..., :3, :3] = R.transpose(-1, -2)
    out[..., :3, 3:] = -R.transpose(-1, -2) @ p
    out[..., 3, 3] = 1.0
    return out


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


class Arm:
    """The UR arm from the URDF: forward kinematics of every link, analytic IK on the calibrated DH lengths."""

    def __init__(self, urdf, device):
        self.root = UR + "base_link_inertia"
        self.steps, lower, upper = [], [], []
        origins = {}
        for j in urdf.path(self.root, UR + "tool0"):
            T = origin_T(j.find("origin"))
            origins[j.get("name")] = T
            moving = j.get("type") != "fixed"
            if moving:
                assert j.find("axis").get("xyz").split() == ["0", "0", "1"], j.get("name")
                lim = j.find("limit")
                cont = j.get("type") == "continuous"
                lower.append(-math.inf if cont else float(lim.get("lower")))
                upper.append(math.inf if cont else float(lim.get("upper")))
            self.steps.append(
                (j.find("child").get("link"), torch.tensor(T, dtype=torch.float32, device=device), moving)
            )
        self.lower = torch.tensor(lower, device=device)
        self.upper = torch.tensor(upper, device=device)
        o = {k.removeprefix(UR): v for k, v in origins.items()}
        self.d1 = o["shoulder_pan_joint"][2, 3]
        self.a2 = o["elbow_joint"][0, 3]
        self.a3 = o["wrist_1_joint"][0, 3]
        self.d4 = o["wrist_1_joint"][2, 3]
        self.d5 = -o["wrist_2_joint"][1, 3]
        self.d6 = o["wrist_3_joint"][1, 3]
        self.reach = math.hypot(abs(self.a2) + abs(self.a3), self.d4) + self.d5  # shoulder to wrist 3, at most
        self.device = device

    def fk(self, q):
        """q (M, 6) -> {link: (M, 4, 4)} in the base_link_inertia frame."""
        T = torch.eye(4, device=q.device).expand(q.shape[0], 4, 4)
        frames, k = {self.root: T}, 0
        for child, To, moving in self.steps:
            T = T @ To
            if moving:
                T = T @ rotz(q[:, k])
                k += 1
            frames[child] = T
        return frames

    def fk_dh(self, q):
        T = dh(0.0, math.pi / 2, self.d1, q[..., 0])
        T = T @ dh(self.a2, 0.0, 0.0, q[..., 1]) @ dh(self.a3, 0.0, 0.0, q[..., 2])
        T = T @ dh(0.0, math.pi / 2, self.d4, q[..., 3]) @ dh(0.0, -math.pi / 2, self.d5, q[..., 4])
        return T @ dh(0.0, 0.0, self.d6, q[..., 5])

    def ik(self, T):
        """Tool0 poses (M, 4, 4) in the DH base frame -> joint angles (M, 8, 6) and validity (M, 8)."""
        d1, a2, a3, d4, d5, d6 = self.d1, self.a2, self.a3, self.d4, self.d5, self.d6
        R, p = T[:, :3, :3], T[:, :3, 3]
        p05 = p - d6 * R[:, :, 2]
        rxy = torch.hypot(p05[:, 0], p05[:, 1])
        ok1 = rxy > d4
        phi = torch.acos(torch.clamp(d4 / rxy, -1.0, 1.0))
        psi = torch.atan2(p05[:, 1], p05[:, 0])
        th1 = torch.stack([psi + phi, psi - phi], 1) + math.pi / 2  # (M, 2)
        s1, c1 = torch.sin(th1), torch.cos(th1)
        arg5 = (p[:, 0:1] * s1 - p[:, 1:2] * c1 - d4) / d6
        ok5 = arg5.abs() <= 1.0
        a5 = torch.acos(torch.clamp(arg5, -1.0, 1.0))
        th5 = torch.stack([a5, -a5], 2)  # (M, 2, 2)
        s5 = torch.sin(th5)
        s5 = torch.where(s5.abs() < 1e-6, torch.full_like(s5, 1e-6), s5)
        num = (-R[:, 0, 1:2] * s1 + R[:, 1, 1:2] * c1)[..., None]
        den = (R[:, 0, 0:1] * s1 - R[:, 1, 0:1] * c1)[..., None]
        th6 = torch.atan2(num / s5, den / s5)  # (M, 2, 2)
        T01 = dh(0.0, math.pi / 2, d1, th1)[:, :, None]
        T45 = dh(0.0, -math.pi / 2, d5, th5)
        T56 = dh(0.0, 0.0, d6, th6)
        T14 = rinv(T01) @ T[:, None, None] @ rinv(T56) @ rinv(T45)  # (M, 2, 2, 4, 4)
        # Joints 2 and 3 form a planar 2R arm in the x-y plane of frame 1.
        px, py = T14[..., 0, 3], T14[..., 1, 3]
        arg3 = (px**2 + py**2 - a2**2 - a3**2) / (2 * a2 * a3)
        ok3 = arg3.abs() <= 1.0
        a3_ = torch.acos(torch.clamp(arg3, -1.0, 1.0))
        th3 = torch.stack([a3_, -a3_], -1)  # (M, 2, 2, 2)
        th2 = torch.atan2(py, px)[..., None] - torch.atan2(a3 * torch.sin(th3), a2 + a3 * torch.cos(th3))
        T13 = dh(a2, 0.0, 0.0, th2) @ dh(a3, 0.0, 0.0, th3)
        T34 = rinv(T13) @ T14[..., None, :, :]
        th4 = torch.atan2(T34[..., 1, 0], T34[..., 0, 0])
        shape = th3.shape
        q = torch.stack(
            [
                th1[:, :, None, None].expand(shape),
                th2,
                th3,
                th4,
                th5[..., None].expand(shape),
                th6[..., None].expand(shape),
            ],
            -1,
        )
        ok = ok1[:, None, None, None] & ok5[:, :, None, None] & ok3[..., None].expand(shape)
        q = wrap(q).reshape(-1, 8, 6)
        ok = ok.reshape(-1, 8) & ((q >= self.lower) & (q <= self.upper)).all(-1)
        return q, ok


# ------------------------------------------------------------------------------------ collision


def seg_dist(P, A, B):
    """Distance from points P (..., 3) to segments AB (..., 3), broadcast."""
    AB = B - A
    t = torch.clamp(((P - A) * AB).sum(-1) / (AB * AB).sum(-1).clamp_min(1e-12), 0.0, 1.0)
    return torch.linalg.norm(P - A - t[..., None] * AB, dim=-1)


def fit_capsules(pts, k):
    """Split a point cloud into k slabs along its main axis and enclose each slab in a capsule."""
    c = pts.mean(0)
    a = np.linalg.svd(pts - c, full_matrices=False)[2][0]
    t = (pts - c) @ a
    edges = np.linspace(t.min(), t.max(), k + 1)
    caps = []
    for i in range(k):
        P = pts[(t >= edges[i] - 1e-9) & (t <= edges[i + 1] + 1e-9)]
        cs = P.mean(0)
        axis = np.linalg.svd(P - cs, full_matrices=False)[2][0]  # the slab's own axis (a joint housing turns it)
        ts = (P - cs) @ axis
        best = None
        for f in np.linspace(0.0, 0.5, 11):  # pull both ends in, keep the smallest enclosing capsule
            A, B = cs + (ts.min() + f * np.ptp(ts)) * axis, cs + (ts.max() - f * np.ptp(ts)) * axis
            r = seg_dist(torch.tensor(P), torch.tensor(A), torch.tensor(B)).max().item()
            vol = np.pi * r**2 * np.linalg.norm(B - A) + 4 / 3 * np.pi * r**3
            if best is None or vol < best[0]:
                best = (vol, (A, B, r))
        caps.append(best[1])
    return caps


def link_capsules(urdf, link):
    import trimesh

    col = urdf.links[link].find("collision")
    To = origin_T(col.find("origin"))
    mesh = trimesh.load(resolve(col.find("geometry/mesh").get("filename")))
    pts = np.vstack([mesh.vertices, trimesh.sample.sample_surface_even(mesh, 4000, seed=0)[0]])
    pts = pts @ To[:3, :3].T + To[:3, 3]
    return fit_capsules(pts, 3)


class Body:
    """Capsules of one link as sample points along their axes (for point tests) and as segments."""

    def __init__(self, caps, device, spacing=0.02, margin=0.0):
        pts, rad = [], []
        for A, B, r in caps:
            A, B = np.asarray(A, float), np.asarray(B, float)
            # Spheres of r + margin at the samples: midway between two, an edge can pass within
            # sqrt((r + m)^2 - (s/2)^2) of the axis; keep that shortfall below SAGITTA.
            step = min(spacing, 2 * math.sqrt(2 * (r + margin) * SAGITTA))
            n = max(2, math.ceil(np.linalg.norm(B - A) / step) + 1)
            pts.append(A + np.linspace(0, 1, n)[:, None] * (B - A))
            rad.append(np.full(n, r))
        self.pts = torch.tensor(np.vstack(pts), dtype=torch.float32, device=device)
        self.rad = torch.tensor(np.concatenate(rad), dtype=torch.float32, device=device)
        self.A = torch.tensor(np.array([c[0] for c in caps]), dtype=torch.float32, device=device)
        self.B = torch.tensor(np.array([c[1] for c in caps]), dtype=torch.float32, device=device)
        self.segr = torch.tensor([c[2] for c in caps], dtype=torch.float32, device=device)


def apply(T, P):
    """T (M, 4, 4), P (N, 3) -> (M, N, 3)."""
    return torch.einsum("mij,nj->mni", T[:, :3, :3], P) + T[:, None, :3, 3]


# ----------------------------------------------------------------------------------------- setup


class Scene:
    def __init__(self, urdf_path, clearance, reach, margin, device):
        urdf = Urdf(urdf_path)
        self.arm = Arm(urdf, device)
        self.device, self.margin = device, margin
        self.bodies = {name: Body(link_capsules(urdf, UR + name), device, margin=margin) for name in ARM_LINKS}
        caps, T_tcp, self.stroke = effector(urdf, reach)
        self.bodies["effector"] = Body(caps, device, margin=margin)
        self.reach, self.flange_offset = reach, float(np.linalg.norm(T_tcp[:3, 3]))
        self.T_tcp_tool0 = torch.tensor(np.linalg.inv(T_tcp), dtype=torch.float32, device=device)

        col = yaml.safe_load(TABLE_COLLISION.read_text())["primitives"]
        boxes = [p for p in col if p["type"] == "box"]
        self.box_c = torch.tensor([b["xyz"] for b in boxes], dtype=torch.float32, device=device)
        self.box_h = torch.tensor([b["size"] for b in boxes], dtype=torch.float32, device=device) / 2
        body = next(b for b in boxes if b["name"] == "body")
        self.outer = (body["size"][0] / 2, body["size"][1] / 2)  # outer edge of the rails
        floor = min(p["xyz"][2] - p["length"] / 2 for p in col if p["type"] == "cylinder")
        base_above_floor = urdf.chain_T("base_footprint", self.arm.root)[2, 3]
        self.z_base = floor + base_above_floor  # UR3 base plane in the table frame (bed at z = 0)
        self.base_above_floor = base_above_floor

        # FK_urdf(q) = T_off @ FK_dh(q): put the DH base frame on the base position, world-aligned.
        q = (torch.rand(4096, 6, device=device) * 2 - 1) * math.pi
        T_off = self.arm.fk(q)[UR + "tool0"] @ rinv(self.arm.fk_dh(q))
        self.T_off_inv = rinv(T_off[0])
        self.dh_urdf_err = (T_off[:, :3, 3] - T_off[:1, :3, 3]).norm(dim=-1).max().item()
        # The robot may stand anywhere outside the table, no closer than `clearance`. A long cue can put the
        # tool point where the robot would stand, so search rings out to the cue reach plus the arm's reach
        # plus 0.25 m.
        rings = int((reach + self.arm.reach + 0.25) / 0.1) + 1
        self.bases = torch.cat([self.base_ring(clearance + 0.1 * k, 0.02 if k == 0 else 0.04) for k in range(rings)])
        self.max_err = 0.0  # largest URDF FK vs IK target distance seen

    def base_ring(self, clearance, step):
        """UR base axis positions at `clearance` from the table's outer edge, all the way round."""
        X, Y = self.outer
        pts = []
        for s in (1, -1):
            n = int(2 * Y / step)
            pts.append(np.stack([np.full(n, s * (X + clearance)), np.linspace(-Y, Y, n)], 1))  # long sides
            n = int(2 * X / step)
            pts.append(np.stack([np.linspace(-X, X, n), np.full(n, s * (Y + clearance))], 1))  # ends
        a = np.linspace(0, np.pi / 2, max(2, int(np.pi / 2 * clearance / step)))
        for sx, sy in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:  # round the corners
            pts.append(np.stack([sx * (X + clearance * np.cos(a)), sy * (Y + clearance * np.sin(a))], 1))
        xy = np.unique(np.round(np.vstack(pts), 4), axis=0)
        return torch.tensor(xy, dtype=torch.float32, device=self.device)

    # ------------------------------------------------------------------------------- poses

    def tool_poses(self, ball, phi, th, psi):
        """Tool0 poses (P, 4, 4) in the table frame for cue-ball xy, shot direction, elevation and roll."""
        cphi, sphi, cth, sth = torch.cos(phi), torch.sin(phi), math.cos(th), math.sin(th)
        cpsi, spsi = math.cos(psi), math.sin(psi)
        z0 = torch.zeros_like(phi)
        d = torch.stack([cth * cphi, cth * sphi, z0 - sth], -1)  # cue travel, down towards the ball
        up = torch.stack([sth * cphi, sth * sphi, z0 + cth], -1)
        side = torch.stack([-sphi, cphi, z0], -1)
        w = cpsi * up + spsi * side  # from the cue axis towards the flange
        z = -w
        y = torch.linalg.cross(z, d)
        centre = torch.cat([ball, torch.full_like(ball[:, :1], BallParams().R)], -1)
        T = torch.zeros(phi.shape[0], 4, 4, device=self.device)  # the TCP
        T[:, :3, 0], T[:, :3, 1], T[:, :3, 2] = d, y, z
        T[:, :3, 3] = centre - self.reach * d
        T[:, 3, 3] = 1.0
        return T @ self.T_tcp_tool0

    # --------------------------------------------------------------------------- collision

    def collision_free(self, frames):
        m = self.margin
        bad = None
        world = {}
        for name, body in self.bodies.items():
            link = UR + ("tool0" if name == "effector" else name)
            P = apply(frames[link], body.pts)
            world[name] = (P, frames[link])
            if name == "base_link_inertia":
                continue
            q = (P[:, :, None, :] - self.box_c).abs() - self.box_h  # (M, n, nb, 3)
            sd = q.clamp_min(0).norm(dim=-1) + q.amax(-1).clamp_max(0)
            hit = (sd < body.rad[:, None] + m).any(-1).any(-1)
            # Below the UR base plane is the robot's own body (MiR, frame), which stands outside the table;
            # over the table the bed and rails are the boxes above.
            outside = (P[..., 0].abs() > self.outer[0]) | (P[..., 1].abs() > self.outer[1])
            hit |= ((P[..., 2] - body.rad < self.z_base + m) & outside).any(-1)
            bad = hit if bad is None else bad | hit
        for a, b in SELF_PAIRS:
            P = world[a][0]
            Tb = world[b][1]
            A = apply(Tb, self.bodies[b].A)
            B = apply(Tb, self.bodies[b].B)
            dist = seg_dist(P[:, :, None], A[:, None], B[:, None])  # (M, n, ns)
            bad |= (dist < self.bodies[a].rad[:, None] + self.bodies[b].segr).any(-1).any(-1)
        return ~bad

    def feasible(self, T, max_pairs=150_000, max_points=20_000_000):
        """Tool0 poses (P, 4, 4) in the table frame -> (P,) bool: some base and IK branch works."""
        arm = self.arm
        # configurations per collision check, so that configurations x sample points stays below max_points
        max_cfg = max(1, max_points // max(len(b.pts) for b in self.bodies.values()))
        out = torch.zeros(T.shape[0], dtype=torch.bool, device=self.device)
        p05 = T[:, :3, 3] - arm.d6 * T[:, :3, 2]
        shoulder = torch.cat([self.bases, torch.full_like(self.bases[:, :1], self.z_base + arm.d1)], -1)
        reach05 = arm.reach + 0.01
        pairs, blk = [], max(1, 20_000_000 // len(self.bases))  # pair each pose with the bases its wrist can reach
        for s in range(0, T.shape[0], blk):
            dist = torch.cdist(p05[s : s + blk], shoulder)
            hdist = torch.cdist(p05[s : s + blk, :2], self.bases)
            i, j = torch.nonzero((dist <= reach05) & (hdist >= arm.d4 - 0.01), as_tuple=True)
            pairs.append((i + s, j))
        pose_i, base_i = torch.cat([p[0] for p in pairs]), torch.cat([p[1] for p in pairs])
        for s in range(0, pose_i.numel(), max_pairs):
            pi, bi = pose_i[s : s + max_pairs], base_i[s : s + max_pairs]
            keep = ~out[pi]  # skip poses already solved
            pi, bi = pi[keep], bi[keep]
            if pi.numel() == 0:
                continue
            Tb = T[pi].clone()
            Tb[:, :2, 3] -= self.bases[bi]
            Tb[:, 2, 3] -= self.z_base
            q, ok = arm.ik(Tb)
            ci, bri = torch.nonzero(ok, as_tuple=True)
            for c in range(0, ci.numel(), max_cfg):
                cc, bb = ci[c : c + max_cfg], bri[c : c + max_cfg]
                qq = q[cc, bb]
                B = torch.eye(4, device=self.device).repeat(cc.numel(), 1, 1)
                B[:, :2, 3] = self.bases[bi[cc]]
                B[:, 2, 3] = self.z_base
                B = B @ self.T_off_inv
                frames = {k: B @ v for k, v in arm.fk(qq).items()}
                err = (frames[UR + "tool0"][:, :3, 3] - T[pi[cc], :3, 3]).norm(dim=-1)
                good = self.collision_free(frames) & (err < 0.02)
                self.max_err = max(self.max_err, err.max().item())
                out[pi[cc][good]] = True
        return out


# ------------------------------------------------------------------------------------------ sweep


def ball_grid(spacing):
    spec, R = TableSpec(), BallParams().R
    xs = np.arange(0.0, spec.width / 2 - R + 1e-9, spacing)
    ys = np.arange(0.0, spec.length / 2 - R + 1e-9, spacing)
    return xs, ys


def sweep(scene, xs, ys, phis, elevs, rolls, done=None, chunk=20000):
    """min_elev (nx, ny, nphi) in degrees, inf where no elevation works, -1 where `done` (skipped)."""
    dev = scene.device
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    balls = torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1), dtype=torch.float32, device=dev)
    phi_t = torch.tensor(phis, dtype=torch.float32, device=dev)
    nb, nphi = balls.shape[0], phi_t.numel()
    min_elev = torch.full((nb * nphi,), math.inf, device=dev)
    if done is not None:
        min_elev[torch.as_tensor(done.ravel(), device=dev)] = -1.0
    for th in elevs:
        for psi in rolls:
            todo = torch.nonzero(torch.isinf(min_elev)).squeeze(1)
            for s in range(0, todo.numel(), chunk):
                idx = todo[s : s + chunk]
                T = scene.tool_poses(balls[idx // nphi], phi_t[idx % nphi], math.radians(th), math.radians(psi))
                ok = scene.feasible(T)
                min_elev[idx[ok]] = th
            print(
                f"  elev {th:4.1f} roll {psi:+5.0f}: {torch.isfinite(min_elev).float().mean().item():6.1%} solved",
                flush=True,
            )
    return min_elev.reshape(len(xs), len(ys), nphi).cpu().numpy()


def self_test(arm):
    """IK must reproduce random poses from the DH model."""
    q = (torch.rand(20000, 6, device=arm.device) * 2 - 1) * math.pi
    T = arm.fk_dh(q)
    qs, ok = arm.ik(T)
    Ts = arm.fk_dh(qs)
    err = (Ts[..., :3, 3] - T[:, None, :3, 3]).norm(dim=-1) + (Ts[..., :3, :3] - T[:, None, :3, :3]).flatten(-2).norm(
        dim=-1
    )
    err = torch.where(ok, err, torch.full_like(err, math.inf)).amin(1)
    bad = (err > 1e-3).float().mean().item()
    print(f"IK self-test: median error {err.median().item():.2e}, {bad:.3%} of poses not recovered")
    assert bad < 1e-3, "analytic IK does not reproduce DH poses"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdf", help="expanded snookerbot.urdf.xacro")
    ap.add_argument("--out", help="npz with the results (required unless --plot or --coverage)")
    ap.add_argument(
        "--clearance",
        type=float,
        nargs="+",
        default=None,
        help="UR base axis to the table's outer edge [m] (default: the mount box's front + 5 mm, from assembly.yaml)",
    )
    ap.add_argument(
        "--reach",
        type=float,
        nargs="+",
        default=[0.35],
        help="TCP to cue-ball centre along the cue [m]; sets the stroke at impact, beyond the stroke the cue is "
        "assumed longer",
    )
    ap.add_argument("--margin", type=float, default=0.005, help="clearance to the table [m]")
    ap.add_argument("--grid", type=float, default=0.02, help="cue-ball grid spacing [m]")
    ap.add_argument("--directions", type=int, default=72)
    ap.add_argument(
        "--elev",
        type=float,
        nargs="+",
        default=[10, 15, 20, 25, 30],
        help="cue elevations tried [deg]",
    )
    ap.add_argument(
        "--rolls",
        type=float,
        nargs="+",
        default=[0, -45, 45, -90, 90],
        help="flange position about the cue axis [deg], 0 = above",
    )
    ap.add_argument("--plot", help="npz to plot instead of computing (its first map is the top panel)")
    ap.add_argument(
        "--sweep",
        help="npz with several --reach values at the same --clearance: adds maps for longer cues chosen per shot",
    )
    ap.add_argument("--mount", help="npz with another --clearance: its coverage goes into the footnote")
    ap.add_argument("--max-elev", type=float, default=30.0, help="highest cue elevation that counts as playable [deg]")
    ap.add_argument("--png")
    ap.add_argument(
        "--cumulative",
        action="store_true",
        help="each --reach skips the shots a shorter one already plays (stored as -1): maps of the cue length "
        "chosen per shot, much faster",
    )
    ap.add_argument("--arm", default="UR3", help="arm name in the figure (the kinematics come from --urdf)")
    ap.add_argument("--coverage", nargs="+", help="sweep npz files to chart: share of shots vs the longest cue")
    args = ap.parse_args()
    if args.coverage:
        coverage(args.coverage, args.png, args.max_elev)
        return
    if args.plot:
        plot(args.plot, args.png, args.sweep, args.mount, args.max_elev)
        return
    if not args.out:
        ap.error("--out is required to compute a map (the sweep takes long; its results would be lost)")
    if args.clearance is None:
        args.clearance = [round(default_clearance(), 4)]
        print(f"clearance {args.clearance[0]:.3f} m (mount box front from assembly.yaml + 5 mm)")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xs, ys = ball_grid(args.grid)
    phis = np.arange(args.directions) * 2 * np.pi / args.directions
    results = {}
    for clearance in args.clearance:
        done = None
        for reach in sorted(args.reach) if args.cumulative else args.reach:
            scene = Scene(args.urdf, clearance, reach, args.margin, dev)
            if not results:
                self_test(scene.arm)
                print(
                    f"UR base {scene.base_above_floor:.3f} m above the floor = {scene.z_base:+.3f} m from the bed; "
                    f"DH vs URDF base offset varies by {scene.dh_urdf_err * 1e3:.2f} mm; "
                    f"cue axis {scene.flange_offset * 1e3:.1f} mm from the flange"
                )
                for name, b in scene.bodies.items():
                    print(f"  {name:18s} radii {np.round(b.segr.cpu().numpy(), 3)}")
            print(
                f"clearance {clearance:.3f} m, reach {reach:.2f} m: {len(scene.bases)} base positions, "
                f"cue hits at stroke {scene.stroke:.3f} m"
            )
            t0 = time.time()
            me = sweep(scene, xs, ys, phis, args.elev, args.rolls, done)
            if args.cumulative:
                done = np.isfinite(me)
            print(f"  done in {time.time() - t0:.0f} s; URDF FK vs IK target at most {scene.max_err * 1e3:.2f} mm")
            results[f"c{clearance:.3f}_r{reach:.2f}"] = me
    np.savez(
        args.out,
        xs=xs,
        ys=ys,
        phis=phis,
        flange_offset=scene.flange_offset,
        margin=args.margin,
        rolls=np.array(args.rolls),
        elevs=np.array(args.elev),
        base_height=scene.base_above_floor,
        arm=args.arm,
        **results,
    )
    print(f"saved {args.out}")


def plot(npz, png, sweep_npz=None, mount_npz=None, max_elev=30.0):
    """Top views of the table: the share of shot directions the arm can play from each cue-ball position."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Circle, Patch, Rectangle, Wedge
    from matplotlib.ticker import PercentFormatter

    ink, ink2, muted, surface, rail = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#d9d6cf"
    cmap = LinearSegmentedColormap.from_list("share", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    spec, geo = TableSpec(), build_geometry()
    body = next(p for p in yaml.safe_load(TABLE_COLLISION.read_text())["primitives"] if p["name"] == "body")
    X, Y = body["size"][0] / 2, body["size"][1] / 2

    def load(path):
        """{(clearance, reach): playable (nx, ny, nphi)} and the npz."""
        d = np.load(path)
        return {tuple(map(float, k[1:].split("_r"))): d[k] <= max_elev for k in d.files if k.startswith("c")}, d

    def mirror(xs, ys, F):
        """A quadrant map (x, y >= 0) on the whole table."""
        F = np.concatenate([F[:0:-1], F], 0)
        F = np.concatenate([F[:, :0:-1], F], 1)
        return np.concatenate([-xs[:0:-1], xs]), np.concatenate([-ys[:0:-1], ys]), F

    def uv(x, y):  # plot coordinates: baulk on the left, the yellow side (x > 0) at the bottom
        return y, -x

    def table(ax, clearance):
        ax.add_patch(Rectangle((-Y, -X), 2 * Y, 2 * X, fc=rail, ec=ink2, lw=0.8, zorder=0))
        ax.add_patch(Rectangle((-spec.length / 2, -spec.width / 2), spec.length, spec.width, fc=surface, zorder=0))
        for p0, p1 in zip(geo.line_p0, geo.line_p1, strict=True):
            ax.plot(*zip(uv(*p0), uv(*p1), strict=True), color=ink2, lw=0.9, zorder=4)
        for c, r, d, cos_half in zip(geo.arc_c, geo.arc_r, geo.arc_dir, geo.arc_cos_half, strict=True):
            a = np.arctan2(d[1], d[0]) + np.linspace(-1, 1, 30) * np.arccos(cos_half)
            ax.plot(*uv(c[0] + r * np.cos(a), c[1] + r * np.sin(a)), color=ink2, lw=0.9, zorder=4)
        for c, r in zip(geo.pocket_c, geo.pocket_r, strict=True):
            ax.add_patch(Circle(uv(*c), r, fc=surface, ec=ink2, lw=0.8, zorder=4))
        baulk = -spec.length / 2 + spec.baulk_distance
        a = np.linspace(-np.pi / 2, np.pi / 2, 60)
        ax.plot([baulk, baulk], [-spec.width / 2, spec.width / 2], color=ink2, lw=0.6, zorder=4)
        ax.plot(baulk - spec.d_radius * np.cos(a), spec.d_radius * np.sin(a), color=ink2, lw=0.6, zorder=4)
        for p in spec.spots().values():
            ax.plot(*uv(*p), "o", ms=3.5, mfc=surface, mec=ink, mew=0.8, zorder=6)
        ring = []  # closest the UR3 base axis gets: the rail outline grown by the clearance
        for k, (cu, cv) in enumerate([(Y, -X), (Y, X), (-Y, X), (-Y, -X)]):
            a = np.linspace(k * np.pi / 2 - np.pi / 2, k * np.pi / 2, 20)
            ring.append(np.stack([cu + clearance * np.cos(a), cv + clearance * np.sin(a)], 1))
        ring = np.vstack(ring + [ring[0][:1]])
        ax.plot(ring[:, 0], ring[:, 1], ls=(0, (4, 3)), color=ink2, lw=0.9, zorder=4)
        ax.set(xlim=(-Y - 0.3, Y + 0.3), ylim=(-X - 0.2, X + 0.2), aspect="equal")
        ax.set_axis_off()

    def glyph(ax, name, x, y, row, phis, radius=0.11):
        """Dark wedges: the shot directions that work from a cue ball at (x, y)."""
        u0, v0 = uv(x, y)
        ax.add_patch(Circle((u0, v0), radius, fc=surface, ec=ink2, lw=0.6, zorder=7))
        step = 2 * np.pi / len(phis)
        for phi in phis:
            q = np.pi - phi if x < 0 else phi  # the same direction in the computed quadrant
            q = -q if y < 0 else q
            if row[int(np.round(np.mod(q, 2 * np.pi) / step)) % len(phis)]:
                a = np.degrees(phi) - 90  # table direction -> plot angle
                ax.add_patch(Wedge((u0, v0), radius * 0.92, a - 180 / len(phis), a + 180 / len(phis), fc=ink, zorder=8))
        ax.plot(u0, v0, "o", ms=2.5, mfc=surface, mec=ink, mew=0.6, zorder=9)
        ax.text(
            u0 + radius + 0.02,
            v0,
            name,
            ha="left",
            va="center",
            fontsize=8.5,
            color=ink,
            zorder=9,
            bbox=dict(boxstyle="round,pad=0.15", fc=surface, ec="none", alpha=0.85),
        )

    def share_map(ax, d, ok, clearance, title, size):
        xf, yf, F = mirror(d["xs"], d["ys"], ok.mean(-1))
        table(ax, clearance)
        pm = ax.pcolormesh(
            yf, -xf, np.ma.masked_where(F <= 0, F), cmap=cmap, vmin=0, vmax=1, shading="nearest", zorder=1
        )
        ax.contourf(yf, -xf, (F <= 0).astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"], zorder=2)
        ax.contour(yf, -xf, F, levels=[0.999], colors=[ink], linewidths=1.6, zorder=3)
        ax.set_title(title, loc="left", fontsize=size, color=ink, pad=8 + 1.6 * size)
        ax.text(
            0,
            1.005,
            f"Every direction on {(F >= 0.999).mean():.0%} of the playing area, none on {(F <= 0).mean():.0%}; "
            f"{F.mean():.0%} of all shots.",
            transform=ax.transAxes,
            fontsize=size - 3,
            color=ink2,
            va="bottom",
        )
        return pm

    maps, d = load(npz)
    arm = str(d["arm"]) if "arm" in d.files else "UR3"
    (clearance, reach), ok = next(iter(maps.items()))
    fig = plt.figure(figsize=(11, 10.4 if sweep_npz else 7.0), facecolor=surface)
    gs = fig.add_gridspec(
        2 if sweep_npz else 1,
        3,
        width_ratios=[1, 1, 0.05],
        height_ratios=[1.9, 1] if sweep_npz else [1],
        hspace=0.3,
        wspace=0.06,
        left=0.02,
        right=0.93,
        top=0.93 if sweep_npz else 0.89,
        bottom=0.1 if sweep_npz else 0.16,
    )
    ax = fig.add_subplot(gs[0, :2])
    pm = share_map(
        ax,
        d,
        ok,
        clearance,
        f"Where the {arm} can play the cue ball (cue sticks out {reach:.2f} m in front of the grip)",
        13,
    )
    for name, p in spec.spots().items():
        glyph(ax, name, *p, ok[np.argmin(abs(d["xs"] - abs(p[0]))), np.argmin(abs(d["ys"] - abs(p[1])))], d["phis"])
    ax.text(-Y - clearance - 0.04, 0, "baulk end", rotation=90, ha="right", va="center", fontsize=8.5, color=muted)
    ax.text(Y + clearance + 0.04, 0, "top end", rotation=-90, ha="left", va="center", fontsize=8.5, color=muted)
    handles = [
        Patch(fc=surface, ec=ink2, hatch="////", lw=0.6, label="no direction playable"),
        plt.Line2D([], [], color=ink, lw=1.6, label="every direction playable"),
        plt.Line2D(
            [],
            [],
            color=ink2,
            lw=0.9,
            ls=(0, (4, 3)),
            label=f"closest the {arm} base axis gets ({clearance:.3g} m from the rail)",
        ),
        Patch(fc=surface, ec=ink2, lw=0.6, label="glyph: directions that work from that spot (dark)"),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0, 0.02),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        labelcolor=ink2,
    )
    cb = fig.colorbar(pm, cax=fig.add_subplot(gs[0, 2]))
    elev = d["elevs"] if "elevs" in d.files else np.array([10.0])
    cb.set_label(f"share of the 360° of shot directions (cue elevation {elev.min():g}–{max_elev:g}°)", color=ink2, fontsize=9)
    cb.ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    cb.ax.tick_params(labelsize=8, colors=ink2)
    cb.outline.set_visible(False)

    if sweep_npz:  # longer cues, chosen per shot like a player adding an extension
        smaps, ds = load(sweep_npz)
        reaches = sorted(r for c, r in smaps if c == clearance)
        unions = {top: np.any([smaps[clearance, r] for r in reaches if r <= top], axis=0) for top in reaches}
        # left: the shortest cue with which every ball position has some direction; right: the longest computed
        first = next((top for top in reaches if unions[top].any(-1).all()), reaches[len(reaches) // 2])
        for col, top in enumerate([first, reaches[-1]]):
            share_map(
                fig.add_subplot(gs[1, col]),
                ds,
                unions[top],
                clearance,
                f"Cue sticks out {reaches[0]:.2f}–{top:.2f} m, length chosen per shot",
                10.5,
            )

    def resolution(d):
        return f"{len(d['phis'])} directions, {1000 * (d['xs'][1] - d['xs'][0]):.0f} mm grid"

    note = (
        "Grip: where the arm holds the cue (tool centre point); 'sticks out' is the distance from there to the cue-ball "
        "centre. "
        f"{arm} kinematics and base height ({float(d['base_height']):.3f} m above the floor) from snookerbot.urdf.xacro; table from snooker_physics "
        "TableSpec and collision.yaml; cue end effector (printed mount, LinMot, 12 cm cue; no cue camera) from "
        "cue_end_effector.xacro, mount on the flange estimated from its CAD. "
        f"A direction counts if some {arm} base position outside the dashed line, cue elevation and roll of the effector about the cue give "
        f"a pose that hits neither the table nor the robot. Top: {resolution(d)}"
        + (f"; bottom: {resolution(ds)}." if sweep_npz else ".")
    )
    if mount_npz:
        mmaps, dm = load(mount_npz)
        (c2, _), ok2 = next(iter(mmaps.items()))
        _, _, F2 = mirror(dm["xs"], dm["ys"], ok2.mean(-1))
        note += (
            f" With the {arm} base axis {c2:.3g} m from the rail: every direction on "
            f"{(F2 >= 0.999).mean():.0%}, none on {(F2 <= 0).mean():.0%}, {F2.mean():.0%} of all shots."
        )
    fig.text(0.02, 0.012, note, fontsize=7.5, color=muted, wrap=True, va="bottom")
    fig.savefig(png, dpi=150, facecolor=surface)
    print(f"saved {png}")


def coverage(npzs, png, max_elev=30.0):
    """Share of all shots playable against the longest cue allowed (length chosen per shot), one line per
    sweep npz (several --reach values at one --clearance)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink, ink2, muted, surface, grid = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e4e2dd"
    colours = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed order: first npz blue, second orange
    fig, ax = plt.subplots(figsize=(8.2, 4.8), facecolor=surface)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.84, bottom=0.2)
    ax.set_facecolor(surface)
    lowest = 1.0
    for k, path in enumerate(npzs):
        d = np.load(path)
        arm = str(d["arm"]) if "arm" in d.files else "UR3"
        runs = sorted((tuple(map(float, key[1:].split("_r"))), d[key]) for key in d.files if key.startswith("c"))
        clearance = runs[0][0][0]
        L = np.array([r for (_, r), _ in runs])
        # union over shorter cues; a --cumulative sweep stores shots a shorter cue plays as -1, which counts too
        ok = np.logical_or.accumulate(np.array([m <= max_elev for _, m in runs]), 0)
        w = np.where(d["xs"] > 0, 2.0, 1.0)[:, None] * np.where(d["ys"] > 0, 2.0, 1.0)  # the mirrored whole table
        share = (ok.mean(-1) * w).sum((1, 2)) / w.sum()
        print(f"{arm}: " + ", ".join(f"{r:.2f} m {s:.1%}" for r, s in zip(L, share, strict=True)))
        lowest = min(lowest, share.min())
        ax.plot(L, share, "-o", color=colours[k], lw=2.4, ms=8, mec=surface, mew=1.5, zorder=3)
        ax.text(L[-1] + 0.05, share[-1], f"{arm}  {share[-1]:.1%}", va="center", fontsize=11, color=ink)
        for x, s in zip(L, share, strict=True):
            if abs(x - 0.8) < 1e-6:
                ax.annotate(
                    f"{s:.1%} at 0.80 m",
                    (x, s),
                    (x + 0.05, s - 0.07),
                    fontsize=10,
                    color=ink2,
                    arrowprops=dict(arrowstyle="-", color=muted, lw=0.8),
                )
    ax.set(xlim=(0.3, L.max() + 0.35), ylim=(np.floor(lowest * 10) / 10 - 0.1, 1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(muted)
    ax.tick_params(colors=ink2, labelsize=10)
    ax.set_xlabel("longest cue allowed: how far it sticks out in front of the grip [m]", color=ink2, fontsize=11)
    ax.set_ylabel("share of all shots playable", color=ink2, fontsize=11)
    fig.text(0.02, 0.95, "Shots playable with a longer cue", fontsize=15, color=ink, va="top")
    fig.text(
        0.02,
        0.885,
        f"Each shot uses the shortest length that works (like adding an extension). Today's cue sticks out "
        f"{L.min():.2f} m.",
        fontsize=10.5,
        color=ink2,
        va="top",
    )
    spec, R = TableSpec(), BallParams().R
    gaps = [1000 * (spec.width / 2 - R - d["xs"][-1]), 1000 * (spec.length / 2 - R - d["ys"][-1])]
    fig.text(
        0.02,
        0.015,
        f"Same mount, front-first approach (arm base {clearance:.3g} m from the rail), cue tilt "
        f"{d['elevs'].min():.0f}–{max_elev:.0f}°, cue end effector from cue_end_effector.xacro. Cue-ball positions "
        f"every {1000 * (d['xs'][1] - d['xs'][0]):.0f} mm, {len(d['phis'])} directions; balls within "
        f"{min(gaps):.0f}–{max(gaps):.0f} mm of a cushion not sampled.",
        fontsize=8,
        color=muted,
        wrap=True,
        va="bottom",
    )
    fig.savefig(png, dpi=150, facecolor=surface)
    print(f"saved {png}")


if __name__ == "__main__":
    main()
