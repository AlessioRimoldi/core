"""The table's collision primitives (snooker_table_description/config/collision.yaml) in Newton scenes.

They are fitted around the legacy 3D model of the table by tools/fit_table_collision.py and given
in the table frame of table.py (bed surface at z = 0). The ball simulator does not use them: it has
its own exact cushion and pocket geometry. They are for the robot: static obstacles to collide with.
"""

from pathlib import Path

import newton
import warp as wp
import yaml

TABLE_COLLISION = Path(__file__).resolve().parents[2] / "snooker_table_description/config/collision.yaml"


def load_table_collision(path: Path = TABLE_COLLISION) -> list[dict]:
    """The primitives: dicts with name, type (box or cylinder), xyz, and size or radius and length."""
    return yaml.safe_load(Path(path).read_text())["primitives"]


def add_table_colliders(builder: newton.ModelBuilder, path: Path = TABLE_COLLISION, visible: bool = False) -> list[int]:
    """Add the primitives as static collision shapes to one world's builder, in the world's frame
    (the table frame). Their labels are ``table/<name>``. Returns the shape indices."""
    # A negative collision group collides with everything except its own group: the table pieces are
    # never checked against each other, only against other shapes (the robot).
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, is_visible=visible, collision_group=-2)
    shapes = []
    for p in load_table_collision(path):
        xform = wp.transform(wp.vec3(*p["xyz"]), wp.quat_identity())
        label = f"table/{p['name']}"
        if p["type"] == "box":
            hx, hy, hz = (s / 2 for s in p["size"])
            shapes.append(builder.add_shape_box(-1, xform=xform, hx=hx, hy=hy, hz=hz, cfg=cfg, label=label))
        else:
            shapes.append(
                builder.add_shape_cylinder(
                    -1, xform=xform, radius=p["radius"], half_height=p["length"] / 2, cfg=cfg, label=label
                )
            )
    return shapes
