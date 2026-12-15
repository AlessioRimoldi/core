"""Convert the 3D-printed LinMot mount STLs from millimetres to metres for the robot model.

Source: legacy/linmot/linmot_mount_stl (binary STLs exported in mm). Every file is converted, the
older versions too; snookerbot uses the latest ones (see urdf/cue_end_effector.xacro). The frame
is kept as exported: TopPart/A, RearJig/B, C and D share one assembly frame, while each holder sits
at its own print origin.

Only numpy is needed:
    python3 tools/convert_linmot_mount_meshes.py ../legacy/linmot/linmot_mount_stl meshes/linmot_mount
"""
import struct
import sys
from pathlib import Path

import numpy as np

STL = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*.stl")):
    data = f.read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    assert len(data) == 84 + n * STL.itemsize, f"{f.name} is not a binary STL"
    tris = np.frombuffer(data, STL, n, 84).copy()
    tris["vertices"] *= 1e-3
    (dst / f.name).write_bytes(data[:84] + tris.tobytes())
    print(f"{f.name}: {n} triangles")
