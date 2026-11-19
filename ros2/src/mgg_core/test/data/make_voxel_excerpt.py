#!/usr/bin/env python3
"""A voxel-map fixture for test_ground_layer from a recorded ground dump (README.md).

usage: python3 make_voxel_excerpt.py DUMP.jsonl[.gz] SIM_S KX KY OUT.txt "TITLE"

DUMP is `mgg_local_replay --ground-dump`. Writes the local voxel map of the
dump nearest SIM_S, cropped to 3 m round the robot and round the column
(KX, KY) (floor(coordinate / 0.2)), as mgg_core/test/voxel_runs_map.h reads
it: known voxels as runs per 0.2 m column, `o|f x y z_first z_last` (voxel
centres, odometry frame); every other voxel is unknown; an occupied voxel's
line ends with the highest return measured in it. Comment lines carry the
title, the robot's base pose, the floor the ground layer had under it and the
column.
"""
import gzip
import json
import sys

path, at, kx, ky, out, title = (
    sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6])
best = None
with (gzip.open if path.endswith(".gz") else open)(path, "rt") as stream:
    for line in stream:
        r = json.loads(line)
        if "robot" in r and (best is None or abs(r["sim_s"] - at) < abs(best["sim_s"] - at)):
            best = r
r = best
cell, z0 = r["cell_m"], r["voxel_z0"]
bx, by, bz, byaw = r["robot"]
rk = (int(bx // cell), int(by // cell))
cols = {(c[0], c[1]): c for c in r["columns"]}
floor = cols[rk][3] if rk in cols and cols[rk][3] is not None else None
x0, x1 = min(rk[0], kx) - 15, max(rk[0], kx) + 15
y0, y1 = min(rk[1], ky) - 15, max(rk[1], ky) + 15
rows = []
for v in sorted(r["voxels"], key=lambda v: (v[0], v[1])):
    x, y, s = v[0], v[1], v[2]
    surface = dict((k, z) for k, z in v[3]) if len(v) > 3 else {}
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        continue
    i = 0
    while i < len(s):
        j = i
        # an occupied voxel with a measured surface is a run of its own
        while j + 1 < len(s) and s[j + 1] == s[i] and not (s[i] == "o" and (i in surface or j + 1 in surface)):
            j += 1
        if s[i] in "of":
            top = f" {surface[i]:.3f}" if s[i] == "o" and i in surface else ""
            rows.append(f"{s[i]} {(x + .5) * cell:.1f} {(y + .5) * cell:.1f} "
                        f"{z0 + (i + .5) * cell:.1f} {z0 + (j + .5) * cell:.1f}{top}")
        i = j + 1
with open(out, "w") as f:
    f.write(f"# {title}\n")
    f.write(f"# Simulated time {r['sim_s']:.1f} s; robot base at ({bx:.3f}, {by:.3f}, {bz:.3f}), yaw {byaw:.2f};\n")
    f.write(f"# the floor under it {'unobserved' if floor is None else f'{floor:.3f}'}; "
            f"the column at ({(kx + .5) * cell:.1f}, {(ky + .5) * cell:.1f}).\n")
    f.write("# Known voxels as runs per 0.2 m column, kind x y z_first z_last (voxel\n"
            "# centres, odom frame), an occupied voxel's with its highest measured\n"
            "# return. Others are unknown. From make_voxel_excerpt.py (README.md).\n")
    f.write("\n".join(rows) + "\n")
print(out, len(rows), "runs")
