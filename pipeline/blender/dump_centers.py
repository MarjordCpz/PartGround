#!/usr/bin/env python3
"""只读导出有效几何部件的世界坐标轴对齐包围盒中心与三轴尺寸，供散件检测与朝向更新使用。
用法: blender -b --factory-startup -noaudio --python dump_centers.py -- <in.blend>
stdout: CENTERS_JSON=[{name, center, dims}]
"""
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.open_mainfile(filepath=argv[0])

out = []
for o in bpy.data.objects:
    if not (
        o.type == "MESH"
        and o.data
        and len(o.data.vertices) >= 3
        and len(o.data.polygons) >= 1
        and not o.hide_render
    ):
        continue
    wverts = [o.matrix_world @ v.co for v in o.data.vertices]
    mins = [min(p[i] for p in wverts) for i in range(3)]
    maxs = [max(p[i] for p in wverts) for i in range(3)]
    ctr = [round((mins[i] + maxs[i]) / 2, 4) for i in range(3)]
    dims = [round(maxs[i] - mins[i], 4) for i in range(3)]
    out.append({
        "name": o.name,
        "center": ctr,
        "dims": dims,
    })
print("CENTERS_JSON=" + json.dumps(out, ensure_ascii=False))
