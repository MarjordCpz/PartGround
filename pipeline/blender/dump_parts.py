#!/usr/bin/env python3
"""只读导出有效几何部件清单（基于世界坐标顶点计算轴对齐包围盒中心与三轴尺寸，不修改 .blend 文件）。
用法: blender -b --factory-startup -noaudio --python dump_parts.py -- <in.blend>
stdout: PARTS_JSON=[{name, verts, dims, center, materials}]
"""
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.open_mainfile(filepath=argv[0])

parts = []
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
    parts.append({
        "name": o.name,
        "verts": len(o.data.vertices),
        "dims": dims,
        "center": ctr,
        "materials": [ms.material.name for ms in o.material_slots if ms.material],
    })
print("PARTS_JSON=" + json.dumps(parts, ensure_ascii=False))
