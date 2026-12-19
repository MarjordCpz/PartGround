#!/usr/bin/env python3
"""非 mesh 可渲染物体检测：这些对象会出现在渲染图里但不在部件清单中。
类型: CURVE(含 Bezier，有 bevel/挤出即渲染)/SURFACE/META/FONT(TEXT)/GPENCIL。
用法: blender -b --factory-startup -noaudio --python detect_nonmesh.py -- <in.blend>
stdout: NONMESH_JSON=[{name, type, hide_render, bevel}]
"""
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.open_mainfile(filepath=argv[0])

RENDERABLE = {"CURVE", "SURFACE", "META", "FONT", "GPENCIL"}
out = []
for o in bpy.data.objects:
    if o.type not in RENDERABLE or o.hide_render:
        continue
    bevel = getattr(o.data, "bevel_depth", 0) or 0
    extrude = getattr(o.data, "extrude", 0) or 0
    # 无厚度曲线不可见，跳过
    if o.type == "CURVE" and bevel == 0 and extrude == 0:
        continue
    out.append({"name": o.name, "type": o.type,
                "bevel": round(bevel, 4), "extrude": round(extrude, 4)})
print("NONMESH_JSON=" + json.dumps(out, ensure_ascii=False))
