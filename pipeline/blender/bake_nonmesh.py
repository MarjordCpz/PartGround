#!/usr/bin/env python3
"""非网格几何对象烘焙：将可渲染的 CURVE（bevel/extrude>0）/SURFACE/META/FONT 对象转换为 MESH。
转换前解除视口隐藏与不可选状态，转换后校验有效顶点数（>=3）与多边形面数（>=1）后计入结果。
用法: blender -b --factory-startup -noaudio --python bake_nonmesh.py -- <in.blend>
覆盖写回（自动留 .blend1）。stdout: BAKED_JSON=["对象名", ...]
"""
import json
import os
import sys
import time

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
blend_path = argv[0]

bpy.ops.wm.open_mainfile(filepath=blend_path)

RENDERABLE = {"CURVE", "SURFACE", "META", "FONT"}
targets = []
for o in bpy.data.objects:
    if o.type not in RENDERABLE or o.hide_render:
        continue
    bevel = getattr(o.data, "bevel_depth", 0) or 0
    extrude = getattr(o.data, "extrude", 0) or 0
    if o.type == "CURVE" and bevel == 0 and extrude == 0:
        continue
    targets.append(o.name)

baked = []
for name in targets:
    o = bpy.data.objects.get(name)
    if o is None:
        continue
    try:
        o.hide_viewport = False
        o.hide_select = False
        if hasattr(o, "hide_set"):
            o.hide_set(False)
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.convert(target="MESH")
        conv = bpy.data.objects.get(name)
        if (
            conv is not None
            and conv.type == "MESH"
            and conv.data
            and len(conv.data.vertices) >= 3
            and len(conv.data.polygons) >= 1
        ):
            baked.append(name)
    except Exception as e:  # noqa: BLE001
        print("WARN convert failed", name, str(e)[:120])

t0 = time.time()
try:
    bpy.ops.wm.save_as_mainfile(filepath=blend_path, check_existing=False)
except RuntimeError as e:
    if os.path.exists(blend_path) and os.path.getmtime(blend_path) >= t0 - 1:
        print("WARN save tolerated (pack errors):", str(e)[:200])
    else:
        raise
print("BAKED_JSON=" + json.dumps(baked, ensure_ascii=False))
