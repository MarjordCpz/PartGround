#!/usr/bin/env python3
"""从场景中移除指定的骨骼控制柄（rig widget）网格对象并保存。
用法: blender -b --factory-startup -noaudio --python remove_objects.py -- \
    <in.blend> <names.json>
stdout: REMOVED_JSON=["对象名", ...]
"""
import json
import os
import sys
import time

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
blend_path, names_path = argv[0], argv[1]
with open(names_path, encoding="utf-8") as f:
    targets = set(json.load(f))

bpy.ops.wm.open_mainfile(filepath=blend_path)

for o in bpy.data.objects:
    if getattr(o, "type", None) == "ARMATURE" and getattr(o, "pose", None):
        for pb in o.pose.bones:
            if pb.custom_shape is not None and pb.custom_shape.name in targets:
                pb.custom_shape = None

removed = []
for name in sorted(targets):
    obj = bpy.data.objects.get(name)
    if obj is None or getattr(obj, "type", "MESH") != "MESH":
        continue
    for ch in list(getattr(obj, "children", ())):
        mw = ch.matrix_world.copy()
        ch.parent = None
        ch.matrix_world = mw
    bpy.data.objects.remove(obj, do_unlink=True)
    removed.append(name)

t0 = time.time()
try:
    bpy.ops.wm.save_as_mainfile(filepath=blend_path, check_existing=False)
except RuntimeError as e:
    if os.path.exists(blend_path) and os.path.getmtime(blend_path) >= t0 - 1:
        print("WARN save tolerated (pack errors):", str(e)[:200])
    else:
        raise
print("REMOVED_JSON=" + json.dumps(removed, ensure_ascii=False))
