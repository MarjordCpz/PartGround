#!/usr/bin/env python3
"""将指定对象的渲染可见性设为隐藏（hide_render=True），保留原始对象数据并写回场景。
用法: blender -b --factory-startup -noaudio --python repair_hide.py -- <asset.blend> <objects.json>
objects.json: ["对象名", ...]。
"""
import json
import os
import sys
import time

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
blend_path, objs_path = argv[0], argv[1]
with open(objs_path, encoding="utf-8") as f:
    targets = set(json.load(f))

bpy.ops.wm.open_mainfile(filepath=blend_path)
n = 0
for o in bpy.data.objects:
    if o.name in targets and not o.hide_render:
        o.hide_render = True
        n += 1

t0 = time.time()
try:
    bpy.ops.wm.save_as_mainfile(filepath=blend_path, check_existing=False)
except RuntimeError as e:
    if os.path.exists(blend_path) and os.path.getmtime(blend_path) >= t0 - 1:
        print("WARN save completed with external pack warning:", str(e)[:200])
    else:
        raise
print(f"OK repair_hide {n}/{len(targets)} hidden -> {blend_path}")
