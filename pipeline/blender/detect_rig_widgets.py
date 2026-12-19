#!/usr/bin/env python3
"""rig widget 检测：找出部件清单里实为骨骼控制 widget 的网格。
确定性属性：①被 armature pose_bone.custom_shape 引用的网格 ②WGT-* 前缀（Rigify 约定）。
用法: blender -b --factory-startup -noaudio --python detect_rig_widgets.py -- <in.blend>
stdout: WIDGETS_JSON=["网格名", ...]
"""
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.open_mainfile(filepath=argv[0])

widgets = set()
for o in bpy.data.objects:
    if o.type == "ARMATURE":
        for pb in o.pose.bones:
            if pb.custom_shape is not None:
                widgets.add(pb.custom_shape.name)
for o in bpy.data.objects:
    if o.type == "MESH" and o.data and len(o.data.vertices) > 0 and o.name.startswith("WGT"):
        widgets.add(o.name)
print("WIDGETS_JSON=" + json.dumps(sorted(widgets), ensure_ascii=False))
