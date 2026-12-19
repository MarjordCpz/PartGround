#!/usr/bin/env python3
"""共享网格检测：检查场景中是否存在多个网格对象共享同一份 Mesh 数据块（data.users > 1）。
用法: blender -b --factory-startup -noaudio --python detect_shared_mesh.py -- <in.blend>
stdout: SHARED_JSON={"has_shared": bool, "shared_meshes": N, "objects": N}
"""
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.open_mainfile(filepath=argv[0])

shared = [d for d in bpy.data.meshes if d.users > 1 and len(d.vertices) > 0]
objs = [o.name for o in bpy.data.objects
        if o.type == "MESH" and o.data and o.data.users > 1 and len(o.data.vertices) > 0]
print("SHARED_JSON=" + json.dumps({
    "has_shared": len(shared) > 0,
    "shared_meshes": len(shared),
    "objects": len(objs)}, ensure_ascii=False))
