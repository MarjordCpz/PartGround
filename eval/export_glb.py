#!/usr/bin/env python3
"""Export a Blender scene (.blend) to glTF binary (.glb) with modifiers applied."""
import json
import os
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
in_path, out_path = argv[0], argv[1]
link_unlinked = "--link-unlinked-collections" in argv[2:]
meta_path = out_path + ".meta.json"
bpy.ops.wm.open_mainfile(filepath=in_path)


def _in_scene(col, root):
    if col == root:
        return True
    return any(_in_scene(col, ch) for ch in root.children)


if link_unlinked:
    _scene_root = bpy.context.scene.collection
    for _col in list(bpy.data.collections):
        try:
            if not _in_scene(_col, _scene_root):
                _scene_root.children.link(_col)
        except Exception:
            pass

for o in bpy.context.view_layer.objects:
    if o.type == "MESH":
        try:
            bpy.context.view_layer.objects.active = o
        except Exception:
            continue
        for m in list(o.modifiers):
            try:
                bpy.ops.object.modifier_apply(modifier=m.name)
            except Exception:
                pass


def _export(mat_mode):
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_materials=mat_mode,
        export_cameras=False,
        export_lights=False,
    )


try:
    _export("EXPORT")
    try:
        os.remove(meta_path)
    except FileNotFoundError:
        pass
except Exception as e:
    reason = repr(e)[:200]
    print("WARN: material export failed, falling back to placeholder materials:", reason)
    try:
        os.remove(out_path)
    except FileNotFoundError:
        pass
    _export("PLACEHOLDER")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"materials_degraded": True, "reason": reason}, f)
print("OK", out_path)
