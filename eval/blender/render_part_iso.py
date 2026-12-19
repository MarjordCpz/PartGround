#!/usr/bin/env python3
"""Render isolated isometric views of each mesh object in a Blender scene."""
import hashlib
import json
import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
blend, outdir = argv[0], argv[1]
size = int(argv[argv.index("--size") + 1]) if "--size" in argv else 512
spp = int(argv[argv.index("--spp") + 1]) if "--spp" in argv else 32
os.makedirs(outdir, exist_ok=True)

bpy.ops.wm.open_mainfile(filepath=blend)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = spp
scene.cycles.use_denoising = True
scene.render.threads_mode = "FIXED"
scene.render.threads = 4
scene.render.resolution_x = scene.render.resolution_y = size
scene.render.image_settings.file_format = "PNG"
scene.render.film_transparent = False

if not scene.world:
    scene.world = bpy.data.worlds.new("W")
scene.world.use_nodes = True
node_tree = scene.world.node_tree
bg = node_tree.nodes.get("Background") if node_tree is not None else None
if bg is not None:
    bg.inputs[0].default_value = (0.75, 0.78, 0.82, 1)
    bg.inputs[1].default_value = 0.6

sun_d = bpy.data.lights.new("S", "SUN")
sun_d.energy = 2.5
sun = bpy.data.objects.new("S", sun_d)
scene.collection.objects.link(sun)
sun.rotation_euler = (math.radians(50), 0, math.radians(30))

cam_d = bpy.data.cameras.new("C")
cam_d.lens = 50
cam = bpy.data.objects.new("C", cam_d)
scene.collection.objects.link(cam)
scene.camera = cam

_RENDERABLE_TYPES = ("MESH", "CURVE", "SURFACE", "META", "FONT", "GPENCIL")
renderables = [o for o in scene.objects if o.type in _RENDERABLE_TYPES]
orig_hide_render = {o: bool(o.hide_render) for o in renderables}

meshes = [
    o for o in scene.objects
    if (o.type == "MESH" and o.data
        and len(o.data.vertices) >= 3 and len(o.data.polygons) >= 1)
]


def render_one(target, path):
    for o in renderables:
        o.hide_render = (o is not target)
    pts = [target.matrix_world @ Vector(c) for c in target.bound_box]
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    ctr = Vector(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, (min(zs) + max(zs)) / 2))
    diag = max(1e-6, math.sqrt((max(xs) - min(xs)) ** 2
                               + (max(ys) - min(ys)) ** 2
                               + (max(zs) - min(zs)) ** 2))
    dist = max(diag, 1e-4) * 1.6
    cam_d.clip_start = max(dist * 0.005, 1e-5)
    cam_d.clip_end = max(dist * 50.0, 100.0)
    az, el = math.radians(45), math.radians(30)
    cam.location = ctr + Vector((math.cos(el) * math.cos(az),
                                 math.cos(el) * math.sin(az),
                                 math.sin(el))) * dist
    cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


used_stems = set()
parts_map = {}
try:
    for o in meshes:
        stem = "".join(c if (c.isascii() and c.isalnum()) or c in "._-" else "_" for c in o.name)
        if not stem or stem in (".", ".."):
            stem = "part"
        if stem in used_stems:
            suffix = hashlib.sha1(o.name.encode("utf-8")).hexdigest()[:6]
            cand = f"{stem}_{suffix}"
            idx = 2
            while cand in used_stems:
                cand = f"{stem}_{suffix}_{idx}"
                idx += 1
            stem = cand
        used_stems.add(stem)
        fname = f"{stem}.png"
        parts_map[o.name] = fname
        render_one(o, os.path.join(outdir, fname))
finally:
    for o, hidden in orig_hide_render.items():
        o.hide_render = hidden

with open(os.path.join(outdir, "parts_map.json"), "w", encoding="utf-8") as f:
    json.dump(parts_map, f, ensure_ascii=False, indent=1)
print(f"RENDERED {len(meshes)} parts -> {outdir}")
