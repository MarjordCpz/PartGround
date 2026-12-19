"""Offline regression tests for whole-object alignment, GLB part parsing, and aggregation."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial

from alignment import align_parts, register_points
import audit_gt_consistency
from evaluation_protocol import EVALUATION_VERSION
from geometry import voxel_iou
import render_parts_batch
import run_eval
import run_eval_v2_watch as watcher
from run_eval_v2_watch import summarize_scores


def parts():
    result = []
    for name, dims, center in [
        ("body", (1.8, .8, .6), (0, .4, 0)),
        ("stem", (.2, .8, .2), (.45, 1.2, .1)),
        ("knob", (.4, .3, .3), (.6, 1.7, .2)),
    ]:
        mesh = trimesh.creation.box(extents=dims)
        mesh.apply_translation(center)
        result.append((name, mesh, []))
    return result


def _build_facade_glb_bytes():
    """Construct a binary GLB with rooftop_facade, rooftop, and multi-primitive front_facade."""
    m_rf = trimesh.creation.box(extents=(1.0, 0.4, 0.6))
    m_rf.apply_translation((0.0, 0.2, 0.0))
    m_rf.visual = trimesh.visual.TextureVisuals(
        material=PBRMaterial(name="RoofFacadeMat", baseColorFactor=[0.8, 0.4, 0.2, 1.0],
                             metallicFactor=0.0, roughnessFactor=0.6))

    m_rt = trimesh.creation.box(extents=(0.8, 0.3, 0.5))
    m_rt.apply_translation((0.0, 0.6, 0.0))
    m_rt.visual = trimesh.visual.TextureVisuals(
        material=PBRMaterial(name="RoofMat", baseColorFactor=[0.2, 0.4, 0.6, 1.0],
                             metallicFactor=0.1, roughnessFactor=0.4))

    m_ff_a = trimesh.creation.box(extents=(0.9, 0.5, 0.2))
    m_ff_a.apply_translation((0.0, 0.25, 0.5))
    m_ff_a.visual = trimesh.visual.TextureVisuals(
        material=PBRMaterial(name="FrontBrick", baseColorFactor=[0.6, 0.2, 0.2, 1.0],
                             metallicFactor=0.0, roughnessFactor=0.7))

    m_ff_b = trimesh.creation.box(extents=(0.3, 0.2, 0.1))
    m_ff_b.apply_translation((0.0, 0.25, 0.65))
    m_ff_b.visual = trimesh.visual.TextureVisuals(
        material=PBRMaterial(name="FrontTrim", baseColorFactor=[0.8, 0.8, 0.8, 1.0],
                             metallicFactor=0.2, roughnessFactor=0.3))

    scene = trimesh.Scene()
    scene.add_geometry(m_rf, node_name="rooftop_facade", geom_name="rooftop_facade")
    scene.add_geometry(m_rt, node_name="rooftop", geom_name="rooftop")
    scene.add_geometry(m_ff_a, node_name="front_facade", geom_name="front_facade")
    scene.add_geometry(m_ff_b, node_name="front_trim_tmp", geom_name="front_trim_tmp")

    raw = scene.export(file_type="glb")
    magic, ver, _length = struct.unpack_from("<III", raw, 0)
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20:20 + jlen].decode("utf-8"))
    bin_chunk = raw[20 + jlen:]

    ff_node = next(n for n in gltf["nodes"] if n.get("name") == "front_facade")
    tmp_idx, tmp_node = next((i, n) for i, n in enumerate(gltf["nodes"])
                             if n.get("name") == "front_trim_tmp")
    ff_mesh = gltf["meshes"][ff_node["mesh"]]
    tmp_mesh = gltf["meshes"][tmp_node["mesh"]]
    ff_mesh["primitives"].extend(tmp_mesh["primitives"])
    gltf["nodes"].pop(tmp_idx)
    gltf["scenes"][0]["nodes"] = [
        (idx if idx < tmp_idx else idx - 1)
        for idx in gltf["scenes"][0]["nodes"] if idx != tmp_idx
    ]
    jb = json.dumps(gltf).encode("utf-8")
    while len(jb) % 4 != 0:
        jb += b" "
    total_len = 12 + 8 + len(jb) + len(bin_chunk)
    return struct.pack("<III", magic, ver, total_len) + struct.pack("<II", len(jb), jtype) + jb + bin_chunk


class AlignmentTests(unittest.TestCase):
    def test_arbitrary_rigid_pose_and_determinism(self):
        rng = np.random.default_rng(44)
        reference = rng.normal(size=(350, 3)) * [3, 1, .4]
        pose = trimesh.transformations.rotation_matrix(.91, [.4, .8, .3])
        pose[:3, 3] = [2, -3, 1]
        prediction = trimesh.transform_points(reference, pose)
        transform, record = register_points(prediction, reference)
        np.testing.assert_allclose(trimesh.transform_points(prediction, transform), reference, atol=1e-6)
        np.testing.assert_allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(transform[:3, :3]), 1)
        self.assertLess(record["sample_chamfer_after"], record["sample_chamfer_before"])
        repeated, _ = register_points(prediction, reference)
        np.testing.assert_array_equal(transform, repeated)

    def test_wrong_part_is_not_independently_repaired(self):
        gt = parts()
        gen = [(n, m.copy(), mats) for n, m, mats in gt]
        gen[-1][1].apply_translation((.65, 0, 0))
        pose = trimesh.transformations.rotation_matrix(1.2, [0, 1, 0])
        pose[:3, 3] = [3, 2, -1]
        for _, mesh, _ in gen:
            mesh.apply_transform(pose)
        original = [m.vertices.copy() for _, m, _ in gen]
        aligned, record = align_parts(gen, gt)
        transform = np.asarray(record["transform"])
        for i, (_, mesh, _) in enumerate(aligned):
            np.testing.assert_allclose(mesh.vertices, trimesh.transform_points(original[i], transform), atol=1e-10)
            np.testing.assert_array_equal(gen[i][1].vertices, original[i])
        self.assertLess(voxel_iou(aligned[-1][1], gt[-1][1], .03), .3)
        self.assertFalse(record["per_part_alignment"])

    def test_invalid_input_fails(self):
        for bad in [np.empty((0, 3)), np.full((4, 3), np.nan)]:
            with self.assertRaises(ValueError):
                register_points(bad, np.ones((4, 3)))

    def test_main_metrics_use_aligned_scene(self):
        gt = parts()
        pose = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
        pose[:3, 3] = [3, 2, -1]
        scenes = []
        for transformed in (False, True):
            scene = trimesh.Scene()
            for name, mesh, _ in gt:
                moved = mesh.copy()
                if transformed:
                    moved.apply_transform(pose)
                scene.add_geometry(moved, node_name=name, geom_name=name)
            scenes.append(scene)
        diag = np.linalg.norm(trimesh.util.concatenate([m for _, m, _ in gt]).extents)
        manifest = {"task_id": "synthetic", "diag_m": float(diag), "materials": {},
                    "parts": [{"name": n} for n, _, _ in gt], "contact_graph": []}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            args = ["run_eval.py", "--gt-dir", directory, "--gen-blend", "unused.blend",
                    "--out", str(root / "scores.json"), "--workdir", str(root / "work")]
            with patch.object(sys, "argv", args), patch.object(run_eval, "export_glb", return_value=True), \
                 patch.object(run_eval.trimesh, "load", side_effect=scenes):
                run_eval.main()
            score = json.loads((root / "scores.json").read_text(encoding="utf-8"))
        self.assertNotIn("error", score)
        self.assertLess(score["L1"]["chamfer"], 1e-10)
        self.assertGreater(score["headline"]["iou_global"], .99)
        self.assertEqual(score["headline"]["part_f1@iou0.5"], 1)
        self.assertEqual(score["headline"]["mPart_F1"], 1)
        self.assertGreater(min(p["iou"] for p in score["L2"]["per_part"]), .99)

    def test_facade_names_multiprimitive_and_zero_face_subprimitive_preserved(self):
        glb_bytes = _build_facade_glb_bytes()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work"
            work.mkdir()
            (work / "gt.glb").write_bytes(glb_bytes)
            (work / "gen.glb").write_bytes(glb_bytes)
            scene = trimesh.load(work / "gt.glb", force="scene", process=False)
            # Add a zero-face wireframe sub-primitive under front_facade to verify it is skipped safely.
            wire = SimpleNamespace(
                vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float),
                faces=np.empty((0, 3), dtype=np.int64),
                metadata={"from_gltf_primitive": True},
                visual=None,
            )
            scene.geometry["front_wire"] = wire
            scene.graph.update(frame_from="front_facade", frame_to="front_facade_abcdef",
                               geometry="front_wire", matrix=np.eye(4))
            extracted = run_eval.parts_of(scene)
            self.assertEqual({n for n, _, _ in extracted},
                             {"rooftop_facade", "rooftop", "front_facade"})

            diag = float(np.linalg.norm(trimesh.util.concatenate([m for _, m, _ in extracted]).extents))
            manifest = {
                "task_id": "facade_case",
                "diag_m": diag,
                "parts": [
                    {"name": "rooftop_facade", "materials": ["RoofFacadeMat"]},
                    {"name": "rooftop", "materials": ["RoofMat"]},
                    {"name": "front_facade", "materials": ["FrontBrick", "FrontTrim"]},
                ],
                "materials": {},
                "contact_graph": [],
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            argv = ["run_eval.py", "--gt-dir", str(root), "--gen-blend", str(root / "nonexistent.blend"),
                    "--out", str(root / "scores.json"), "--workdir", str(work)]
            with patch.object(sys, "argv", argv):
                run_eval.main()
            score = json.loads((root / "scores.json").read_text(encoding="utf-8"))
        self.assertNotIn("error", score)
        self.assertEqual(score["n_gt_parts"], 3)
        self.assertEqual(score["n_gen_parts"], 3)
        self.assertEqual(score["headline"]["part_f1@iou0.5"], 1.0)
        self.assertEqual(score["headline"]["B_material"], 1.0)
        self.assertEqual(score["headline"]["B_material_n_scored"], 3)

    def test_three_vertex_triangle_part_is_scored_and_penalizes_missing_or_extra(self):
        frame = trimesh.creation.box(extents=(1.0, 0.5, 0.5))
        fin = trimesh.Trimesh(vertices=[[0.0, 0.3, 0.3], [0.6, 0.3, 0.3], [0.3, 0.8, 0.3]],
                              faces=[[0, 1, 2]], process=False)
        extra_fin = trimesh.Trimesh(vertices=[[-0.6, 0.3, -0.3], [0.0, 0.3, -0.3], [-0.3, 0.8, -0.3]],
                                    faces=[[0, 1, 2]], process=False)
        collinear = trimesh.Trimesh(vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                                    faces=[[0, 1, 2]], process=False)
        gt_scene = trimesh.Scene()
        gt_scene.add_geometry(frame, node_name="frame", geom_name="frame")
        gt_scene.add_geometry(fin, node_name="sheet_fin", geom_name="sheet_fin")

        diag = float(np.linalg.norm(trimesh.util.concatenate([frame, fin]).extents))
        manifest = {"task_id": "tri_sheet", "diag_m": diag, "materials": {},
                    "parts": [{"name": "frame"}, {"name": "sheet_fin"}], "contact_graph": []}

        def eval_scene(gen_scene):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                argv = ["run_eval.py", "--gt-dir", str(root), "--gen-blend", "unused.blend",
                        "--out", str(root / "scores.json"), "--workdir", str(root / "work")]
                with patch.object(sys, "argv", argv), \
                     patch.object(run_eval, "export_glb", return_value=True), \
                     patch.object(run_eval.trimesh, "load", side_effect=[gt_scene.copy(), gen_scene]):
                    run_eval.main()
                return json.loads((root / "scores.json").read_text(encoding="utf-8"))

        exact_gen = gt_scene.copy()
        exact_gen.add_geometry(collinear, node_name="degenerate_line", geom_name="degenerate_line")
        s_exact = eval_scene(exact_gen)
        self.assertEqual(s_exact["n_gen_parts"], 2)
        self.assertEqual(s_exact["headline"]["part_f1@iou0.5"], 1.0)

        missing_gen = trimesh.Scene()
        missing_gen.add_geometry(frame.copy(), node_name="frame", geom_name="frame")
        s_missing = eval_scene(missing_gen)
        self.assertEqual(s_missing["L2"]["missing_gt"], ["sheet_fin"])
        self.assertLess(s_missing["headline"]["part_f1@iou0.5"], 1.0)

        extra_gen = gt_scene.copy()
        extra_gen.add_geometry(extra_fin, node_name="extra_fin", geom_name="extra_fin")
        s_extra = eval_scene(extra_gen)
        self.assertEqual(s_extra["L2"]["extra_gen"], ["extra_fin"])
        self.assertLess(s_extra["headline"]["part_f1@iou0.5"], 1.0)

    def test_incomplete_reference_geometry_and_export_collection_flag_isolation(self):
        gt_two = parts()[:2]
        scene_two = trimesh.Scene()
        for name, mesh, _ in gt_two:
            scene_two.add_geometry(mesh, node_name=name, geom_name=name)
        manifest = {"task_id": "incomplete_gt", "diag_m": 2.0, "materials": {},
                    "parts": [{"name": "body"}, {"name": "stem"}, {"name": "knob"}],
                    "contact_graph": []}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            export_flags = []

            def record_export(blend_p, glb_p, timeout=300, link_unlinked_collections=False):
                export_flags.append(link_unlinked_collections)
                return True

            argv = ["run_eval.py", "--gt-dir", str(root), "--gen-blend", "unused.blend",
                    "--out", str(root / "scores.json"), "--workdir", str(root / "work")]
            with patch.object(sys, "argv", argv), \
                 patch.object(run_eval, "export_glb", side_effect=record_export), \
                 patch.object(run_eval.trimesh, "load", side_effect=[scene_two, scene_two.copy()]):
                run_eval.main()
            self.assertEqual(export_flags, [True, False])
            score = json.loads((root / "scores.json").read_text(encoding="utf-8"))
            self.assertEqual(score.get("evaluation_protocol"), EVALUATION_VERSION)
            self.assertIn("incomplete reference geometry", score.get("error", ""))
            self.assertIn("knob", score.get("error", ""))
            self.assertIsNone(score.get("headline"))

            blend_file = root / "sample.blend"
            glb_file = root / "sample.glb"
            blend_file.write_bytes(b"first")
            calls = []

            def fake_blender(cmd, **kwargs):
                calls.append(list(cmd))
                out_idx = cmd.index("--") + 2
                Path(cmd[out_idx]).write_bytes(b"glb")
                return SimpleNamespace(returncode=0, stdout="OK", stderr="")

            with patch.object(run_eval.subprocess, "run", side_effect=fake_blender):
                self.assertTrue(run_eval.export_glb(str(blend_file), str(glb_file),
                                                    link_unlinked_collections=False))
                self.assertEqual(len(calls), 1)
                self.assertIn("--python-exit-code", calls[0])
                self.assertNotIn("--link-unlinked-collections", calls[0])
                self.assertTrue(run_eval.export_glb(str(blend_file), str(glb_file),
                                                    link_unlinked_collections=False))
                self.assertEqual(len(calls), 1)
                # Switching link_unlinked_collections invalidates cache and passes the flag.
                self.assertTrue(run_eval.export_glb(str(blend_file), str(glb_file),
                                                    link_unlinked_collections=True))
                self.assertEqual(len(calls), 2)
                self.assertIn("--link-unlinked-collections", calls[1])
                time.sleep(0.002)
                blend_file.write_bytes(b"second-modified")
                self.assertTrue(run_eval.export_glb(str(blend_file), str(glb_file),
                                                    link_unlinked_collections=True))
                self.assertEqual(len(calls), 3)

    def test_direct_run_eval_auto_binds_sibling_run_id(self):
        gt = parts()
        scene = trimesh.Scene()
        for name, mesh, _ in gt:
            scene.add_geometry(mesh, node_name=name, geom_name=name)
        diag = float(np.linalg.norm(trimesh.util.concatenate([m for _, m, _ in gt]).extents))
        manifest = {"task_id": "run_id_case", "diag_m": diag, "materials": {},
                    "parts": [{"name": n} for n, _, _ in gt], "contact_graph": []}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gt_dir = root / "gt"
            gt_dir.mkdir()
            (gt_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            run_dir = root / "job"
            run_dir.mkdir()
            blend_bytes = b"blend-payload"
            blend_sha = hashlib.sha256(blend_bytes).hexdigest()
            gen_blend = run_dir / "output.blend"
            gen_blend.write_bytes(blend_bytes)
            (run_dir / "run_log.json").write_text(json.dumps({
                "success": True,
                "run_id": "auto-run-7",
                "artifact_sha256": blend_sha,
            }), encoding="utf-8")

            argv = ["run_eval.py", "--gt-dir", str(gt_dir), "--gen-blend", str(gen_blend),
                    "--out", str(run_dir / "scores.json"), "--workdir", str(root / "work")]
            with patch.object(sys, "argv", argv), \
                 patch.object(run_eval, "export_glb", return_value=True), \
                 patch.object(run_eval.trimesh, "load", side_effect=[scene.copy(), scene.copy()]):
                run_eval.main()
            scored = json.loads((run_dir / "scores.json").read_text(encoding="utf-8"))
            self.assertEqual(scored.get("run_id"), "auto-run-7")
            self.assertEqual(scored.get("gen_blend_sha256"), blend_sha)

            # Mismatched artifact_sha256 in sibling run_log.json must not bind a foreign run_id.
            (run_dir / "run_log.json").write_text(json.dumps({
                "success": True,
                "run_id": "foreign-run",
                "artifact_sha256": "0" * 64,
            }), encoding="utf-8")
            with patch.object(sys, "argv", argv), \
                 patch.object(run_eval, "export_glb", return_value=True), \
                 patch.object(run_eval.trimesh, "load", side_effect=[scene.copy(), scene.copy()]):
                run_eval.main()
            unmatched = json.loads((run_dir / "scores.json").read_text(encoding="utf-8"))
            self.assertNotIn("run_id", unmatched)

    def test_materials_degraded_metadata_and_duplicate_name_auditing(self):
        gt = parts()
        scene = trimesh.Scene()
        for name, mesh, _ in gt:
            scene.add_geometry(mesh, node_name=name, geom_name=name)
        diag = float(np.linalg.norm(trimesh.util.concatenate([m for _, m, _ in gt]).extents))
        manifest = {
            "task_id": "degraded_case",
            "diag_m": diag,
            "materials": {"M": {"params": {"base_color": [0.5, 0.5, 0.5], "metallic": 0.0, "roughness": 0.5}}},
            "parts": [{"name": n, "materials": ["M"]} for n, _, _ in gt],
            "contact_graph": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work"
            work.mkdir()
            (work / "gen.glb.meta.json").write_text(
                json.dumps({"materials_degraded": True, "reason": "RuntimeError"}), encoding="utf-8"
            )
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            argv = ["run_eval.py", "--gt-dir", str(root), "--gen-blend", "unused.blend",
                    "--out", str(root / "scores.json"), "--workdir", str(work)]
            with patch.object(sys, "argv", argv), \
                 patch.object(run_eval, "export_glb", return_value=True), \
                 patch.object(run_eval.trimesh, "load", side_effect=[scene, scene.copy()]):
                run_eval.main()
            score = json.loads((root / "scores.json").read_text(encoding="utf-8"))
            self.assertTrue(score.get("materials_degraded"))
            self.assertTrue(score["headline"].get("materials_degraded"))
            self.assertIsNone(score["headline"]["B_material"])
            self.assertEqual(score["headline"]["B_material_coverage"], 0.0)

            dup_manifest = dict(manifest, parts=[{"name": "body"}, {"name": "BODY"}])
            (root / "manifest.json").write_text(json.dumps(dup_manifest), encoding="utf-8")
            (root / "gt.blend").write_bytes(b"blend")
            with patch.object(sys, "argv", argv):
                run_eval.main()
            dup_score = json.loads((root / "scores.json").read_text(encoding="utf-8"))
            self.assertEqual(dup_score.get("evaluation_protocol"), EVALUATION_VERSION)
            self.assertIn("duplicate reference part names", dup_score.get("error", ""))
            self.assertIsNone(dup_score.get("headline"))

            with patch.object(audit_gt_consistency, "export_glb", return_value=True), \
                 patch.object(trimesh, "load", return_value=scene):
                audit_rec = audit_gt_consistency.audit_one(str(root), str(root / "audit_cache"))
            self.assertEqual(audit_rec["duplicate_in_manifest"], ["body"])

    def test_render_parts_batch_atomic_staging_and_sha_skip(self):
        with tempfile.TemporaryDirectory() as directory:
            rd = Path(directory) / "job"
            rd.mkdir()
            (rd / "output.blend").write_bytes(b"blend-one")

            def fake_render_fail(cmd, **kwargs):
                tmp_out = Path(cmd[cmd.index("--") + 2])
                (tmp_out / "partial.png").write_bytes(b"png")
                return SimpleNamespace(returncode=1, stdout="", stderr="render crashed")

            with patch.object(render_parts_batch.subprocess, "run", side_effect=fake_render_fail):
                _, status = render_parts_batch.render_job((str(rd), 128, 4))
            self.assertTrue(status.startswith("fail:"))
            self.assertFalse((rd / "parts").exists())
            self.assertEqual(list(rd.glob("parts.tmp.*")), [])

            def fake_render_ok(cmd, **kwargs):
                tmp_out = Path(cmd[cmd.index("--") + 2])
                (tmp_out / "body.png").write_bytes(b"png")
                return SimpleNamespace(returncode=0, stdout="OK", stderr="")

            with patch.object(render_parts_batch.subprocess, "run", side_effect=fake_render_ok) as mocked:
                _, s1 = render_parts_batch.render_job((str(rd), 128, 4))
                _, s2 = render_parts_batch.render_job((str(rd), 128, 4))
                self.assertEqual(s1, "ok n=1")
                self.assertEqual(s2, "skip")
                self.assertEqual(mocked.call_count, 1)
                (rd / "output.blend").write_bytes(b"blend-two")
                _, s3 = render_parts_batch.render_job((str(rd), 128, 4))
                self.assertEqual(s3, "ok n=1")
                self.assertEqual(mocked.call_count, 2)


class AggregationTests(unittest.TestCase):
    def test_aggregate_only_respects_task_list_and_execution_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ids.txt").write_text("# subset header\nkept\nfailed\n", encoding="utf-8")
            archived_sha = hashlib.sha256(b"archived-blend").hexdigest()
            for name, success, value in [("kept", True, .2), ("failed", False, .7), ("outside", True, 1.)]:
                run = root / "runs" / "model" / name / "A2"
                run.mkdir(parents=True)
                (run / "run_log.json").write_text(json.dumps({
                    "success": success,
                    "run_id": f"rid-{name}",
                    "artifact_sha256": archived_sha,
                }), encoding="utf-8")
                (run / "scores.json").write_text(json.dumps({
                    "evaluation_protocol": watcher.EVALUATION_VERSION,
                    "run_id": f"rid-{name}",
                    "gen_blend_sha256": archived_sha,
                    "headline": {"SQ": value},
                    "L1": {"chamfer": value},
                }), encoding="utf-8")
            args = ["watcher", "--ids", str(root / "ids.txt"), "--runs-root", str(root / "runs"), "--aggregate-only"]
            with patch.object(sys, "argv", args), patch.object(watcher, "ROOT", str(root)), \
                 patch.object(watcher, "RUNS_V", "runs"), patch.object(watcher, "TASK_IDS", None), \
                 patch.object(watcher, "REPORT_FILES", ()), patch.object(watcher, "scan_todo") as scan:
                watcher.main()
                scan.assert_not_called()
            record = json.loads((root / "runs" / "leaderboard.json").read_text(encoding="utf-8"))["groups"][0]
        self.assertEqual(record["n_tasks"], 2)
        self.assertEqual(record["n_success"], 1)
        self.assertEqual(record["n_excluded_protocol"], 0)
        self.assertEqual(record["n_valid"]["SQ"], 1)
        self.assertEqual(record["SQ"], .2)

    def test_median_valid_counts_and_missing_materials(self):
        scores = [
            {"headline": {"SQ": .2, "B_material": .4, "B_material_coverage": .5,
                          "B_material_n_scored": 1, "n_matches": 2}, "L1": {"chamfer": 1}},
            {"headline": {"SQ": .4, "B_material": None, "B_material_coverage": 0,
                          "B_material_n_scored": 0, "n_matches": 2}, "L1": {"chamfer": 3}},
            {"headline": {"SQ": float("nan"), "contact_f_auc": float("inf")}, "L1": {"chamfer": 100}},
            {"error": "export failed", "headline": {"SQ": 1}},
            {"headline": {"error": "scoring failed"}},
        ]
        summary = summarize_scores(scores)
        self.assertEqual(summary["n_scored"], 3)
        self.assertEqual(summary["chamfer"], 3)
        self.assertEqual(summary["SQ"], .3)
        self.assertEqual(summary["n_valid"]["SQ"], 2)
        self.assertEqual(summary["n_valid"]["B_material"], 1)
        self.assertEqual(summary["n_valid"]["contact_f_auc"], 0)
        self.assertIsNone(summary["contact_f_auc"])
        self.assertEqual(summary["B_material"], .4)
        self.assertEqual(summary["material_pairs"]["n_valid_pairs"], 1)
        self.assertEqual(summary["material_pairs"]["n_matched_pairs"], 4)
        self.assertEqual(summarize_scores([])["n_scored"], 0)
        by_thr_only = [{"headline": {"part_f1_by_threshold": {
            "0.1": {"f1": 0.8}, "0.25": {"f1": 0.6},
            "0.5": {"f1": 0.4}, "0.75": {"f1": 0.2}}}}]
        self.assertEqual(summarize_scores(by_thr_only)["mPart_F1"], 0.5)

    def test_protocol_versions_cannot_be_pooled(self):
        with self.assertRaises(ValueError):
            summarize_scores([{"evaluation_protocol": "protocol-a", "headline": {"SQ": .2}},
                              {"evaluation_protocol": "protocol-b", "headline": {"SQ": .3}}])


if __name__ == "__main__":
    unittest.main()
