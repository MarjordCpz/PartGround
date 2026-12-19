"""Unit tests for CIEDE2000 color difference, PBR material extraction, and manifest self-consistency."""
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial

import build_gt_manifest
from materials import (ciede2000_lab, delta_e_00, delta_e_00_simplified,
                       dominant_params, effective_params_from_mats,
                       log2_roughness_err, normalize, params_from_pbr,
                       part_material_score)
import run_eval


def material(**kwargs):
    values = dict(baseColorFactor=[.5, .5, .5, 1], roughnessFactor=.5,
                  metallicFactor=0., baseColorTexture=None, metallicRoughnessTexture=None)
    values.update(kwargs)
    return SimpleNamespace(**values)


def params(**kwargs):
    return dict(base_color=kwargs.get("base_color", [.5, .5, .5]),
                roughness=kwargs.get("roughness", .5), metallic=kwargs.get("metallic", 0.))


class ColorMathematicsTests(unittest.TestCase):
    def test_identity_symmetry_and_hue_wrap(self):
        colors = [(50, 0, 0), (50, 40, 1e-4), (50, 40, -1e-4),
                  (30, -20, -40), (65, 30, 40)]
        for a in colors:
            self.assertEqual(ciede2000_lab(*a, *a), 0.)
            for b in colors:
                value = ciede2000_lab(*a, *b)
                self.assertTrue(math.isfinite(value))
                self.assertGreaterEqual(value, 0.)
                self.assertAlmostEqual(value, ciede2000_lab(*b, *a), places=12)
        self.assertLess(ciede2000_lab(*colors[1], *colors[2]), .001)

    def test_achromatic_reduces_to_weighted_lightness(self):
        sl = 1 + .015 * 25 / math.sqrt(45)
        self.assertAlmostEqual(ciede2000_lab(50, 0, 0, 60, 0, 0), 10 / sl, places=12)

    def test_ciede2000_sharma_reference_pairs_and_scoring_entry(self):
        sharma_table1_pairs = [
            ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
            ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
            ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
        ]
        for lab_a, lab_b, expected in sharma_table1_pairs:
            self.assertAlmostEqual(ciede2000_lab(*lab_a, *lab_b), expected, places=4)

        a = [0.30, 0.55, 0.82]
        b = [0.18, 0.52, 0.98]
        complete, simplified = delta_e_00(a, b), delta_e_00_simplified(a, b)
        self.assertLess(complete, 5.0)
        self.assertGreater(simplified, 5.0)
        score = part_material_score(params(base_color=a), params(base_color=b))
        self.assertAlmostEqual(score["dE00"], complete, places=12)
        self.assertAlmostEqual(score["score"], 1.0 - 0.1 * complete, places=12)
        self.assertGreater(score["score"], 0.5)

    def test_nonfinite_direct_color_calls_fail(self):
        with self.assertRaises(ValueError):
            delta_e_00([float("nan"), 0, 0], [0, 0, 0])
        with self.assertRaises(ValueError):
            ciede2000_lab(50, 0, 0, float("inf"), 0, 0)


class MaterialProtocolTests(unittest.TestCase):
    def test_normalization_equivalence_bounds_and_roughness_clamp(self):
        a = params(base_color=[128, 64, 32], metallic=-1., roughness=-1.)
        b = params(base_color=np.array([128, 64, 32]) / 255, metallic=0., roughness=.02)
        self.assertEqual(part_material_score(a, b)["score"], 1.)
        self.assertEqual(normalize(params(metallic=2.))["metallic"], 1.)
        self.assertEqual(log2_roughness_err(-2, .02), 0.)
        self.assertEqual(log2_roughness_err(7, 1), 0.)
        self.assertAlmostEqual(log2_roughness_err(.2, .8), 2.)
        worst = part_material_score(params(base_color=[0, 0, 0], roughness=.02, metallic=0),
                                    params(base_color=[1, 1, 1], roughness=1, metallic=1))
        self.assertEqual(worst["score"], 0.)

    def test_gltf_pbr_omitted_defaults_vs_unbound_none(self):
        unbound = params_from_pbr(None)
        self.assertEqual(unbound["base_color"], [0.5, 0.5, 0.5])
        self.assertEqual(unbound["metallic"], 0.0)
        self.assertEqual(unbound["roughness"], 0.5)

        empty_gltf_pbr = PBRMaterial()
        extracted = params_from_pbr(empty_gltf_pbr)
        self.assertEqual(extracted["base_color"], [1.0, 1.0, 1.0])
        self.assertEqual(extracted["metallic"], 1.0)
        self.assertEqual(extracted["roughness"], 1.0)

    def test_unusable_attributes_are_missing_not_zero(self):
        bad_colors = [None, "linked", .5, [.5], [[.5] * 3], [float("nan"), 0, 0],
                      [float("inf"), 0, 0], ["bad", 0, 0]]
        for color in bad_colors:
            self.assertIsNone(part_material_score(params(base_color=color), params()))
        for key in ("metallic", "roughness"):
            for value in (None, "linked", True, np.bool_(False), float("nan"), float("inf")):
                self.assertIsNone(part_material_score(params(**{key: value}), params()))
        self.assertIsNotNone(part_material_score(params(metallic=np.float32(.5)), params()))

    def test_first_nondefault_includes_metallicity_and_roughness(self):
        first = material()
        second = material(metallicFactor=.8)
        third = material(baseColorFactor=[.1, .2, .3, 1])
        self.assertEqual(dominant_params([first, second, third])["metallic"], .8)
        self.assertEqual(dominant_params([first, material(roughnessFactor=.2), third])["roughness"], .2)

    def test_metallic_roughness_texture_is_selected_and_reduced(self):
        from headline import _gen_part_params
        texture = Image.new("RGB", (3, 2), (250, 128, 64))
        textured = material(name="mr", metallicRoughnessTexture=texture,
                            roughnessFactor=.6, metallicFactor=.8)
        mats = [material(name="plain", metallicFactor=.9), textured]
        selected = dominant_params(mats)
        self.assertTrue(selected["has_texture"])
        self.assertEqual(selected["metallic"], .8)
        reduced = effective_params_from_mats(mats)
        self.assertAlmostEqual(reduced["roughness"], .6 * 128 / 255)
        self.assertAlmostEqual(reduced["metallic"], .8 * 64 / 255)
        predicted = _gen_part_params([("part", None, mats)])[0]
        self.assertAlmostEqual(predicted["roughness"], reduced["roughness"])
        self.assertAlmostEqual(predicted["metallic"], reduced["metallic"])
        self.assertIsNone(effective_params_from_mats(mats, prefer_name="plain")["metallic"])

    def test_equal_part_weighting_coverage_and_auxiliary_area_weighting(self):
        from headline import _b_material
        gen = [("a", None, [material()]), ("b", None, [material(metallicFactor=1)]),
               ("c", None, [material()])]
        gt = [("a", SimpleNamespace(area=1.), []), ("b", SimpleNamespace(area=100.), []),
              ("c", SimpleNamespace(area=1.), [])]
        manifest = {"parts": [{"name": n, "materials": [n]} for n in ("a", "b", "c")],
                    "materials": {"a": {"params": params()}, "b": {"params": params()},
                                  "c": {"params": params(base_color="linked")}}}
        result = _b_material([(i, i, 1., 1.) for i in range(3)], gen, gt, manifest)
        self.assertEqual(result["B_material"], .9)
        self.assertEqual(result["B_material_area"], round((1 + .8 * 100) / 101, 4))
        self.assertEqual(result["B_material_n_scored"], 2)
        self.assertEqual(result["B_material_coverage"], .6667)

        # Parts with no explicit reference material (materials: []) use default PBR factors.
        default_manifest = {"parts": [{"name": "a", "materials": []}], "materials": {}}
        default_res = _b_material([(0, 0, 1., 1.)], [("a", None, [])],
                                  [("a", SimpleNamespace(area=1.), [])], default_manifest)
        self.assertEqual(default_res["B_material"], 1.0)
        self.assertEqual(default_res["B_material_n_scored"], 1)

    def test_exported_reference_materials_take_precedence_and_handle_undecodable_textures(self):
        from headline import _b_material
        dark_mat = PBRMaterial(name="DarkPaint",
                               baseColorFactor=np.array([1, 1, 1, 255], dtype=np.uint8),
                               metallicFactor=0.0, roughnessFactor=0.0)
        broken_tex_mat = SimpleNamespace(
            name="OversizedTex",
            baseColorFactor=[1.0, 1.0, 1.0, 1.0],
            metallicFactor=0.0,
            roughnessFactor=0.5,
            baseColorTexture=SimpleNamespace(format="PNG", size=(10000, 10000)),
            metallicRoughnessTexture=None,
        )
        gen = [("a", None, [dark_mat]), ("b", None, [material()])]
        gt = [("a", SimpleNamespace(area=2.), [dark_mat]),
              ("b", SimpleNamespace(area=2.), [broken_tex_mat])]
        manifest = {
            "parts": [{"name": "a", "materials": ["DarkPaint"]},
                      {"name": "b", "materials": ["OversizedTex"]}],
            "materials": {
                "DarkPaint": {"params": {"base_color": [1.0, 1.0, 1.0], "metallic": 0.0, "roughness": 0.5}},
                "OversizedTex": {"params": {"base_color": "linked", "metallic": 0.0, "roughness": 0.5}},
            },
        }
        result = _b_material([(0, 0, 1., 1.), (1, 1, 1., 1.)], gen, gt, manifest)
        self.assertEqual(result["B_material"], 1.0)
        self.assertEqual(result["B_material_n_scored"], 1)
        self.assertEqual(result["B_material_coverage"], 0.5)

    def test_build_gt_manifest_and_oracle_self_consistency_on_edge_pbr_cases(self):
        albedo_img = Image.new("RGB", (32, 32), (180, 90, 45))
        mat_smooth = SimpleNamespace(
            name="MirrorSmooth",
            baseColorFactor=np.array([51, 102, 153, 255], dtype=np.uint8),
            metallicFactor=0.1,
            roughnessFactor=0.0,
            baseColorTexture=None,
            metallicRoughnessTexture=None,
        )
        mat_single_tex = SimpleNamespace(
            name="SingleAlbedoTex",
            baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
            metallicFactor=0.25,
            roughnessFactor=0.0,
            baseColorTexture=albedo_img,
            metallicRoughnessTexture=None,
        )
        mat_dark_uint8 = SimpleNamespace(
            name="DeepBlackUint8",
            baseColorFactor=np.array([1, 1, 1, 255], dtype=np.uint8),
            metallicFactor=0.0,
            roughnessFactor=0.4,
            baseColorTexture=None,
            metallicRoughnessTexture=None,
        )
        mat_omitted = PBRMaterial(name="OmittedFactors")

        dark_pbr = params_from_pbr(mat_dark_uint8)
        np.testing.assert_allclose(dark_pbr["base_color"], [1 / 255.0] * 3, atol=1e-9)
        self.assertGreater(delta_e_00(dark_pbr["base_color"], [1.0, 1.0, 1.0]), 50.0)

        part_defs = [
            ("smooth_panel", (0.0, 0.3, 0.0), mat_smooth),
            ("tex_door", (1.2, 0.3, 0.0), mat_single_tex),
            ("dark_frame", (2.4, 0.3, 0.0), mat_dark_uint8),
            ("omitted_trim", (3.6, 0.3, 0.0), mat_omitted),
            ("rig_helper_ctrl", (5.0, 0.3, 0.0), mat_smooth),
        ]
        scene = trimesh.Scene()
        for name, center, mt in part_defs:
            mesh = trimesh.creation.box(extents=(0.8, 0.5, 0.4))
            mesh.apply_translation(center)
            mesh.visual = SimpleNamespace(material=mt)
            scene.add_geometry(mesh, node_name=name, geom_name=name)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tid = "pbr_self_check"
            task_dir = root / "data" / "tasks" / tid
            task_dir.mkdir(parents=True)
            (task_dir / "asset.blend").write_bytes(b"blend")

            # Verify excluded and empty-parts meta guards first.
            (task_dir / "meta.json").write_text(json.dumps({"excluded": True}), encoding="utf-8")
            _, excl_status = build_gt_manifest.build_one(str(root), {"id": tid}, str(root / "cache"))
            self.assertTrue(excl_status.startswith("excluded task"))

            (task_dir / "meta.json").write_text(json.dumps({"parts": []}), encoding="utf-8")
            with patch.object(build_gt_manifest, "export_glb", return_value=True), \
                 patch.object(trimesh, "load", return_value=scene):
                _, empty_status = build_gt_manifest.build_one(str(root), {"id": tid}, str(root / "cache"))
            self.assertTrue(empty_status.startswith("fewer than 2 parts"), empty_status)

            meta = {"name": "Cabinet", "cat": "chair",
                    "parts": [{"name": n} for n, _, _ in part_defs[:4]]}
            (task_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

            with patch.object(build_gt_manifest, "export_glb", return_value=True), \
                 patch.object(trimesh, "load", return_value=scene):
                built_tid, status = build_gt_manifest.build_one(str(root), {"id": tid}, str(root / "cache"))
            self.assertEqual(built_tid, tid)
            self.assertTrue(status.startswith("ok parts=4"), status)

            gt_dir = root / "data" / "gt" / tid
            manifest = json.loads((gt_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual([p["name"] for p in manifest["parts"]],
                             ["smooth_panel", "tex_door", "dark_frame", "omitted_trim"])
            self.assertEqual(manifest["materials"]["MirrorSmooth"]["params"]["roughness"], 0.0)
            self.assertEqual(manifest["materials"]["SingleAlbedoTex"]["params"],
                             {"base_color": "linked", "metallic": 0.25, "roughness": 0.0})
            self.assertEqual(manifest["materials"]["DeepBlackUint8"]["params"]["base_color"],
                             [0.0039, 0.0039, 0.0039])
            self.assertEqual(manifest["materials"]["OmittedFactors"]["params"],
                             {"base_color": [1.0, 1.0, 1.0], "metallic": 1.0, "roughness": 1.0})

            pred_scene = trimesh.Scene()
            for name, center, mt in part_defs[:4]:
                mesh = trimesh.creation.box(extents=(0.8, 0.5, 0.4))
                mesh.apply_translation(center)
                mesh.visual = SimpleNamespace(material=mt)
                pred_scene.add_geometry(mesh, node_name=name, geom_name=name)

            argv = ["run_eval.py", "--gt-dir", str(gt_dir), "--gen-blend", "unused.blend",
                    "--out", str(root / "scores.json"), "--workdir", str(root / "work")]
            with patch.object(sys, "argv", argv), \
                 patch.object(run_eval, "export_glb", return_value=True), \
                 patch.object(run_eval.trimesh, "load", side_effect=[scene, pred_scene]):
                run_eval.main()
            scores = json.loads((root / "scores.json").read_text(encoding="utf-8"))
            self.assertNotIn("error", scores)
            self.assertEqual(scores["headline"]["B_material"], 1.0)
            self.assertEqual(scores["headline"]["B_material_coverage"], 1.0)
            self.assertEqual(scores["headline"]["B_material_n_scored"], 4)


if __name__ == "__main__":
    unittest.main()
