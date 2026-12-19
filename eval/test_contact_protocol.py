"""Offline regression tests for the symmetric surface-sampling contact protocol."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from geometry import sample_points
import headline
from headline import _contact_f_auc, compute_headline
import run_eval


def boxes(count=6, spacing=0.0):
    result = []
    for i in range(count):
        mesh = trimesh.creation.box()
        mesh.apply_translation([spacing * i, 0, 0])
        result.append((f"part_{i}", mesh, []))
    return result


def matches(count):
    return [(i, i, 1.0, 1.0) for i in range(count)]


def score(pred, reference, correspondence=None, diag=51.0):
    if correspondence is None:
        correspondence = matches(min(len(pred), len(reference)))
    return _contact_f_auc(correspondence, pred, reference, diag)


class ContactProtocolTests(unittest.TestCase):
    def test_stored_nonempty_manifest_cannot_admit_zero_edge_geometry(self):
        parts = boxes(spacing=10)
        stored = {"parts": [{"name": p[0]} for p in parts], "materials": {},
                  "contact_graph": [["part_0", f"part_{i}"] for i in range(1, 6)]}
        iou = np.eye(len(parts))
        actual = compute_headline(matches(len(parts)), [], [], parts, parts, stored, 51.0, iou)
        self.assertEqual(actual["n_gt_edges"], 0)
        self.assertFalse(actual["contact_valid_for_auc"])
        self.assertIsNone(actual["contact_f_auc"])
        self.assertEqual(actual["note"], "insufficient_data")
        self.assertEqual(actual["contact_f1@0.005D"], 1.0)

    def test_empty_or_small_stored_graph_cannot_exclude_valid_geometry(self):
        parts = boxes()
        stored = {"parts": [{"name": p[0]} for p in parts], "materials": {},
                  "contact_graph": [["part_0", "part_1"]]}
        iou = np.eye(len(parts))
        actual = compute_headline(matches(len(parts)), [], [], parts, parts, stored, 51.0, iou)
        self.assertEqual(actual["n_gt_edges"], 15)
        self.assertTrue(actual["contact_valid_for_auc"])
        self.assertEqual(actual["contact_f_auc"], 1.0)
        self.assertEqual(actual["contact_protocol"], "contact_v2")
        self.assertEqual(actual["contact_sample_count"], 1500)
        self.assertEqual(actual["contact_sample_seed"], 0)

    def test_oracle_reuses_one_sample_per_part_across_thresholds(self):
        parts = []
        for i in range(6):
            mesh = trimesh.Trimesh(vertices=[[0, 0, i * .004],
                                             [1, 0, i * .004],
                                             [0, 1, i * .004]],
                                    faces=[[0, 1, 2]], process=False)
            parts.append((f"part_{i}", mesh, []))
        with patch.object(headline, "sample_points", wraps=sample_points) as sampler:
            actual = score(parts, parts, diag=1.0)
        self.assertEqual(sampler.call_count, 12)
        for call in sampler.call_args_list:
            self.assertEqual(call.args[1], 1500)
            self.assertEqual(call.kwargs, {"seed": 0})
        self.assertEqual(actual["contact_f_auc"], 1.0)
        self.assertEqual(actual["contact_f1@0.005D"], 1.0)
        self.assertEqual([actual["contact_f_by_eps"][key]["n_gt_edges"]
                          for key in ("0.0025", "0.005", "0.01")], [0, 5, 9])
        self.assertEqual(actual, score(parts, parts, diag=1.0))

    def test_missing_part_keeps_all_reference_edges_in_denominator(self):
        reference = boxes()
        actual = score(reference[:5], reference)
        self.assertEqual(actual["n_gt_edges"], 15)
        self.assertEqual(actual["contact_f_auc"], .8)
        for metric in actual["contact_f_by_eps"].values():
            self.assertEqual(metric["n_pred_edges"], 10)
            self.assertEqual(metric["n_gt_edges"], 15)
            self.assertEqual(metric["recall"], round(10 / 15, 4))

    def test_unmatched_parts_do_not_create_edges_or_get_sampled(self):
        reference = boxes()
        expected = score(reference, reference)
        pred = reference + [("extra", object(), [])]
        self.assertEqual(score(pred, reference, correspondence=matches(6)), expected)

    def test_single_empty_graph_scores_zero_and_double_empty_scores_one(self):
        separated, touching = boxes(spacing=10), boxes()
        missing_contacts = score(separated, touching)
        self.assertEqual(missing_contacts["contact_f_auc"], 0.0)
        self.assertEqual(missing_contacts["contact_f1@0.005D"], 0.0)
        extra_contacts = score(touching, separated)
        self.assertIsNone(extra_contacts["contact_f_auc"])
        self.assertEqual(extra_contacts["contact_f1@0.005D"], 0.0)
        empty = score([], [], correspondence=[])
        self.assertIsNone(empty["contact_f_auc"])
        self.assertEqual(empty["contact_f1@0.005D"], 1.0)
        no_matches = score(touching, touching, correspondence=[])
        self.assertEqual(no_matches["contact_f_auc"], 0.0)

    def test_auxiliary_f1_is_available_below_five_reference_edges(self):
        parts = boxes(count=2)
        actual = score(parts, parts)
        self.assertEqual(actual["n_gt_edges"], 1)
        self.assertIsNone(actual["contact_f_auc"])
        self.assertFalse(actual["contact_valid_for_auc"])
        self.assertEqual(actual["contact_f1@0.005D"], 1.0)

    def test_vertex_array_permutation_preserves_ordered_triangles(self):
        reference = boxes()
        pred = []
        rng = np.random.default_rng(17)
        for name, mesh, materials in reference:
            order = rng.permutation(len(mesh.vertices))
            inverse = np.argsort(order)
            shuffled = trimesh.Trimesh(vertices=mesh.vertices[order],
                                       faces=inverse[mesh.faces], process=False)
            np.testing.assert_array_equal(sample_points(mesh, 1500, seed=0),
                                          sample_points(shuffled, 1500, seed=0))
            pred.append((name, shuffled, materials))
        self.assertEqual(score(pred, reference), score(reference, reference))

    def test_run_eval_diagnostics_match_headline_contact(self):
        parts = boxes(count=2)
        scene = trimesh.Scene()
        for name, mesh, _ in parts:
            scene.add_geometry(mesh, node_name=name, geom_name=name)
        manifest = {"task_id": "synthetic", "diag_m": float(np.sqrt(3)),
                    "materials": {}, "parts": [{"name": p[0]} for p in parts],
                    "contact_graph": [["unused", str(i)] for i in range(5)],
                    "eps_contact": 999.0}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            argv = ["run_eval.py", "--gt-dir", directory, "--gen-blend", "unused.blend",
                    "--out", str(root / "scores.json"), "--workdir", str(root / "work")]
            with patch.object(sys, "argv", argv), \
                 patch.object(run_eval, "export_glb", return_value=True), \
                 patch.object(run_eval.trimesh, "load", side_effect=[scene, scene.copy()]):
                run_eval.main()
            actual = json.loads((root / "scores.json").read_text(encoding="utf-8"))
        h, auxiliary = actual["headline"], actual["L2"]["diagnostics"]
        self.assertNotIn("contact_f_error", h)
        self.assertIsNone(h["contact_f_auc"])
        self.assertEqual(auxiliary["contact_f1"], h["contact_f_by_eps"]["0.005"]["f1"])
        self.assertEqual(auxiliary["contact_f1"], 1.0)
        self.assertEqual(auxiliary["contact_n_gt_edges"], 1)
        self.assertEqual(auxiliary["contact_protocol"], "contact_v2")
        self.assertEqual(auxiliary["contact_threshold_fraction"], .005)
        self.assertFalse(auxiliary["contact_valid_for_auc"])


if __name__ == "__main__":
    unittest.main()
