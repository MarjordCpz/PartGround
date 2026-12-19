"""Unit tests for Visual Part Guidance labeled part-image generation and hash tracking."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

import label_parts


class LabelPartsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "parts").mkdir()
        (self.root / "meta.json").write_text(
            json.dumps({"parts": [{"name": "body"}, {"name": "handle"}]}),
            encoding="utf-8",
        )
        for name in ("body", "handle"):
            Image.new("RGB", (16, 16), (255, 0, 0)).save(self.root / "parts" / f"{name}.png")

    def test_unchanged_sources_skip_and_partial_export_resumes(self):
        with patch.object(label_parts.C, "task_dir", return_value=str(self.root)):
            self.assertEqual(label_parts.build_one("fixture", 64), "ok 2")
            self.assertEqual(label_parts.build_one("fixture", 64), "skip")

            hashes = json.loads(
                (self.root / "parts_labeled" / ".source_hashes.json").read_text(encoding="utf-8")
            )
            expected_body_sha = hashlib.sha256(
                (self.root / "parts" / "body.png").read_bytes()
            ).hexdigest()
            self.assertEqual(hashes["body"]["sha256"], expected_body_sha)
            self.assertEqual(hashes["body"]["label"], "body")
            self.assertEqual(hashes["body"]["cell"], 64)

            body_bytes = (self.root / "parts_labeled" / "body.png").read_bytes()
            (self.root / "parts_labeled" / "handle.png").unlink()
            self.assertEqual(label_parts.build_one("fixture", 64), "ok 2")
            self.assertEqual((self.root / "parts_labeled" / "body.png").read_bytes(), body_bytes)
            self.assertTrue((self.root / "parts_labeled" / "handle.png").is_file())
            self.assertEqual(label_parts.build_one("fixture", 64), "skip")

    def test_modified_source_image_regenerates_labeled_output(self):
        cell = 32
        with patch.object(label_parts.C, "task_dir", return_value=str(self.root)):
            self.assertEqual(label_parts.build_one("fixture", cell), "ok 2")
            initial_img = Image.open(self.root / "parts_labeled" / "body.png")
            self.assertEqual(initial_img.getpixel((cell // 2, initial_img.height - 4)), (255, 0, 0))

            Image.new("RGB", (16, 16), (0, 0, 255)).save(self.root / "parts" / "body.png")
            self.assertEqual(label_parts.build_one("fixture", cell), "ok 2")
            updated_img = Image.open(self.root / "parts_labeled" / "body.png")
            self.assertEqual(updated_img.getpixel((cell // 2, updated_img.height - 4)), (0, 0, 255))
            self.assertEqual(label_parts.build_one("fixture", cell), "skip")

    def test_extra_labeled_image_removed_when_part_list_shrinks(self):
        with patch.object(label_parts.C, "task_dir", return_value=str(self.root)):
            self.assertEqual(label_parts.build_one("fixture", 64), "ok 2")
            (self.root / "meta.json").write_text(
                json.dumps({"parts": [{"name": "body"}]}),
                encoding="utf-8",
            )
            self.assertEqual(label_parts.build_one("fixture", 64), "ok 1")
            self.assertFalse((self.root / "parts_labeled" / "handle.png").exists())
            self.assertEqual(label_parts.build_one("fixture", 64), "skip")

    def test_missing_source_image_fails_before_partial_export(self):
        (self.root / "parts" / "handle.png").unlink()
        with patch.object(label_parts.C, "task_dir", return_value=str(self.root)):
            with self.assertRaises(FileNotFoundError):
                label_parts.build_one("fixture", 384)
        self.assertFalse((self.root / "parts_labeled").exists())


if __name__ == "__main__":
    unittest.main()
