"""Check desktop SLC export against the previously verified fabrication files."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fiber_metalens_desktop_slc import export_slc, validate_height
from verify_desktop_slc_bytes import inspect_export


class DesktopSlcTest(unittest.TestCase):
    def test_reject_invalid_cylinder_height_without_snapping(self):
        self.assertEqual(validate_height("67.5"), 67.5)
        for invalid in ("40.25", 39.5, 100.5, float("nan"), float("inf"), "hello"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_height(invalid)

    def test_export_matches_verified_500nm_binaries(self):
        references = json.loads((ROOT / "tests/fixtures/desktop_slc_profiles.json").read_bytes())
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            for reference in references:
                height = reference["height_um"]
                relief = reference["heights_um"]
                terminal_height = reference["terminal_height_um"]
                for mode, scales, pitch in (("true_size", [1000, 1000, 1000], 0.0005),
                                            ("wuyi", [1.8, 1.8, 10.0], 0.05)):
                    with self.subTest(height=height, mode=mode):
                        chosen = folder / f"User custom name H{height} {mode}.slc"
                        result = export_slc(chosen, height, relief, wuyi_scaled=mode == "wuyi")
                        raw = chosen.read_bytes()
                        self.assertEqual(hashlib.sha256(raw).hexdigest(), reference[f"{mode}_sha256"])
                        self.assertEqual(Path(result["slc_path"]), chosen)
                        self.assertEqual(result["audit_status"], "PASS")
                        self.assertEqual(result["audit_check_count"], 19)
                        self.assertEqual(result["layer_count"], round(terminal_height / 0.5))
                        self.assertEqual(result["total_height_um"], terminal_height)
                        self.assertEqual(result["physical_um_per_file_mm_xyz"], scales)
                        self.assertAlmostEqual(result["encoded_layer_interval_mm"], pitch, places=8)
                        verification = inspect_export(chosen, height)
                        self.assertEqual(verification["status"], "PASS")
                        self.assertEqual(verification["checked_annular_transitions"], 50)

                        with self.assertRaises(FileExistsError):
                            export_slc(chosen, height, relief, wuyi_scaled=mode == "wuyi")
                        self.assertEqual(chosen.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
