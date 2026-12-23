import os
import unittest

from lib.server import v4_service
from lib.utils import vram_budget
from lib.utils.model_files import licensed_model_extension


class LicensedModelExtensionTests(unittest.TestCase):
    def test_license_names_in_use(self):
        expected = {
            "licenseV1.0": ".pt.enc",
            "licenseV2.0": ".pt.enc",
            "licenseV1.1": ".pt2.enc",
            "licenseV1.1.1": ".pt2.enc",
            "licenseV1.1.2": ".pt2.enc",
            "licenseV2.1": ".pt2.enc",
            "licenseV2.1.1": ".pt2.enc",
            "licenseV1.2.1": ".ep.enc",
            "licenseV2.2.1": ".ep.enc",
            "licenseV2.3.1": ".trt.enc",
        }
        for name, extension in expected.items():
            with self.subTest(name=name):
                self.assertEqual(licensed_model_extension(name), extension)

    def test_unparseable_names_default_to_pt2(self):
        for name in (None, "", "license", "licenseV2.x.1", "licenseV2.9.1"):
            with self.subTest(name=name):
                self.assertEqual(licensed_model_extension(name), ".pt2.enc")

    def test_v4_service_looks_for_the_file_the_license_opens(self):
        config = {"model_file_name": "m", "model_license_name": "licenseV2.3.1"}
        exists, path = v4_service._model_artifact_status(config)
        self.assertEqual(path.replace("\\", "/"), "models/m.trt.enc")

    def test_vram_budget_reads_the_file_the_license_opens(self):
        original_exists, original_getsize = os.path.exists, os.path.getsize
        seen = []
        try:
            os.path.exists = lambda path: seen.append(path) or True
            os.path.getsize = lambda path: 3 * 1024 ** 2
            self.assertEqual(vram_budget.estimate_model_weight_mb("m", "licenseV2.3.1"), 3.0)
            self.assertEqual(vram_budget.estimate_model_weight_mb("m", "licenseV2.2.1"), 3.0)
            self.assertEqual(vram_budget.estimate_model_weight_mb("m", "licenseV1.0"), 3.0)
        finally:
            os.path.exists, os.path.getsize = original_exists, original_getsize
        self.assertEqual(seen, ["./models/m.trt.enc", "./models/m.ep.enc", "./models/m.pt.enc"])


if __name__ == "__main__":
    unittest.main()
