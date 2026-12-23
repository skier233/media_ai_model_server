import asyncio
import sys
import types
import unittest
from unittest import mock

from lib.model.ai_model import AIModel


def _load_with_mocked_runner(license_name):
    runner = mock.MagicMock(name="ModelRunner")
    fake_module = types.SimpleNamespace(ModelRunner=runner)
    model = AIModel({"model_file_name": "m", "model_license_name": license_name,
                     "max_model_batch_size": 32, "device": "cuda"})
    model.max_model_batch_size = 8  # as the VRAM budget sets it with several models active
    with mock.patch.dict(sys.modules, {"ai_processing": fake_module}):
        asyncio.run(model.load())
    runner.assert_called_once()
    return runner.call_args


class ModelRunnerArgsTests(unittest.TestCase):
    def test_trt_source_model_gets_the_config_cap(self):
        args, kwargs = _load_with_mocked_runner("licenseV2.3.1")
        self.assertEqual(args[0], "./models/m.trt.enc")
        self.assertEqual(args[2], 8)
        self.assertEqual(kwargs, {"trt_max_batch_size": 32})

    def test_other_models_are_called_as_before(self):
        args, kwargs = _load_with_mocked_runner("licenseV1.1.2")
        self.assertEqual(args, ("./models/m.pt2.enc", "./models/licenseV1.1.2.lic", 8, "cuda", True, False))
        self.assertEqual(kwargs, {})


if __name__ == "__main__":
    unittest.main()
