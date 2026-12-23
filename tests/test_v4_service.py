import unittest
from types import SimpleNamespace

import lib.server.v4_service as v4_service


class FakePipelineManager:
    pipelines = {}


class FakeServerManager:
    pipeline_manager = FakePipelineManager()


class V4ServiceTests(unittest.TestCase):
    def test_resolve_want_model_names_filters_by_category(self):
        original_active = v4_service.load_active_ai_models
        original_available = v4_service.load_available_ai_models
        try:
            v4_service.load_active_ai_models = lambda: ["face_embed", "visual_embed"]
            v4_service.load_available_ai_models = lambda: [
                {
                    "yaml_file_name": "face_embed",
                    "model_file_name": "face_embed",
                    "model_category": ["face_embeddings"],
                    "model_type": "Embedding",
                    "model_capabilities": ["embedding"],
                    "supported_target_scopes": ["region"],
                },
                {
                    "yaml_file_name": "visual_embed",
                    "model_file_name": "visual_embed",
                    "model_category": ["visual_embeddings"],
                    "model_type": "Embedding",
                    "model_capabilities": ["embedding"],
                    "supported_target_scopes": ["asset", "frame"],
                },
            ]

            want = SimpleNamespace(
                capability=None,
                capabilities=["embedding"],
                category=None,
                categories=["face_embeddings"],
                model_category=None,
                scope=None,
                scopes=["region"],
                models=None,
            )

            self.assertEqual(
                v4_service.resolve_want_model_names(FakeServerManager(), [want], default_scope="asset"),
                ["face_embed"],
            )
        finally:
            v4_service.load_active_ai_models = original_active
            v4_service.load_available_ai_models = original_available


if __name__ == "__main__":
    unittest.main()
