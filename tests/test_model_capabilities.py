import logging
import unittest

from lib.config.model_capabilities import ModelCapabilitiesConfig
from lib.model.python_functions import (
    _extract_detection_labels,
    _extract_region_label_filter,
    _region_target_matches_label_filter,
)


class FakeModel:
    def __init__(
        self,
        config_name,
        *,
        categories,
        capabilities,
        scopes,
        model_type="GenericModel",
        full_image_model=None,
    ):
        self.config_name = config_name
        self.model_file_name = config_name
        self.model_category = categories
        self.model_capabilities = capabilities
        self.supported_target_scopes = scopes
        self.model_type = model_type
        self.full_image_model = full_image_model


class FakeProcessor:
    def __init__(self, model):
        self.config_name = model.config_name
        self.model = model


def wrap(
    config_name,
    *,
    categories,
    capabilities,
    scopes,
    model_type="GenericModel",
    full_image_model=None,
):
    return FakeProcessor(
        FakeModel(
            config_name,
            categories=categories,
            capabilities=capabilities,
            scopes=scopes,
            model_type=model_type,
            full_image_model=full_image_model,
        )
    )


def build_config(raw_config, active_models):
    return ModelCapabilitiesConfig(
        raw_config,
        active_model_library=active_models,
        logger=logging.getLogger("test"),
        known_pipelines=["pipe"],
    )


class ModelCapabilitiesTests(unittest.TestCase):
    def test_selector_rules_resolve_dynamic_face_topology_without_model_names(self):
        models = [
            wrap("tag_actions", categories=["actions"], capabilities=["tagging"], scopes=["asset", "frame", "region"]),
            wrap("semvisual", categories=["visual_embeddings_semvisual"], capabilities=["embedding"], scopes=["asset", "frame"]),
            wrap("face_det_current", categories=["face_detections"], capabilities=["detection"], scopes=["asset", "frame"]),
            wrap(
                "face_embed_current",
                categories=["face_embeddings"],
                capabilities=["embedding"],
                scopes=["region"],
                full_image_model=False,
            ),
        ]
        config = build_config(
            {
                "pipe": {
                    "full_image_models": "ALL",
                    "detector_models": [
                        {"capabilities": ["detection"], "categories": ["face_detections"]},
                    ],
                    "region_models": [
                        {
                            "detector": {"capabilities": ["detection"], "categories": ["face_detections"]},
                            "models": [
                                {"capabilities": ["embedding"], "categories": ["face_embeddings"], "scopes": ["region"]},
                            ],
                        },
                    ],
                }
            },
            [model.config_name for model in models],
        )

        config.validate()

        self.assertEqual(config.resolve_model_names_for_stage("pipe", "full_image", models), ["tag_actions", "semvisual"])
        self.assertEqual(config.resolve_model_names_for_stage("pipe", "detector", models), ["face_det_current"])
        self.assertEqual(config.resolve_model_names_for_stage("pipe", "region", models), ["face_embed_current"])
        self.assertEqual(
            config.get_region_model_rules("pipe", models),
            [{"key": "face_det_current", "models": ["face_embed_current"], "labels": []}],
        )

    def test_selector_region_rules_can_target_detection_labels_and_model_categories(self):
        models = [
            wrap("person_detector", categories=["person_detections"], capabilities=["detection"], scopes=["frame"]),
            wrap("bodyparts_current", categories=["bodyparts"], capabilities=["tagging"], scopes=["region"]),
            wrap("scene_current", categories=["scene"], capabilities=["tagging"], scopes=["region"]),
        ]
        config = build_config(
            {
                "pipe": {
                    "full_image_models": [],
                    "detector_models": [
                        {"capabilities": ["detection"], "categories": ["person_detections"]},
                    ],
                    "region_models": [
                        {
                            "detector": {"capabilities": ["detection"], "categories": ["person_detections"]},
                            "labels": ["person"],
                            "models": [
                                {"capabilities": ["tagging"], "categories": ["bodyparts"], "scopes": ["region"]},
                            ],
                        },
                    ],
                }
            },
            [model.config_name for model in models],
        )

        self.assertEqual(
            config.get_region_model_rules("pipe", models),
            [{"key": "person_detector", "models": ["bodyparts_current"], "labels": ["person"]}],
        )

    def test_legacy_explicit_model_names_still_resolve(self):
        models = [
            wrap("face_det", categories=["face_detections"], capabilities=["detection"], scopes=["frame"]),
            wrap("face_embed", categories=["face_embeddings"], capabilities=["embedding"], scopes=["region"]),
        ]
        config = build_config(
            {
                "pipe": {
                    "full_image_models": [],
                    "detector_models": ["face_det"],
                    "region_models": {"face_det": ["face_embed"]},
                }
            },
            [model.config_name for model in models],
        )

        config.validate()

        self.assertEqual(config.resolve_model_names_for_stage("pipe", "detector", models), ["face_det"])
        self.assertEqual(config.resolve_model_names_for_stage("pipe", "region", models), ["face_embed"])

    def test_configured_stage_with_no_matching_models_resolves_empty(self):
        models = [
            wrap("image_tagger", categories=["actions"], capabilities=["tagging"], scopes=["asset", "frame"]),
        ]
        config = build_config(
            {
                "pipe": {
                    "audio_models": "ALL",
                    "detector_models": [
                        {"capabilities": ["detection"], "categories": ["face_detections"]},
                    ],
                    "region_models": [
                        {
                            "detector": {"capabilities": ["detection"], "categories": ["face_detections"]},
                            "models": [
                                {"capabilities": ["embedding"], "categories": ["face_embeddings"], "scopes": ["region"]},
                            ],
                        },
                    ],
                }
            },
            [model.config_name for model in models],
        )

        self.assertEqual(config.resolve_model_names_for_stage("pipe", "audio", models), [])
        self.assertEqual(config.resolve_model_names_for_stage("pipe", "detector", models), [])
        self.assertEqual(config.resolve_model_names_for_stage("pipe", "region", models), [])

    def test_region_label_helpers_match_detection_metadata_to_branch_filter(self):
        detection = {"class_name": "Person", "bbox": [0, 0, 1, 1]}
        labels = _extract_detection_labels(detection)
        label_filter = _extract_region_label_filter(["dynamic_region_children__person_detector__labels__person"])

        self.assertEqual(labels, ["Person"])
        self.assertEqual(label_filter, {"person"})
        self.assertTrue(_region_target_matches_label_filter({"metadata": {"labels": labels}}, label_filter))
        self.assertFalse(_region_target_matches_label_filter({"metadata": {"labels": ["face"]}}, label_filter))


if __name__ == "__main__":
    unittest.main()
