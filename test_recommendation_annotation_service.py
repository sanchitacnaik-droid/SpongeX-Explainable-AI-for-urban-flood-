import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from recommendation_annotation_service import (
    add_annotation,
    load_annotation_records,
    save_category_config,
    set_annotation_status,
    summarize_annotations,
    validate_annotation_records,
)
from risk_model import MODEL_FEATURES


class RecommendationAnnotationServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.annotation_path = self.root / "annotations.csv"
        self.category_path = self.root / "categories.json"
        self.events = pd.DataFrame([
            {
                "event_id": "event-1",
                "location_id": "location-1",
                "city": "Bengaluru",
                "ward_no": 1,
                "ward_name": "Test Ward",
                "latitude": 12.9,
                "longitude": 77.5,
                "event_date": "2024-08-01",
                "flood_occurred": 1,
                "flood_source": "reviewed source",
                **{feature: 1.0 for feature in MODEL_FEATURES},
            },
        ])
        self.categories = save_category_config(
            ["Reviewed action A", "Reviewed action B"],
            allow_multiple_per_event=True,
            expert_validated=True,
            validated_by="Reviewer 1",
            validation_evidence="Signed category review",
            path=self.category_path,
        )
        load_annotation_records(self.annotation_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_category_configuration_requires_expert_evidence(self):
        with self.assertRaisesRegex(ValueError, "validation evidence"):
            save_category_config(
                ["Action"], True, True, validated_by="Reviewer", path=self.category_path
            )

    def test_create_and_approve_annotation_and_summary(self):
        add_annotation(
            "event-1", "Reviewed action A", "Expert panel", "Report #123", "Reviewer 1",
            self.events, self.categories, self.annotation_path,
        )
        annotations = load_annotation_records(self.annotation_path)
        self.assertEqual(annotations.loc[0, "review_status"], "pending")
        self.assertTrue(annotations.loc[0, "labelled_at"])

        set_annotation_status(
            "event-1", "Reviewed action A", "approved", "Reviewer 2",
            self.categories, self.annotation_path,
        )
        annotations = load_annotation_records(self.annotation_path)
        self.assertEqual(annotations.loc[0, "review_status"], "approved")
        self.assertEqual(annotations.loc[0, "reviewed_by"], "Reviewer 2")
        self.assertTrue(annotations.loc[0, "reviewed_at"])
        self.assertEqual(validate_annotation_records(annotations, self.events, self.categories), [])

        summary = summarize_annotations(self.events, annotations, self.categories["categories"])
        self.assertEqual(summary["available_events"], 1)
        self.assertEqual(summary["annotated_events"], 1)
        self.assertEqual(summary["approved_annotations"], 1)

    def test_duplicate_event_category_is_rejected_but_multi_action_is_supported(self):
        add_annotation(
            "event-1", "Reviewed action A", "Expert panel", "Report #123", "Reviewer 1",
            self.events, self.categories, self.annotation_path,
        )
        add_annotation(
            "event-1", "Reviewed action B", "Expert panel", "Report #124", "Reviewer 1",
            self.events, self.categories, self.annotation_path,
        )
        with self.assertRaisesRegex(ValueError, "already exists"):
            add_annotation(
                "event-1", "Reviewed action A", "Expert panel", "Report #125", "Reviewer 1",
                self.events, self.categories, self.annotation_path,
            )
        annotations = load_annotation_records(self.annotation_path)
        self.assertEqual(len(annotations), 2)
        self.assertEqual(validate_annotation_records(annotations, self.events, self.categories), [])

    def test_unknown_events_and_categories_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown event_id"):
            add_annotation(
                "missing-event", "Reviewed action A", "Expert panel", "Report #123", "Reviewer 1",
                self.events, self.categories, self.annotation_path,
            )
        with self.assertRaisesRegex(ValueError, "not in the expert-validated"):
            add_annotation(
                "event-1", "Unconfigured action", "Expert panel", "Report #123", "Reviewer 1",
                self.events, self.categories, self.annotation_path,
            )

    def test_review_reject_and_duplicate_validation(self):
        add_annotation(
            "event-1", "Reviewed action A", "Expert panel", "Report #123", "Reviewer 1",
            self.events, self.categories, self.annotation_path,
        )
        set_annotation_status(
            "event-1", "Reviewed action A", "rejected", "Reviewer 2",
            self.categories, self.annotation_path,
        )
        annotations = load_annotation_records(self.annotation_path)
        duplicate = annotations.iloc[0].copy()
        annotations = pd.concat([annotations, duplicate.to_frame().T], ignore_index=True)
        issues = validate_annotation_records(annotations, self.events, self.categories)
        self.assertIn("duplicate_event_category", {issue["issue"] for issue in issues})
        summary = summarize_annotations(self.events, annotations, self.categories["categories"])
        self.assertEqual(summary["rejected_annotations"], 2)

    def test_approval_requires_complete_evidence(self):
        add_annotation(
            "event-1", "Reviewed action A", "Expert panel", "Report #123", "Reviewer 1",
            self.events, self.categories, self.annotation_path,
        )
        annotations = load_annotation_records(self.annotation_path)
        annotations.loc[0, "evidence_reference"] = ""
        annotations.to_csv(self.annotation_path, index=False)
        with self.assertRaisesRegex(ValueError, "required fields are empty"):
            set_annotation_status(
                "event-1", "Reviewed action A", "approved", "Reviewer 2",
                self.categories, self.annotation_path, events=self.events,
            )


if __name__ == "__main__":
    unittest.main()