import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from prepare_recommendation_dataset import (
    ANNOTATION_COLUMNS,
    prepare_recommendation_dataset,
)
from recommendation_annotation_service import save_category_config
from risk_model import MODEL_FEATURES


class RecommendationDatasetPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.master_path = self.root / "master.csv"
        self.annotations_path = self.root / "annotations.csv"
        self.output_path = self.root / "prepared.csv"
        self.metadata_path = self.root / "metadata.json"
        self.category_path = self.root / "categories.json"
        save_category_config(
            ["Reviewed category A", "Reviewed category B", "Pending category"],
            allow_multiple_per_event=True,
            expert_validated=True,
            validated_by="Reviewer 1",
            validation_evidence="Category review record",
            path=self.category_path,
        )

        master = pd.DataFrame([
            {
                "event_id": "event-1",
                "location_id": "location-1",
                "city": "Bengaluru",
                "event_date": "2024-08-01",
                **{feature: 1.0 for feature in MODEL_FEATURES},
                "flood_occurred": 1,
                "flood_source": "historical record",
            },
            {
                "event_id": "event-2",
                "location_id": "location-2",
                "city": "Chennai",
                "event_date": "2024-11-01",
                **{feature: 2.0 for feature in MODEL_FEATURES},
                "flood_occurred": 0,
                "flood_source": "control record",
            },
        ])
        master.to_csv(self.master_path, index=False)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_annotations(self, rows):
        enriched_rows = []
        for row in rows:
            enriched_rows.append({
                **row,
                "annotated_by": "Annotator 1",
                "reviewed_by": "Reviewer 2" if row["review_status"] == "approved" else "",
                "reviewed_at": "2025-01-16T12:00:00Z" if row["review_status"] == "approved" else "",
            })
        pd.DataFrame(
            enriched_rows,
            columns=sorted(ANNOTATION_COLUMNS | {"annotated_by", "reviewed_by", "reviewed_at"}),
        ).to_csv(
            self.annotations_path, index=False
        )

    @staticmethod
    def annotation(event_id, category, status="approved"):
        return {
            "event_id": event_id,
            "recommendation_category": category,
            "annotation_source": "reviewed municipal plan",
            "evidence_reference": f"review-record-{event_id}",
            "review_status": status,
            "labelled_at": "2025-01-15T12:00:00Z",
        }

    def test_prepares_approved_single_and_multiple_labels_without_flood_target(self):
        self.write_annotations([
            self.annotation("event-1", "Reviewed category A"),
            self.annotation("event-1", "Reviewed category B"),
            self.annotation("event-2", "Pending category", status="pending"),
        ])

        metadata = prepare_recommendation_dataset(
            self.master_path,
            self.annotations_path,
            self.output_path,
            self.metadata_path,
            self.category_path,
        )

        prepared = pd.read_csv(self.output_path)
        self.assertEqual(len(prepared), 1)
        self.assertEqual(
            json.loads(prepared.loc[0, "recommendation_labels"]),
            ["Reviewed category A", "Reviewed category B"],
        )
        self.assertNotIn("flood_occurred", prepared.columns)
        self.assertEqual(metadata["multi_label_rows"], 1)
        self.assertFalse(metadata["model_trained"])

    def test_missing_annotations_stop_without_creating_outputs(self):
        with self.assertRaisesRegex(FileNotFoundError, "Training data was not created"):
            prepare_recommendation_dataset(
                self.master_path,
                self.annotations_path,
                self.output_path,
                self.metadata_path,
                self.category_path,
            )
        self.assertFalse(self.output_path.exists())
        self.assertFalse(self.metadata_path.exists())

    def test_unvalidated_categories_stop_preparation(self):
        self.write_annotations([self.annotation("event-1", "Reviewed category A")])
        save_category_config(
            ["Reviewed category A", "Reviewed category B", "Pending category"],
            allow_multiple_per_event=True,
            expert_validated=False,
            path=self.category_path,
        )
        with self.assertRaisesRegex(ValueError, "not expert-validated"):
            prepare_recommendation_dataset(
                self.master_path,
                self.annotations_path,
                self.output_path,
                self.metadata_path,
                self.category_path,
            )
        self.assertFalse(self.output_path.exists())

    def test_approved_annotations_require_review_audit_fields(self):
        self.write_annotations([self.annotation("event-1", "Reviewed category A")])
        annotations = pd.read_csv(self.annotations_path, dtype="string", keep_default_na=False)
        annotations.loc[0, "reviewed_by"] = ""
        annotations.to_csv(self.annotations_path, index=False)
        with self.assertRaisesRegex(ValueError, "reviewer field 'reviewed_by'"):
            prepare_recommendation_dataset(
                self.master_path,
                self.annotations_path,
                self.output_path,
                self.metadata_path,
                self.category_path,
            )

    def test_unknown_event_ids_are_rejected(self):
        self.write_annotations([self.annotation("not-in-master", "Reviewed category")])
        with self.assertRaisesRegex(ValueError, "absent from the master dataset"):
            prepare_recommendation_dataset(
                self.master_path,
                self.annotations_path,
                self.output_path,
                self.metadata_path,
                self.category_path,
            )

    def test_duplicate_event_category_annotations_are_rejected(self):
        row = self.annotation("event-1", "Reviewed category")
        self.write_annotations([row, row])
        with self.assertRaisesRegex(ValueError, "Duplicate event/category"):
            prepare_recommendation_dataset(
                self.master_path,
                self.annotations_path,
                self.output_path,
                self.metadata_path,
                self.category_path,
            )


if __name__ == "__main__":
    unittest.main()