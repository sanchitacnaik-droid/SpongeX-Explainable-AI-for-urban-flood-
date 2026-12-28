"""Join approved recommendation annotations to observed flood-model inputs.

This module prepares data only. It never derives recommendation labels from
flood outcomes, rules, model predictions, or the existing recommendation code.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from risk_model import MODEL_FEATURES
from recommendation_annotation_service import load_category_config


PREPARATION_VERSION = "1.0.0"
ANNOTATION_COLUMNS = {
    "event_id",
    "recommendation_category",
    "annotation_source",
    "evidence_reference",
    "review_status",
    "labelled_at",
}
ANNOTATION_REVIEW_COLUMNS = {"annotated_by", "reviewed_by", "reviewed_at"}
TRACE_COLUMNS = ["event_id", "location_id", "city", "event_date"]


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_recommendation_dataset(
    master_path="data/master_training_dataset.csv",
    annotations_path="data/recommendation_annotations.csv",
    output_path="data/recommendation_training_dataset.csv",
    metadata_path="data/recommendation_training_metadata.json",
    category_config_path="data/recommendation_categories.json",
    overwrite=False,
):
    """Prepare one row per labelled event, with one or more reviewed labels."""
    master_path = Path(master_path)
    annotations_path = Path(annotations_path)
    output_path = Path(output_path)
    metadata_path = Path(metadata_path)
    category_config_path = Path(category_config_path)

    if not annotations_path.is_file():
        raise FileNotFoundError(
            f"No recommendation annotations found at {annotations_path}. "
            "Training data was not created. Add expert-reviewed labels using "
            "the schema in RECOMMENDATION_DATA_PREPARATION.md."
        )
    if not master_path.is_file():
        raise FileNotFoundError(f"Flood-model source dataset not found: {master_path}")
    if not overwrite and (output_path.exists() or metadata_path.exists()):
        raise FileExistsError(
            "A prepared dataset or metadata file already exists. Pass --overwrite "
            "only when intentionally replacing both outputs."
        )

    master = pd.read_csv(master_path, dtype={"event_id": "string"}, low_memory=False)
    annotations = pd.read_csv(annotations_path, dtype="string", keep_default_na=False)
    category_config = load_category_config(category_config_path)
    if not category_config["expert_validated"]:
        raise ValueError(
            "Recommendation categories are not expert-validated; no training dataset was created."
        )

    required_master = {"event_id", "location_id", "city", "event_date", *MODEL_FEATURES}
    missing_master = sorted(required_master - set(master.columns))
    if missing_master:
        raise ValueError(f"Master dataset is missing required columns: {missing_master}")
    if master["event_id"].isna().any() or master["event_id"].duplicated().any():
        raise ValueError("Master dataset event_id values must be non-empty and unique.")

    missing_annotations = sorted(
        (ANNOTATION_COLUMNS | ANNOTATION_REVIEW_COLUMNS) - set(annotations.columns)
    )
    if missing_annotations:
        raise ValueError(
            "Recommendation annotation file is missing required columns: "
            f"{missing_annotations}"
        )

    approved = annotations[
        annotations["review_status"].str.strip().str.casefold().eq("approved")
    ].copy()
    if approved.empty:
        raise ValueError(
            "No approved recommendation annotations are available; no training "
            "dataset was created. Pending or rejected labels are not used."
        )

    for column in ANNOTATION_COLUMNS - {"review_status"}:
        empty = approved[column].str.strip().eq("")
        if empty.any():
            raise ValueError(
                f"Approved annotation rows contain empty {column!r} values "
                f"at CSV rows {approved.index[empty].tolist()[:10]}"
            )
    for column in ANNOTATION_REVIEW_COLUMNS:
        if approved[column].str.strip().eq("").any():
            raise ValueError(
                f"Approved annotation rows require non-empty reviewer field {column!r}."
            )

    parsed_dates = pd.to_datetime(approved["labelled_at"], errors="coerce", utc=True)
    if parsed_dates.isna().any():
        raise ValueError("Approved labelled_at values must be parseable dates or timestamps.")
    reviewed_dates = pd.to_datetime(approved["reviewed_at"], errors="coerce", utc=True)
    if reviewed_dates.isna().any():
        raise ValueError("Approved reviewed_at values must be parseable dates or timestamps.")

    approved["event_id"] = approved["event_id"].str.strip()
    approved["recommendation_category"] = approved["recommendation_category"].str.strip()
    master["event_id"] = master["event_id"].astype("string").str.strip()

    duplicate_labels = approved.duplicated(["event_id", "recommendation_category"], keep=False)
    if duplicate_labels.any():
        examples = approved.loc[
            duplicate_labels, ["event_id", "recommendation_category"]
        ].head(10).to_dict("records")
        raise ValueError(f"Duplicate event/category annotations found: {examples}")

    known_event_ids = set(master["event_id"].dropna().astype(str))
    unknown_ids = sorted(set(approved["event_id"]) - known_event_ids)
    if unknown_ids:
        raise ValueError(
            "Approved annotations reference event_id values absent from the master "
            f"dataset: {unknown_ids[:10]}"
        )

    approved_categories = set(approved["recommendation_category"])
    unknown_categories = sorted(approved_categories - set(category_config["categories"]))
    if unknown_categories:
        raise ValueError(
            "Approved annotations contain categories outside the expert-validated set: "
            f"{unknown_categories}"
        )

    for feature in MODEL_FEATURES:
        original = master[feature]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & numeric.isna()
        if invalid.any():
            raise ValueError(f"Feature {feature!r} contains non-numeric source values.")
        if not np.isfinite(numeric.dropna().to_numpy(dtype=float)).all():
            raise ValueError(f"Feature {feature!r} contains infinite values.")
        master[feature] = numeric

    label_rows = (
        approved.groupby("event_id", sort=False)["recommendation_category"]
        .agg(lambda values: sorted(set(values)))
        .rename("recommendation_labels")
        .reset_index()
    )
    source = master[TRACE_COLUMNS + MODEL_FEATURES].copy()
    prepared = source.merge(label_rows, on="event_id", how="inner", validate="one_to_one")
    prepared["recommendation_labels"] = prepared["recommendation_labels"].map(
        lambda labels: json.dumps(list(labels), ensure_ascii=False)
    )
    output_columns = [*TRACE_COLUMNS, *MODEL_FEATURES, "recommendation_labels"]
    prepared = prepared[output_columns].sort_values("event_id").reset_index(drop=True)

    category_counts = Counter(
        category
        for labels in label_rows["recommendation_labels"]
        for category in labels
    )
    master_hash = _sha256(master_path)
    annotations_hash = _sha256(annotations_path)
    version_digest = hashlib.sha256(
        f"{master_hash}:{annotations_hash}:{PREPARATION_VERSION}".encode("utf-8")
    ).hexdigest()[:12]
    metadata = {
        "preparation_version": PREPARATION_VERSION,
        "dataset_version": version_digest,
        "model_trained": False,
        "source_files": {
            str(master_path): {"sha256": master_hash, "rows": int(len(master))},
            str(annotations_path): {
                "sha256": annotations_hash,
                "rows": int(len(annotations)),
                "approved_annotation_rows": int(len(approved)),
            },
        },
        "prepared_rows": int(len(prepared)),
        "input_features": MODEL_FEATURES,
        "target": "recommendation_labels (JSON array; one or more reviewed categories)",
        "recommendation_category_counts": dict(sorted(category_counts.items())),
        "multi_label_rows": int(
            sum(len(labels) > 1 for labels in label_rows["recommendation_labels"])
        ),
        "missing_feature_values": {
            feature: int(prepared[feature].isna().sum()) for feature in MODEL_FEATURES
        },
        "excluded_from_model_inputs": [
            "flood_occurred",
            "flood_source",
            "event_id",
            "location_id",
            "city",
            "event_date",
        ],
        "flood_probability_and_risk_classification": (
            "Not in the current master dataset; do not add full-model in-sample "
            "scores. Training use requires spatial/temporal out-of-fold risk scores."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(output_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", default="data/master_training_dataset.csv")
    parser.add_argument("--annotations", default="data/recommendation_annotations.csv")
    parser.add_argument("--output", default="data/recommendation_training_dataset.csv")
    parser.add_argument("--metadata", default="data/recommendation_training_metadata.json")
    parser.add_argument("--categories", default="data/recommendation_categories.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    try:
        metadata = prepare_recommendation_dataset(
            master_path=args.master,
            annotations_path=args.annotations,
            output_path=args.output,
            metadata_path=args.metadata,
            category_config_path=args.categories,
            overwrite=args.overwrite,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.error(str(error))

    print(f"Prepared {metadata['prepared_rows']} labelled samples.")
    print(f"Observed recommendation labels: {metadata['recommendation_category_counts']}")
    print(f"Dataset version: {metadata['dataset_version']}")
    print("No recommendation model was trained.")


if __name__ == "__main__":
    main()