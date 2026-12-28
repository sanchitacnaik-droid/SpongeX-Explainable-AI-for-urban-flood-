"""Storage and validation helpers for expert-reviewed recommendation labels."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from risk_model import MODEL_FEATURES


ANNOTATION_REQUIRED_COLUMNS = [
    "event_id",
    "recommendation_category",
    "annotation_source",
    "evidence_reference",
    "review_status",
    "labelled_at",
    "annotated_by",
]
ANNOTATION_COLUMNS = [*ANNOTATION_REQUIRED_COLUMNS, "reviewed_by", "reviewed_at"]
ANNOTATION_STATUSES = ("pending", "approved", "rejected")
EVENT_CONTEXT_COLUMNS = [
    "event_id",
    "location_id",
    "city",
    "ward_no",
    "ward_name",
    "latitude",
    "longitude",
    "event_date",
    "flood_occurred",
    "flood_source",
]
DEFAULT_RECOMMENDATION_CATEGORIES = [
    "Drainage Improvement",
    "Rainwater Harvesting",
    "Retention Pond Development",
    "Green Infrastructure",
    "Natural Drainage Preservation",
    "Flood Mitigation Measures",
    "Further Hydrological Assessment",
]


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_event_records(path="data/master_training_dataset.csv"):
    """Load actual event features and reject malformed IDs or feature values."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Event dataset not found: {path}")
    events = pd.read_csv(
        path,
        dtype={"event_id": "string", "location_id": "string"},
        low_memory=False,
    )
    required = set(EVENT_CONTEXT_COLUMNS + MODEL_FEATURES)
    missing = sorted(required - set(events.columns))
    if missing:
        raise ValueError(f"Event dataset is missing required columns: {missing}")
    events["event_id"] = events["event_id"].str.strip()
    if events["event_id"].isna().any() or events["event_id"].eq("").any():
        raise ValueError("Event dataset contains empty event_id values.")
    if events["event_id"].duplicated().any():
        raise ValueError("Event dataset contains duplicate event_id values.")

    for feature in MODEL_FEATURES:
        original = events[feature]
        numeric = pd.to_numeric(original, errors="coerce")
        if (original.notna() & numeric.isna()).any():
            raise ValueError(f"Event feature {feature!r} contains non-numeric values.")
        if not np.isfinite(numeric.dropna().to_numpy(dtype=float)).all():
            raise ValueError(f"Event feature {feature!r} contains infinite values.")
        events[feature] = numeric
    return events


def load_category_config(path="data/recommendation_categories.json"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Recommendation category configuration not found: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    categories = config.get("categories")
    if not isinstance(categories, list) or not categories:
        raise ValueError("Category configuration must contain a non-empty categories list.")
    clean_categories = [str(category).strip() for category in categories]
    if any(not category for category in clean_categories):
        raise ValueError("Recommendation categories cannot be empty.")
    if len({category.casefold() for category in clean_categories}) != len(clean_categories):
        raise ValueError("Recommendation categories must be unique, ignoring case.")
    if not isinstance(config.get("allow_multiple_per_event"), bool):
        raise ValueError("Category configuration must declare allow_multiple_per_event.")
    config["categories"] = clean_categories
    config["expert_validated"] = bool(config.get("expert_validated", False))
    return config


def save_category_config(
    categories,
    allow_multiple_per_event,
    expert_validated,
    validated_by="",
    validation_evidence="",
    path="data/recommendation_categories.json",
):
    clean_categories = [str(category).strip() for category in categories]
    if not clean_categories or any(not category for category in clean_categories):
        raise ValueError("Provide at least one non-empty recommendation category.")
    if len({category.casefold() for category in clean_categories}) != len(clean_categories):
        raise ValueError("Recommendation categories must be unique, ignoring case.")
    if expert_validated and (not validated_by.strip() or not validation_evidence.strip()):
        raise ValueError("Expert name/ID and validation evidence are required to validate categories.")

    config = {
        "schema_version": "1.0.0",
        "categories": clean_categories,
        "allow_multiple_per_event": bool(allow_multiple_per_event),
        "expert_validated": bool(expert_validated),
        "validated_by": validated_by.strip() if expert_validated else "",
        "validated_at": utc_timestamp() if expert_validated else "",
        "validation_evidence": validation_evidence.strip() if expert_validated else "",
    }
    _atomic_write_json(path, config)
    return config


def load_annotation_records(path="data/recommendation_annotations.csv"):
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=ANNOTATION_COLUMNS).to_csv(path, index=False)
    annotations = pd.read_csv(path, dtype="string", keep_default_na=False)
    missing = sorted(set(ANNOTATION_REQUIRED_COLUMNS) - set(annotations.columns))
    if missing:
        raise ValueError(f"Annotation CSV is missing required columns: {missing}")
    for column in ANNOTATION_COLUMNS:
        if column not in annotations.columns:
            annotations[column] = ""
    return annotations[ANNOTATION_COLUMNS]


def validate_annotation_records(annotations, events, category_config):
    """Return actionable issues without mutating or silently dropping records."""
    issues = []
    missing_columns = sorted(set(ANNOTATION_REQUIRED_COLUMNS) - set(annotations.columns))
    if missing_columns:
        return [{"issue": "missing_columns", "count": len(missing_columns), "examples": missing_columns}]
    if annotations.empty:
        return issues

    known_event_ids = set(events["event_id"].astype(str))
    valid_categories = set(category_config["categories"])
    normalized = annotations.copy()
    for column in ANNOTATION_REQUIRED_COLUMNS:
        normalized[column] = normalized[column].astype("string").str.strip()
        missing_mask = normalized[column].eq("")
        if missing_mask.any():
            issues.append({
                "issue": f"empty_{column}",
                "count": int(missing_mask.sum()),
                "examples": normalized.loc[missing_mask, "event_id"].head(5).tolist(),
            })

    unknown_events = ~normalized["event_id"].isin(known_event_ids)
    if unknown_events.any():
        issues.append({
            "issue": "unknown_event_id",
            "count": int(unknown_events.sum()),
            "examples": normalized.loc[unknown_events, "event_id"].head(5).tolist(),
        })

    invalid_categories = ~normalized["recommendation_category"].isin(valid_categories)
    if invalid_categories.any():
        issues.append({
            "issue": "category_not_configured",
            "count": int(invalid_categories.sum()),
            "examples": normalized.loc[invalid_categories, "recommendation_category"].head(5).tolist(),
        })

    invalid_statuses = ~normalized["review_status"].str.casefold().isin(ANNOTATION_STATUSES)
    if invalid_statuses.any():
        issues.append({
            "issue": "invalid_review_status",
            "count": int(invalid_statuses.sum()),
            "examples": normalized.loc[invalid_statuses, "review_status"].head(5).tolist(),
        })

    duplicate_mask = normalized.duplicated(
        ["event_id", "recommendation_category"], keep=False
    )
    if duplicate_mask.any():
        issues.append({
            "issue": "duplicate_event_category",
            "count": int(duplicate_mask.sum()),
            "examples": normalized.loc[
                duplicate_mask, ["event_id", "recommendation_category"]
            ].head(5).to_dict("records"),
        })

    parsed_dates = pd.to_datetime(normalized["labelled_at"], errors="coerce", utc=True)
    invalid_dates = parsed_dates.isna() & normalized["labelled_at"].ne("")
    if invalid_dates.any():
        issues.append({
            "issue": "invalid_labelled_at",
            "count": int(invalid_dates.sum()),
            "examples": normalized.loc[invalid_dates, "event_id"].head(5).tolist(),
        })

    missing_annotators = normalized["annotated_by"].str.strip().eq("")
    if missing_annotators.any():
        issues.append({
            "issue": "missing_annotator",
            "count": int(missing_annotators.sum()),
            "examples": normalized.loc[missing_annotators, "event_id"].head(5).tolist(),
        })
    reviewed = normalized["review_status"].str.casefold().isin({"approved", "rejected"})
    missing_reviewers = reviewed & normalized["reviewed_by"].str.strip().eq("")
    if missing_reviewers.any():
        issues.append({
            "issue": "missing_reviewer",
            "count": int(missing_reviewers.sum()),
            "examples": normalized.loc[missing_reviewers, "event_id"].head(5).tolist(),
        })
    reviewed_dates = pd.to_datetime(normalized["reviewed_at"], errors="coerce", utc=True)
    invalid_reviewed_dates = reviewed & reviewed_dates.isna()
    if invalid_reviewed_dates.any():
        issues.append({
            "issue": "invalid_reviewed_at",
            "count": int(invalid_reviewed_dates.sum()),
            "examples": normalized.loc[invalid_reviewed_dates, "event_id"].head(5).tolist(),
        })

    if not category_config["allow_multiple_per_event"]:
        multiple = normalized.groupby("event_id")["recommendation_category"].nunique()
        multiple = multiple[multiple > 1]
        if not multiple.empty:
            issues.append({
                "issue": "multiple_categories_not_allowed",
                "count": int(len(multiple)),
                "examples": multiple.index[:5].tolist(),
            })
    if not category_config["expert_validated"] and (normalized["review_status"].str.casefold() == "approved").any():
        issues.append({
            "issue": "approved_labels_without_validated_categories",
            "count": int((normalized["review_status"].str.casefold() == "approved").sum()),
            "examples": [],
        })
    return issues


def summarize_annotations(events, annotations, categories):
    status = annotations.get("review_status", pd.Series(dtype="string")).astype(str).str.casefold()
    distribution = []
    for category in categories:
        category_rows = annotations[
            annotations.get(
                "recommendation_category", pd.Series(dtype="string")
            ).astype(str).eq(category)
        ] if not annotations.empty else annotations
        distribution.append({
            "Category": category,
            "Total": int(len(category_rows)),
            "Approved": int((status.loc[category_rows.index] == "approved").sum()) if len(category_rows) else 0,
            "Pending": int((status.loc[category_rows.index] == "pending").sum()) if len(category_rows) else 0,
            "Rejected": int((status.loc[category_rows.index] == "rejected").sum()) if len(category_rows) else 0,
        })
    annotated_ids = (
        annotations.get("event_id", pd.Series(dtype="string")).astype(str).str.strip()
    ) if not annotations.empty else pd.Series(dtype="string")
    return {
        "available_events": int(len(events)),
        "annotated_events": int(annotated_ids[annotated_ids.ne("")].nunique()),
        "annotation_records": int(len(annotations)),
        "approved_annotations": int((status == "approved").sum()),
        "pending_annotations": int((status == "pending").sum()),
        "rejected_annotations": int((status == "rejected").sum()),
        "category_distribution": pd.DataFrame(distribution),
    }


def add_annotation(
    event_id,
    recommendation_category,
    annotation_source,
    evidence_reference,
    annotated_by,
    events,
    category_config,
    annotations_path="data/recommendation_annotations.csv",
):
    values = {
        "event_id": str(event_id).strip(),
        "recommendation_category": str(recommendation_category).strip(),
        "annotation_source": str(annotation_source).strip(),
        "evidence_reference": str(evidence_reference).strip(),
        "annotated_by": str(annotated_by).strip(),
    }
    empty = [name for name, value in values.items() if not value]
    if empty:
        raise ValueError(f"Required annotation values are empty: {empty}")
    if not category_config["expert_validated"]:
        raise ValueError("Recommendation categories must be expert-validated before annotation.")
    if values["event_id"] not in set(events["event_id"].astype(str)):
        raise ValueError(f"Unknown event_id: {values['event_id']}")
    if values["recommendation_category"] not in category_config["categories"]:
        raise ValueError("Recommendation category is not in the expert-validated category list.")

    annotations = load_annotation_records(annotations_path)
    event_rows = annotations[annotations["event_id"].eq(values["event_id"])]
    if event_rows["recommendation_category"].eq(values["recommendation_category"]).any():
        raise ValueError("This event/category annotation already exists.")
    if not category_config["allow_multiple_per_event"] and not event_rows.empty:
        raise ValueError("Multiple recommendations for this event are disabled by category policy.")

    row = {column: "" for column in ANNOTATION_COLUMNS}
    row.update(values)
    row["review_status"] = "pending"
    row["labelled_at"] = utc_timestamp()
    annotations = pd.concat([annotations, pd.DataFrame([row])], ignore_index=True)
    _atomic_write_csv(annotations_path, annotations)
    return row


def set_annotation_status(
    event_id,
    recommendation_category,
    status,
    reviewer_id,
    category_config,
    annotations_path="data/recommendation_annotations.csv",
    events=None,
):
    status = str(status).strip().casefold()
    if status not in {"approved", "rejected"}:
        raise ValueError("Review action must be approved or rejected.")
    reviewer_id = str(reviewer_id).strip()
    if not reviewer_id:
        raise ValueError("Reviewer name or ID is required.")
    if status == "approved" and not category_config["expert_validated"]:
        raise ValueError("Recommendation categories must be expert-validated before approval.")

    annotations = load_annotation_records(annotations_path)
    match = (
        annotations["event_id"].eq(str(event_id))
        & annotations["recommendation_category"].eq(str(recommendation_category))
    )
    if int(match.sum()) != 1:
        raise ValueError("Expected exactly one matching event/category annotation.")
    annotation = annotations.loc[match].iloc[0]
    if annotation["review_status"].casefold() != "pending":
        raise ValueError("Only pending annotations can be approved or rejected.")
    if status == "approved":
        if not category_config["expert_validated"]:
            raise ValueError("Recommendation categories must be expert-validated before approval.")
        if annotation["recommendation_category"] not in category_config["categories"]:
            raise ValueError("Annotation category is not in the expert-validated category list.")
        required_evidence = [
            "event_id", "recommendation_category", "annotation_source",
            "evidence_reference", "labelled_at", "annotated_by",
        ]
        missing_evidence = [
            field for field in required_evidence if not str(annotation[field]).strip()
        ]
        if missing_evidence:
            raise ValueError(f"Annotation cannot be approved; required fields are empty: {missing_evidence}")
        if pd.isna(pd.to_datetime(annotation["labelled_at"], errors="coerce", utc=True)):
            raise ValueError("Annotation cannot be approved; labelled_at is not a valid date/time.")
        if events is not None and annotation["event_id"] not in set(events["event_id"].astype(str)):
            raise ValueError("Annotation cannot be approved; event_id is not present in the event dataset.")
    annotations.loc[match, "review_status"] = status
    annotations.loc[match, "reviewed_by"] = reviewer_id
    annotations.loc[match, "reviewed_at"] = utc_timestamp()
    _atomic_write_csv(annotations_path, annotations)


def _atomic_write_csv(path, dataframe):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    dataframe.reindex(columns=ANNOTATION_COLUMNS).to_csv(temp_path, index=False)
    temp_path.replace(path)


def _atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp_path.replace(path)