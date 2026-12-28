# Recommendation Label Data Preparation

## Current data audit

The root project has a 6,438-row `data/master_training_dataset.csv` with 25 columns. Its target is `flood_occurred` (5,613 zero / 825 one); it has no recommendation, intervention, mitigation, or action label. The other project CSVs likewise contain flood outcomes or location/weather data, not recommendation targets. The nested `sponge_real/` data tree contains duplicate copies of those datasets.

The master dataset has all 15 features consumed by `risk_model.MODEL_FEATURES`: five rainfall windows (`rainfall_1h`, `rainfall_6h`, `rainfall_24h`, `rainfall_48h`, `rainfall_72h`) and ten terrain/drainage/land-cover measurements. The app produces `flood_probability` after inference and derives a risk tier from it, but neither value is stored in this training dataset. Do not use `flood_occurred` as a recommendation label or feature.

The existing flood dataset is not a recommendation-label source. In addition, `build_real_dataset.py` assigns some `flood_occurred` values using hydrological threshold rules when event observations are absent. Those rows still do not identify an expert-selected mitigation action.

## Required expert/historical annotations

The root Streamlit app now has an **Expert Annotations** navigation item. The workspace is locked unless `SPONGEX_ANNOTATOR_PASSWORD` is configured in the server environment or Streamlit secrets. This is a shared-password gate, not an identity provider; deploy it only behind trusted network access and TLS, and use a managed secrets mechanism in hosted environments.

For local PowerShell use, set a private password in the server process environment before launch (do not commit it):

```powershell
$env:SPONGEX_ANNOTATOR_PASSWORD = "<private reviewer password>"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8501
```

The workspace shows event ID, location and coordinates, source, event date, all available rainfall and physical features, recorded flood outcome, and a flood-model score when inference succeeds. The model score and flood outcome are explicitly context only; neither is written as the recommendation target.

Prepare `data/recommendation_annotations.csv` in long form, with one row per reviewed action label. The app writes the required label fields plus reviewer audit fields:

| Column | Requirement |
| --- | --- |
| `event_id` | Exact ID from `master_training_dataset.csv`; each ID must refer to the location and rainfall scenario being labeled. |
| `recommendation_category` | Category exactly as recorded by an expert or a historical approved plan. The pipeline does not provide or invent a category list. |
| `annotation_source` | Provenance, such as a named municipal plan or expert review process. |
| `evidence_reference` | Report, plan, case, or review record supporting the label. |
| `review_status` | `approved` for labels that may be used. Other statuses are excluded. |
| `labelled_at` | Parseable annotation date or timestamp. |
| `annotated_by` | Authorized reviewer who submitted the pending annotation. |
| `reviewed_by` | Authorized reviewer who approved or rejected it. Required for approved labels. |
| `reviewed_at` | Parseable approval/rejection timestamp. Required for approved labels. |

The proposed categories are stored in `data/recommendation_categories.json` as **unvalidated** examples. An authorized domain expert must edit/review the category set and save its validation evidence in the UI before labels can be created or approved. Multiple categories per event are disabled by default; the reviewer must explicitly enable that policy if the expert annotation standard supports it. The app prevents duplicate event/category rows and, when multiple labels are disabled, prevents more than one category for the same event.

Annotations are first saved as pending. A reviewer can approve or reject pending records; only approved records with review identity and timestamps can pass into prepared training data. Labels must reflect an expert-reviewed or historical action for that event, not the action emitted by the current rule-based module. Keep adjudication and source records so ambiguous or conflicting labels can be resolved before training.

The workspace summary reports available events, distinct annotated events, annotation-record counts by review status, category distribution, and validation issues such as unknown IDs, invalid categories/statuses, duplicate event/category rows, incomplete evidence, and incompatible multiple-label records.

## Preparation command

After the annotation file exists, run from the project root:

```powershell
.\.venv\Scripts\python.exe prepare_recommendation_dataset.py
```

The script joins by `event_id`, requires an expert-validated category configuration and approved reviewer audit fields, keeps the existing 15 model input features, stores category labels as a JSON list, and writes:

- `data/recommendation_training_dataset.csv`
- `data/recommendation_training_metadata.json`

It rejects unknown event IDs, duplicate event/category labels, malformed numeric features, and missing approved-label provenance. Missing feature values are preserved and counted in metadata for a future train-only imputation pipeline. It never derives labels from rules or flood outcomes, and it never trains a model. Use `--overwrite` only to intentionally replace prepared outputs.

Identifiers and `flood_occurred` are excluded from the prepared model data. Use the `location_id`/`city` trace fields only for group-aware split design, not as ordinary model features. Keep all rows for a location (or city, when appropriate) together during evaluation to reduce spatial leakage. Handle one-category-per-sample data as multiclass and multiple categories per sample as multi-label after reviewing the prepared label counts.

`flood_probability` and risk classification cannot currently be added from the master file. If they are included in a future recommendation model, generate them out-of-fold using spatial or temporal splits of the flood model; do not score training rows with a flood model trained on those same rows. The live app should only be switched to a recommendation model after this labeled dataset exists, validation on held-out locations/events is complete, and a persisted artifact has been evaluated. Until then, the current dashboard behavior remains unchanged.