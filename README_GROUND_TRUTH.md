# AI vs Human Writing Detector — reproduced repository results

This supplemental document records results from the checked-in training implementation and dataset. The existing README remains unchanged.

## What is implemented

`src/train.py` trains an XGBoost binary classifier wrapped with the preprocessing pipeline in `src/preprocess.py`. The pipeline removes exact duplicate records, drops the student ID field, imputes/scales numeric fields, encodes categorical fields, and creates engineered features. Training uses an 80/20 stratified split and reports stratified five-fold CV over the training portion before evaluating the held-out test portion.

The tracked CSV has **10,200 rows and 20 columns**. The preprocessing code removes **200 exact duplicate rows**, leaving **10,000 rows** and **18 predictive feature columns** after removing the identifier and target. The cleaned target counts are 8,552 human (0) and 1,448 AI-assisted (1).

## Reproduced metrics

I ran the checked-in command with the tracked dataset and wrote the generated artifact to a temporary path so the tracked model file was not changed:

```bash
python -m src.train data/ai_writing_detection_dataset.csv /tmp/writing-detection-pipeline.pkl
```

| Evaluation | ROC-AUC | Macro F1 | Macro precision | Macro recall | Accuracy |
|---|---:|---:|---:|---:|---:|
| 5-fold CV mean on training split | 1.0000 | 0.9995 | 0.9995 | 0.9995 | 0.9998 |
| Held-out split (2,000 rows) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

These are reproducible results for this dataset and this split/seed, not evidence of equivalent performance on independently collected writing. The dataset contains behavioral telemetry and has a substantial class imbalance; dataset-specific shortcuts, collection artifacts, and overlap in source or generation patterns may inflate scores. The high values should be treated as a reason to perform external validation, not as proof that the detector can reliably identify authorship.

Before making claims about real-world AI-writing detection, evaluate on a separately sourced and independently labeled dataset, split by source/author where possible, report class-specific metrics and uncertainty, and assess false accusations. A detector score must not be used as proof of authorship or misconduct.

## Test evidence

The repository has **36 tests**. Running `python -m pytest -q` in an environment installed from `requirements.txt` completed with **36 passed**. Those tests cover preprocessing, training serialization/prediction behavior, and API responses; they are not a second independent performance benchmark. The tracked `models/pipeline.pkl` also loads with scikit-learn version warnings when the installed version differs from the version used to serialize it.

## Reproduce locally

```bash
python -m pip install -r requirements.txt
python -m src.train data/ai_writing_detection_dataset.csv models/pipeline.pkl
python -m pytest -q
```

The training command overwrites the configured model artifact. Use a temporary output path if you only want to inspect results.
