# RetentionLab

**Data-Driven Hook Analysis and Viewer Retention Prediction for Short-Form Video Content**
CSE 491 Senior Design Project, Akdeniz University, Department of Computer Engineering.
Team: Hüseyin Furkan Yavuz, Yağız Ömür Arık. Supervisor: Dr. Öğr. Üyesi Murat Ak.

RetentionLab is a Streamlit MVP made of **two independent prediction systems under one interface**:

| Audience mode | Trained on | Models |
|---|---|---|
| **Turkish / Turkish Audience** | Turkish channel only: 411 hooks (397 with a category label) | Turkish hook-category classifier + Turkish APV regressor |
| **English / Global Audience** | English channel only: 377 hooks (335 with a category label) | English hook-category classifier + English APV regressor |

The two datasets are never combined. Each system has its own preprocessing (Turkish-aware lower-casing for TR),
its own TF-IDF vocabulary and its own fitted pipelines. The audience the user selects decides which system answers.

The creator picks the audience, then enters a proposed **hook text** (in its original language) and the planned
**video duration**. The app returns:

* the **predicted primary hook category**, using the project's 7-category codebook (v1.0a), with model confidence
  and the words that drove the prediction;
* an **estimated Average Percentage Viewed (APV)**, with a typical error range and a comparison to that audience's
  reference channel.

These are estimates from one channel's history per audience, not guarantees for a new video.

## Results at a glance (grouped hold-out test, per system)

| System | Classifier: accuracy / macro-F1 | Majority baseline | APV: MAE / R² | Mean baseline MAE |
|---|---|---|---|---|
| Turkish / Turkish Audience | 73.8 % / 0.35 (5 categories) | 70.0 % / 0.16 | 4.9 pts / 0.40 | 6.1 pts |
| English / Global Audience | 44.8 % / 0.46 (7 categories) | 41.8 % / 0.08 | 6.9 pts / 0.59 | 11.6 pts |

Human validation (A vs B, 20 hooks, corrected sheets of 29 Dec 2026): Cohen's κ 0.54 (95 % CI 0.26–0.76), 60 % raw
agreement. This is below the protocol's 0.60 threshold, so the codebook is not validated yet. The figures from the
first submission (κ 0.76) are superseded: the first B sheet had inherited fields from sheet A.

Important caveats:
* **The Turkish data contain no Heartwarming or Sadness hooks**, so the Turkish classifier cannot predict those
  two categories. The app still lists all seven categories and marks those two as "no data".
* In both systems, adding hook wording did not improve the APV error beyond one standard error, so the selected
  APV models use duration only.
* The classifiers are trained mostly on preliminary AI-assisted labels (720 of 732; 12 are human consensus labels).
* Classifier selection is not stable: the best candidates differ by less than 0.01 in cross-validated macro-F1,
  and the selected candidate changed in both systems when the corrected validation labels were applied.

Details: [`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md), [`docs/MODEL_RESULTS.md`](docs/MODEL_RESULTS.md),
[`docs/HUMAN_VALIDATION_RESULTS.md`](docs/HUMAN_VALIDATION_RESULTS.md).

## Repository layout

```
app/
  app.py               Streamlit entry point
  ui/                  pages (analyzer, performance, dataset, about), components, styles
src/
  config.py            paths, seed, leakage allow-list
  data/                taxonomy (codebook v1.0a), loaders, split grouping, model-table builder
  analysis/            inter-annotator agreement, descriptive statistics
  models/              per-language text features, splits, classification, regression, artifacts,
                       prediction API (routes each request to the TR or EN system)
  visualization/       Plotly charts and theme used by the app
scripts/               import_research_data, prepare_data, compute_agreement, train_models, report
tests/                 pytest suite (data- and model-dependent tests skip when those files are absent)
docs/                  project overview, model results, human-validation results (aggregate only)
data/                  local only, git-ignored: see data/README.md
models/, reports/      generated, git-ignored
```

## Setup

Python 3.12 is the tested version.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt     # runtime + pytest
# exact versions used for the reported results: pip install -r requirements-lock.txt
```

## Reproduce the pipeline

The research data are private and are **not** in this repository. Run every command from the repository root.

```bash
# 1. Copy the five research files into data/raw/ (read-only copy, with SHA-256 manifest).
#    The validation sheets are stored as *_corrected.xlsx; the first submissions in data/raw are never overwritten.
python -m scripts.import_research_data --source "<path to the research folder>"

# 2. Build the modelling table (data/processed/)
python -m scripts.prepare_data

# 3. Inter-annotator agreement (docs/HUMAN_VALIDATION_RESULTS.md + reports/validation/)
python -m scripts.compute_agreement

# 4. Train, evaluate and save both systems (models/artifacts/TR, models/artifacts/EN,
#    docs/MODEL_RESULTS.md, reports/figures/)
python -m scripts.train_models
```

Training takes about 20 seconds on a laptop. All randomness uses the seed `20261210` from `src/config.py`.
On Windows consoles, add `-X utf8` (for example `python -X utf8 -m scripts.train_models`) if Turkish characters
cause a `UnicodeEncodeError`.

## Run the app

```bash
streamlit run app/app.py
```

The app opens at http://localhost:8501. Without trained artifacts it shows the setup commands instead.

## Tests

```bash
python -m pytest
```

There are 46 tests, including checks that the two systems share no data, vectorizer or fitted model, and that the
selected audience alone decides which models answer. On a fresh clone, without the private data or models, the
19 data- and model-dependent tests are skipped and the other 27 run.

## Data protection

* `data/`, `models/`, `reports/`, `*.xlsx` and `*.csv` are git-ignored. Workbooks, transcripts, video-level
  tables, trained models and figures derived from channel data stay on the team's machines.
* Committed documents contain aggregate statistics only. Item-level validation details (video IDs, verbatim hooks)
  are written to `reports/validation/` (local).
* Model inputs are restricted to hook text and duration. `src/config.py` enforces this with an allow-list, and
  training fails if a post-publication metric is used.
