# RetentionLab: Project Overview

**Data-Driven Hook Analysis and Viewer Retention Prediction for Short-Form Video Content**

| | |
|---|---|
| Course | CSE 491 Senior Design Project |
| Institution | Akdeniz University, Department of Computer Engineering |
| Team | Hüseyin Furkan Yavuz, Yağız Ömür Arık |
| Supervisor | Dr. Öğr. Üyesi Murat Ak |

This document contains aggregate results only. The research data are private and are not part of this repository.

## 1. Purpose

The hook is the opening narration of a short-form video. RetentionLab takes a proposed hook and a planned video
duration, before anything is published, and returns:

* the hook's **primary category** under the project's seven-category codebook, with the model's confidence;
* an **estimated Average Percentage Viewed (APV)** with a typical error range.

It is a research MVP. Its outputs are estimates based on one channel's history per audience, not guarantees.

## 2. Two independent systems

| Audience mode | Trained on | Models |
|---|---|---|
| Turkish / Turkish Audience | Turkish channel only | Hook-category classifier and APV regressor |
| English / Global Audience | English channel only | Hook-category classifier and APV regressor |

The two datasets are never combined. Each system has its own text preprocessing (Turkish-aware lower-casing for
Turkish), its own TF-IDF vocabulary and its own fitted models. The selected audience alone decides which system
answers. Hook text is never translated.

## 3. Dataset

The data are YouTube Studio exports from two YouTube Shorts channels, one per language. The hook text was extracted
from each video's opening narration, and speech-recognition errors were reviewed by hand.

| | English | Turkish | Total |
|---|---|---|---|
| Videos in the exports | 380 | 435 | 815 |
| Excluded: no usable hook text | 3 | 24 | 27 |
| **Usable hooks (APV regression)** | **377** | **411** | **788** |
| **Labelled hooks (classifier)** | **335** | **397** | **732** |
| Median APV (middle 50 %) | 95.9 % (87.0–107.0) | 88.0 % (83.4–92.8) | |
| Median duration (middle 50 %) | 30 s (22–39) | 31 s (28–35) | |

APV above 100 % is normal for Shorts because viewers replay them.

The classifier uses 56 fewer hooks than the regressor: 48 hooks flagged *No Verbal Gap* have no primary category, and
8 hooks on which the two human annotators disagreed are left out until they are adjudicated.

### Labelled hooks per category

| Category | English | Turkish | Total |
|---|---|---|---|
| Emotional / Heartwarming Curiosity | 47 | 0 | 47 |
| Heartbreaking / Sadness Curiosity | 33 | 0 | 33 |
| Danger / Threat Curiosity | 11 | 3 | 14 |
| Shock / Twist Curiosity | 32 | 26 | 58 |
| Lesson / Practical Takeaway | 18 | 35 | 53 |
| Mystery / Hidden Information | 52 | 281 | 333 |
| Anticipation / Reveal Curiosity | 142 | 52 | 194 |

## 4. Methodology

### Annotation

* **Codebook v1.0a** defines the seven primary categories above, applied in a fixed decision order, and eight
  secondary tags. *No Verbal Gap* is a quality-control flag, not an eighth category.
* **AI-assisted first pass.** Claude applied the codebook to all 788 hooks. These are preliminary working labels,
  not ground truth.
* **Human validation.** Both team members labelled the same sample of 20 hooks (10 English, 10 Turkish). The first
  B sheet (10 Dec 2026) had been started from a copy of sheet A and inherited A's secondary fields, so annotator B
  repeated the annotation. The corrected sheets (29 Dec 2026) replace the first submission, which is kept in
  `data/raw` as evidence and is not used.
* **Training labels.** 720 labels come from the AI-assisted pass. For the 12 validation hooks on which both
  annotators agreed, the human label is used instead. The 8 hooks on which they disagreed are not adjudicated and
  are left out.

### Modelling

* **Inputs** are hook text and planned duration only. An allow-list in `src/config.py` makes training fail if a
  post-publication metric such as views, watch time or likes is used as an input.
* **Evaluation** is done separately per system: a grouped, stratified hold-out of about 20 % that is never used for
  model selection, and grouped 5-fold cross-validation on the rest. Related videos (re-uploads, probable re-uploads
  and identical hook texts) always stay on the same side of a split.
* **Classifier.** 13 candidates per system, selected by cross-validated macro-F1: a majority baseline, TF-IDF with
  logistic regression, and TF-IDF with Complement Naive Bayes. With the corrected labels the Turkish system selects
  word and character TF-IDF with Complement Naive Bayes, and the English system selects word TF-IDF with
  class-balanced logistic regression. The leading candidates differ by less than 0.01 in cross-validated macro-F1,
  and both selections changed when four training rows changed, so the choice between them is not stable.
* **APV regressor.** A mean baseline, Ridge regression on a duration spline, Ridge with hook text added, and random
  forests with and without text. The simplest model within one standard error of the best is selected. In both
  systems this is Ridge regression on duration only.

## 5. Human validation results

| Sample | n | Raw agreement | Cohen's κ | 95 % CI |
|---|---|---|---|---|
| Combined | 20 | 60 % | 0.536 | 0.261–0.762 |
| English | 10 | 70 % | 0.620 | 0.250–0.869 |
| Turkish | 10 | 50 % | 0.405 | 0.070–0.740 |

These figures come from the corrected sheets. The combined estimate is below the protocol's 0.60 threshold, so the
codebook is not validated: the category definitions or decision rules have to be revised and another validation
round run. The sample is small and the interval is wide. Annotator B's corrected sheet is a repeat annotation of the
same 20 hooks, not a fresh validation sample; during the repeat he did not see annotator A's primary categories or
the AI-assisted draft labels. A fresh, larger blind round on new hooks is planned for CSE 492. The eight
disagreements are not adjudicated. The first
submission gave κ = 0.758 (80 %); that value is superseded and must not be cited as reliability. The AI-assisted
labels match the human label on 11 of the 12 hooks where both annotators agree.

Details: [HUMAN_VALIDATION_RESULTS.md](HUMAN_VALIDATION_RESULTS.md).

## 6. Model evaluation (hold-out test)

**Hook category**

| System | Test hooks | Categories covered | Accuracy | Macro-F1 | Majority baseline (accuracy / macro-F1) |
|---|---|---|---|---|---|
| Turkish | 80 | 5 of 7 | 73.8 % | 0.35 | 70.0 % / 0.16 |
| English | 67 | 7 of 7 | 44.8 % | 0.46 | 41.8 % / 0.08 |

**APV**

| System | Test videos | MAE | RMSE | R² | Mean-baseline MAE | Coverage of the ~80 % range |
|---|---|---|---|---|---|---|
| Turkish | 83 | 4.9 pts | 6.2 | 0.40 | 6.1 pts | 82 % |
| English | 76 | 6.9 pts | 8.9 | 0.59 | 11.6 pts | 83 % |

* Accuracy is close to the majority baseline in both systems. The gain is mainly in macro-F1, which weights all
  categories equally.
* APV falls as duration increases (Spearman ρ: English −0.83, Turkish −0.58).
* Adding hook wording did not improve the cross-validated APV error by more than one standard error in either system.
  The APV estimate therefore depends on duration, not on the hook text.

Details: [MODEL_RESULTS.md](MODEL_RESULTS.md).

## 7. Limitations

* **One channel per language.** Language, niche and channel cannot be separated, and results may not transfer to
  other channels.
* **Mostly AI-assisted labels.** Classifier scores measure agreement with working labels, not with validated human
  ground truth. When retrained without the validation hooks, the classifiers matched the human consensus on 2 of 5
  Turkish and 4 of 7 English hooks.
* **Reliability not established.** Inter-annotator agreement on the 20-hook sample is κ = 0.54, below the
  protocol's threshold.
* **Missing Turkish categories.** The Turkish data contain no Heartwarming or Sadness hooks, so the Turkish system
  cannot predict them. The app marks them "no data".
* **Small and imbalanced data.** Mystery is about 70 % of the Turkish labels. Danger has only 14 examples overall
  (3 Turkish). The Turkish hold-out set contains no Danger hook, and on that set the Turkish classifier recognised
  none of the Twist or Anticipation hooks.
* **No Verbal Gap is not detected.** The classifier always returns one of the categories it was trained on.
* **Observational data.** APV also depends on visuals, sound, topic and distribution, which are not modelled. The
  results are associations, not causal effects.

## 8. Application architecture

```
Streamlit UI (app/)
   │  audience, hook text, duration
   ▼
Prediction API (src/models/predict.py): validates the input and routes it by audience
   ├── TR system: Turkish classifier + Turkish APV regressor
   └── EN system: English classifier + English APV regressor
```

| Component | Role |
|---|---|
| `app/` | Streamlit pages: Hook Analyzer, Model Performance, Dataset & Validation, About & Limitations |
| `src/data/` | Codebook constants, data loaders, split grouping, modelling-table builder |
| `src/models/` | Text features, splits, training, evaluation, saved-model handling, prediction API |
| `src/analysis/`, `src/visualization/` | Agreement and descriptive statistics; charts |
| `scripts/` | Pipeline: import data, prepare data, compute agreement, train models |
| `tests/` | Automated tests, including checks that the two systems stay separate |

The app runs locally and uses only locally trained models. Data, trained models and generated reports are
git-ignored, so a fresh clone shows setup instructions instead of predictions. Setup steps are in the
[README](../README.md).

## 9. Future work (CSE 492)

These features are **not** part of the current MVP:

* adjudication of the open disagreements, a codebook revision and a larger, blind validation round (the protocol
  specifies 120 new hooks, 60 per language, followed by a 40-hook confirmation round);
* a larger research dataset, in particular Turkish hooks in the Heartwarming, Sadness and Danger categories and
  further channels and niches;
* video upload, automatic transcription and hook-boundary detection;
* visual and audio hook features;
* more channels, so that language can be separated from niche.
