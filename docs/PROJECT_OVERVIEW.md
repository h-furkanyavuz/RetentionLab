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
| **Labelled hooks (classifier)** | **336** | **400** | **736** |
| Median APV (middle 50 %) | 95.9 % (87.0–107.0) | 88.0 % (83.4–92.8) | |
| Median duration (middle 50 %) | 30 s (22–39) | 31 s (28–35) | |

APV above 100 % is normal for Shorts because viewers replay them.

The classifier uses 52 fewer hooks than the regressor: 48 hooks flagged *No Verbal Gap* have no primary category, and
4 hooks on which the two human annotators disagreed are left out.

### Labelled hooks per category

| Category | English | Turkish | Total |
|---|---|---|---|
| Emotional / Heartwarming Curiosity | 48 | 0 | 48 |
| Heartbreaking / Sadness Curiosity | 33 | 0 | 33 |
| Danger / Threat Curiosity | 11 | 4 | 15 |
| Shock / Twist Curiosity | 32 | 26 | 58 |
| Lesson / Practical Takeaway | 18 | 34 | 52 |
| Mystery / Hidden Information | 52 | 282 | 334 |
| Anticipation / Reveal Curiosity | 142 | 54 | 196 |

## 4. Methodology

### Annotation

* **Codebook v1.0a** defines the seven primary categories above, applied in a fixed decision order, and eight
  secondary tags. *No Verbal Gap* is a quality-control flag, not an eighth category.
* **AI-assisted first pass.** Claude applied the codebook to all 788 hooks. These are preliminary working labels,
  not ground truth.
* **Human validation.** Both team members labelled the same sample of 20 hooks (10 English, 10 Turkish).
* **Training labels.** 720 labels come from the AI-assisted pass. For the 16 validation hooks on which both
  annotators agreed, the human label is used instead.

### Modelling

* **Inputs** are hook text and planned duration only. An allow-list in `src/config.py` makes training fail if a
  post-publication metric such as views, watch time or likes is used as an input.
* **Evaluation** is done separately per system: a grouped, stratified hold-out of about 20 % that is never used for
  model selection, and grouped 5-fold cross-validation on the rest. Related videos (re-uploads, probable re-uploads
  and identical hook texts) always stay on the same side of a split.
* **Classifier.** 13 candidates per system, selected by cross-validated macro-F1: a majority baseline, TF-IDF with
  logistic regression, and TF-IDF with Complement Naive Bayes. Both systems selected word and character TF-IDF with
  class-balanced logistic regression.
* **APV regressor.** A mean baseline, Ridge regression on a duration spline, Ridge with hook text added, and random
  forests with and without text. The simplest model within one standard error of the best is selected. In both
  systems this is Ridge regression on duration only.

## 5. Human validation results

| Sample | n | Raw agreement | Cohen's κ | 95 % CI |
|---|---|---|---|---|
| Combined | 20 | 80 % | 0.758 | 0.517–0.938 |
| English | 10 | 80 % | 0.730 | 0.333–1.000 |
| Turkish | 10 | 80 % | 0.747 | 0.425–1.000 |

The combined point estimate is above the project target of 0.70, but the sample is small and the confidence interval
is wide. This is a preliminary pilot estimate, not established reliability. The AI-assisted labels match the human
label on 69 % of the 16 hooks where both annotators agree.

Details: [HUMAN_VALIDATION_RESULTS.md](HUMAN_VALIDATION_RESULTS.md).

## 6. Model evaluation (hold-out test)

**Hook category**

| System | Test hooks | Categories covered | Accuracy | Macro-F1 | Majority baseline (accuracy / macro-F1) |
|---|---|---|---|---|---|
| Turkish | 80 | 5 of 7 | 72.5 % | 0.47 | 70.0 % / 0.16 |
| English | 67 | 7 of 7 | 46.3 % | 0.50 | 41.8 % / 0.08 |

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
  ground truth. When retrained without the validation hooks, the classifiers matched the human consensus on 3 of 8
  Turkish and 4 of 8 English hooks.
* **Missing Turkish categories.** The Turkish data contain no Heartwarming or Sadness hooks, so the Turkish system
  cannot predict them. The app marks them "no data".
* **Small and imbalanced data.** Mystery is about 70 % of the Turkish labels. Danger has only 15 examples overall.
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

* a larger human-validated sample;
* video upload, automatic transcription and hook-boundary detection;
* visual and audio hook features;
* more channels, so that language can be separated from niche.
