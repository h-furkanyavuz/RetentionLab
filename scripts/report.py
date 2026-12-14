"""Static figures (reports/figures, git-ignored) and docs/MODEL_RESULTS.md (metrics only).

Both are written per language system (TR, EN); metrics are never pooled across systems.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.visualization.theme import (  # noqa: E402
    BLUE_RAMP,
    GRID,
    MARKET_COLORS,
    SHORT_LABELS,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)

SYSTEM_TITLES = {"TR": "Turkish / Turkish audience", "EN": "English / Global audience"}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def write_figures(results: dict) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", [SURFACE] + BLUE_RAMP)
    for market, r in results.items():
        cls, reg = r["cls"], r["reg"]
        # Confusion matrix (out-of-fold over this system's hooks), row-normalised.
        cm = cls.oof_confusion
        norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
        fig, ax = plt.subplots(figsize=(7, 5.8), dpi=150)
        ax.imshow(norm.values, cmap=cmap, vmin=0, vmax=1)
        labels = [SHORT_LABELS[c] for c in cm.index]
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                v = int(cm.values[i, j])
                if v:
                    ax.text(j, i, v, ha="center", va="center", fontsize=8,
                            color="white" if norm.values[i, j] > 0.55 else TEXT_PRIMARY)
        ax.set_xlabel("Predicted", color=TEXT_SECONDARY)
        ax.set_ylabel("Working label", color=TEXT_SECONDARY)
        ax.set_title(f"{SYSTEM_TITLES[market]}: hook category, out-of-fold confusion",
                     fontsize=10, color=TEXT_PRIMARY, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        fig.tight_layout()
        fig.savefig(config.FIGURES_DIR / f"{market}_classification_confusion_oof.png")
        plt.close(fig)

        # Actual vs predicted APV on this system's hold-out test set.
        tp = reg.test_predictions
        fig, ax = plt.subplots(figsize=(6, 5.4), dpi=150)
        _style(ax)
        lo = float(min(tp["apv"].min(), tp["pred"].min())) - 5
        hi = float(max(tp["apv"].max(), tp["pred"].max())) + 5
        ax.plot([lo, hi], [lo, hi], color=TEXT_SECONDARY, linewidth=1, label="Perfect prediction")
        ax.scatter(tp["pred"], tp["apv"], s=22, color=MARKET_COLORS[market], alpha=0.85, edgecolor=SURFACE,
                   linewidth=0.8, label=f"Hold-out videos (n={len(tp)})")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Predicted APV (%)", color=TEXT_SECONDARY)
        ax.set_ylabel("Actual APV (%)", color=TEXT_SECONDARY)
        ax.set_title(f"{SYSTEM_TITLES[market]}: APV hold-out ({reg.selected})", fontsize=9,
                     color=TEXT_PRIMARY, loc="left")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(config.FIGURES_DIR / f"{market}_regression_actual_vs_predicted_test.png")
        plt.close(fig)


def _pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def _f(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _classifier_section(market: str, cm: dict) -> list:
    L = [f"### {market} · Hook category classifier", "",
         f"**Selected:** `{cm['selected_model']}` (highest grouped-CV macro-F1 among non-baseline candidates). "
         f"Trained on {cm['split']['total']} {SYSTEM_TITLES[market].split(' /')[0]} hooks only.", ""]
    if cm["unsupported_labels"]:
        L += [f"**Categories with no training examples in this language (cannot be predicted):** "
              f"{', '.join(cm['unsupported_labels'])}. Macro-F1 below is averaged over the "
              f"{len(cm['supported_labels'])} categories present.", ""]
    L += ["| Evaluation | n | Accuracy | Macro F1 | Balanced acc. | Weighted F1 |", "|---|---|---|---|---|---|"]
    for name, m in [("Hold-out test", cm["test"]), ("Out-of-fold (all labelled hooks)", cm["oof"])]:
        L.append(f"| {name} | {m['n']} | {_pct(m['accuracy'])} | {_f(m['macro_f1'])} | "
                 f"{_pct(m['balanced_accuracy'])} | {_f(m['weighted_f1'])} |")
    base = next(r for r in cm["test_all_candidates"] if r["model"] == "majority_class")
    L.append(f"| Majority-class baseline (test) | {base['n']} | {_pct(base['accuracy'])} | {_f(base['macro_f1'])} | "
             f"{_pct(base['balanced_accuracy'])} | {_f(base['weighted_f1'])} |")
    L += ["", "| Category | Train n (all) | Test P | Test R | Test F1 | Test n | OOF P | OOF R | OOF F1 |",
          "|---|---|---|---|---|---|---|---|---|"]
    counts = cm["split"]["label_counts"]
    for t, o in zip(cm["test_per_class"], cm["oof_per_class"]):
        if t["category"] in cm["unsupported_labels"]:
            L.append(f"| {t['category']} | 0 | — | — | — | — | — | — | — |")
            continue
        L.append(f"| {t['category']} | {counts.get(t['category'], 0)} | {_f(t['precision'],2)} | {_f(t['recall'],2)} | "
                 f"{_f(t['f1'],2)} | {t['support']} | {_f(o['precision'],2)} | {_f(o['recall'],2)} | {_f(o['f1'],2)} |")
    labs = cm["oof_confusion"]["labels"]
    short = [SHORT_LABELS[x] for x in labs]
    L += ["", "Out-of-fold confusion matrix (rows = working label, columns = predicted):", "",
          "| | " + " | ".join(short) + " |", "|---|" + "---|" * len(short)]
    for lab, row in zip(short, cm["oof_confusion"]["matrix"]):
        L.append(f"| **{lab}** | " + " | ".join(str(v) if v else "·" for v in row) + " |")
    L += ["", "Model selection (grouped 5-fold CV on the training portion):", "",
          "| Candidate | CV macro F1 | CV accuracy | CV balanced acc. |", "|---|---|---|---|"]
    for r in cm["cv_model_selection"]:
        L.append(f"| `{r['model']}` | {_f(r['cv_macro_f1'])} | {_pct(r['cv_accuracy'])} | {_pct(r['cv_balanced_accuracy'])} |")
    h = cm.get("human_reference_check", {})
    if h:
        L += ["", f"Human-reference spot check: retrained without this language's {h['n_validation_hooks']} validation "
              f"hooks, the classifier matches annotator A on {_pct(h['match_annotator_A'])}, annotator B on "
              f"{_pct(h['match_annotator_B'])}, and the A = B consensus on {_pct(h['match_consensus'])} of "
              f"{h['n_consensus']} hooks. Tiny sample, indicative only."]
    return L + [""]


def _regression_section(market: str, rm: dict) -> list:
    L = [f"### {market} · APV regression", "",
         f"**Selected:** `{rm['selected_model']}`. {rm['split']['selection_rule']}; lowest raw CV MAE: "
         f"`{rm['split']['lowest_cv_mae_model']}`. Inputs: {', '.join(rm['features'])}. "
         f"Trained on {rm['split']['total']} videos of this language only.", "",
         "| Evaluation | n | MAE | RMSE | R² |", "|---|---|---|---|---|"]
    for name, m in [("Hold-out test", rm["test"]), ("Out-of-fold (all)", rm["oof"])]:
        L.append(f"| {name} | {m['n']} | {_f(m['mae'],2)} | {_f(m['rmse'],2)} | {_f(m['r2'])} |")
    cov = rm["interval_coverage_test"]
    L += ["", f"Approximate {cov['nominal']:.0%} range (OOF residual quantiles): hold-out coverage "
          f"{_pct(cov['observed'])}.", "",
          "| Candidate | CV MAE (±SE) | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |",
          "|---|---|---|---|---|---|---|"]
    test_by = {r["model"]: r for r in rm["test_all_candidates"]}
    for r in rm["cv_model_selection"]:
        t = test_by[r["model"]]
        L.append(f"| `{r['model']}` | {_f(r['cv_mae'],2)} ± {_f(r['cv_mae_se'],2)} | {_f(r['cv_rmse'],2)} | "
                 f"{_f(r['cv_r2'])} | {_f(t['mae'],2)} | {_f(t['rmse'],2)} | {_f(t['r2'])} |")
    return L + [""]


def write_model_results(results: dict, meta: dict, summary: dict) -> None:
    inv = summary.get("inventory", {})
    L = ["# RetentionLab: Model Results", "",
         f"_Generated by `python -m scripts.train_models` on {meta['trained_at']} "
         f"(scikit-learn {meta['scikit_learn']}, Python {meta['python']}, seed {meta['random_state']}). "
         "Metrics only; no hook text or video-level data._", "",
         "## Design: two independent systems", "",
         "| System | Training data | Classifier | APV regressor |", "|---|---|---|---|"]
    for market, r in results.items():
        L.append(f"| **{market}**: {SYSTEM_TITLES[market]} | {r['cls_metrics']['split']['total']} labelled hooks / "
                 f"{r['reg_metrics']['split']['total']} videos ({SYSTEM_TITLES[market].split(' /')[0]} data only) | "
                 f"`{r['cls_metrics']['selected_model']}` | `{r['reg_metrics']['selected_model']}` |")
    L += ["",
          "* The English and Turkish datasets are never combined. Each system has its own preprocessing "
          "(Turkish-aware lower-casing for TR), its own TF-IDF vocabulary and its own fitted pipelines.",
          "* Every metric below is computed within one system; nothing is pooled.",
          "* Evaluation per system: one grouped, stratified hold-out fold (~20 %) never used for model selection; "
          "model selection by grouped 5-fold CV on the remaining 80 %. Groups keep re-uploads, supplementary "
          "probable re-uploads and identical hook texts together.",
          f"* Usable hooks: {inv.get('hooks_usable_by_dataset')}; excluded for empty Hook Text: {inv.get('empty_hook_text')}. "
          "Classifier rows also exclude No Verbal Gap hooks (a QC flag, not a category) and validation hooks on "
          "which the two annotators disagreed.",
          "* **Labels are mostly Claude's preliminary codebook-v1.0a labels.** Classifier scores measure agreement "
          "with these working labels, not with validated human ground truth.", ""]
    for market, r in results.items():
        L += [f"## {market}: {SYSTEM_TITLES[market]}", ""]
        L += _classifier_section(market, r["cls_metrics"])
        L += _regression_section(market, r["reg_metrics"])
    L += ["## Figures", "", "Generated locally in `reports/figures/` (git-ignored because they are derived from "
          "private channel data) and shown in the app's *Model Performance* tab.", ""]
    config.DOCS_DIR.mkdir(exist_ok=True)
    (config.DOCS_DIR / "MODEL_RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
