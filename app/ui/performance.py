"""Model performance page: each audience system evaluated on its own data."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui import components as ui
from src.models import artifacts as art
from src.models.predict import LANGUAGE_NAMES, SYSTEM_LABELS, RetentionLabPredictor
from src.visualization import charts
from src.visualization.theme import SHORT_LABELS

AUDIENCES = {"TR": "Turkish / Turkish Audience", "EN": "English / Global Audience"}


def render(predictor: RetentionLabPredictor) -> None:
    st.markdown(
        "<div class='rl-muted'>RetentionLab is two independent systems. Each is trained, tuned and evaluated only on "
        "its own language's data, so the metrics below are never pooled across audiences.</div>",
        unsafe_allow_html=True)
    st.segmented_control("System", options=list(AUDIENCES), format_func=AUDIENCES.get, key="perf_market",
                         default="TR", label_visibility="collapsed")
    market = st.session_state.get("perf_market") or "TR"
    system = predictor.system(market)
    _overview(predictor)
    tab_c, tab_r = st.tabs([f"A · Hook category classifier ({market})", f"B · APV regression ({market})"])
    with tab_c:
        _classifier(market, system.cls_metrics)
    with tab_r:
        _regression(market, system.reg_metrics)


def _overview(predictor: RetentionLabPredictor) -> None:
    rows = []
    for m in ("TR", "EN"):
        s = predictor.system(m)
        c, r = s.cls_metrics, s.reg_metrics
        base = next(x for x in c["test_all_candidates"] if x["model"] == "majority_class")
        rbase = next(x for x in r["test_all_candidates"] if x["model"] == "baseline_mean")
        rows.append({
            "System": SYSTEM_LABELS[m],
            "Categories learned": f"{len(c['supported_labels'])} of 7",
            "Accuracy (test)": f"{c['test']['accuracy']:.0%} (baseline {base['accuracy']:.0%})",
            "Macro F1 (test)": f"{c['test']['macro_f1']:.2f} (baseline {base['macro_f1']:.2f})",
            "APV MAE (test)": f"{r['test']['mae']:.1f} pts (baseline {rbase['mae']:.1f})",
            "APV R² (test)": f"{r['test']['r2']:.2f}",
        })
    with st.expander("Both systems at a glance", expanded=False):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Numbers are not directly comparable across systems: the two channels differ in size, label "
                   "mix (Mystery is 70 % of Turkish labels) and APV spread.")


def _describe_classifier(name: str, market: str) -> str:
    """Plain description of the selected candidate, derived from its name."""
    feats = "TF-IDF word + character n-grams" if "word_char" in name else "TF-IDF word n-grams"
    if "complement_nb" in name:
        algo = "Complement Naive Bayes"
    elif "logreg_balanced" in name:
        algo = "class-balanced logistic regression"
    elif "logreg" in name:
        algo = "logistic regression"
    else:
        algo = "the selected classifier"
    return f"{feats} with {LANGUAGE_NAMES[market]}-specific preprocessing and {algo}"


def _classifier(market: str, m: dict) -> None:
    if not m:
        st.info("Classifier metrics not found. Run `python -m scripts.train_models`.")
        return
    t, base = m["test"], next(r for r in m["test_all_candidates"] if r["model"] == "majority_class")
    st.markdown(f"Selected model: `{m['selected_model']}`: {_describe_classifier(m['selected_model'], market)}, "
                f"chosen by grouped 5-fold cross-validated macro-F1 on {m['split']['train']} "
                f"{LANGUAGE_NAMES[market]} hooks.")
    cols = st.columns(4)
    with cols[0]:
        ui.tile("Hold-out accuracy", ui.pct(t["accuracy"], 1), f"majority baseline {ui.pct(base['accuracy'], 1)}")
    with cols[1]:
        ui.tile("Hold-out macro F1", f"{t['macro_f1']:.2f}", f"baseline {base['macro_f1']:.2f}")
    with cols[2]:
        ui.tile("Balanced accuracy", ui.pct(t["balanced_accuracy"], 1),
                f"mean recall, {len(m['split'].get('test_label_counts', m['supported_labels']))} test categories")
    with cols[3]:
        ui.tile("Test / total hooks", f"{t['n']} / {m['split']['total']}", "grouped hold-out ≈ 20%")
    if m["unsupported_labels"]:
        ui.callout(
            f"<b>Not learnable for this audience:</b> the {LANGUAGE_NAMES[market]} data contain no hooks labelled "
            + ", ".join(f"<b>{ui.esc(SHORT_LABELS[c])}</b>" for c in m["unsupported_labels"])
            + ". The classifier therefore covers the other categories only, and macro-F1 is averaged over those.")
    ui.callout(
        "<b>What these numbers mean.</b> Most training labels are Claude's preliminary codebook-v1.0a labels "
        "(replaced by the human consensus where both annotators agree). The scores measure how well the model "
        "reproduces the <i>working labels</i>, not agreement with validated human ground truth.", kind="info")

    a, b = st.columns([6, 5], gap="large")
    with a:
        ui.section("Confusion matrix")
        which = st.radio("Evaluation set", [f"Out-of-fold (all {m['split']['total']} hooks)", "Hold-out test"],
                         horizontal=True, key=f"cm_choice_{market}", label_visibility="collapsed")
        cm = m["oof_confusion"] if which.startswith("Out") else m["test_confusion"]
        st.plotly_chart(charts.confusion_heatmap(cm["labels"], cm["matrix"]), width="stretch",
                        config={"displayModeBar": False})
    with b:
        ui.section("Per-category results")
        per = pd.DataFrame(m["test_per_class"]).merge(pd.DataFrame(m["oof_per_class"]), on="category",
                                                      suffixes=(" (test)", " (OOF)"))
        per = per[per["category"].isin(m["supported_labels"])]
        per["n (train data)"] = per["category"].map(m["split"]["label_counts"]).fillna(0).astype(int)
        per["category"] = per["category"].map(SHORT_LABELS)
        show = per[["category", "n (train data)", "precision (test)", "recall (test)", "f1 (test)", "f1 (OOF)"]]
        show.columns = ["Category", "Labelled n", "P", "R", "F1", "F1 (OOF)"]
        st.dataframe(show.style.format({c: "{:.2f}" for c in ["P", "R", "F1", "F1 (OOF)"]}),
                     hide_index=True, width="stretch")
        st.caption("P / R / F1 on the hold-out test set; OOF = out-of-fold over all of this audience's labelled hooks.")
        h = m.get("human_reference_check", {})
        if h and h.get("match_consensus") is not None:
            ui.section("Human-reference spot check")
            st.markdown(
                f"<div class='rl-muted'>Retrained without this audience's {h['n_validation_hooks']} double-coded "
                f"hooks, the classifier matched the A = B human consensus on <b>{ui.pct(h['match_consensus'])}</b> of "
                f"{h['n_consensus']} hooks (annotator A {ui.pct(h['match_annotator_A'])}, B "
                f"{ui.pct(h['match_annotator_B'])}). The sample is tiny, but it shows the classifier is a draft "
                "assistant until more human labels exist.</div>",
                unsafe_allow_html=True)

    with st.expander("Model selection: all candidates (grouped 5-fold CV on the training portion)"):
        st.plotly_chart(charts.model_comparison(m["cv_model_selection"], "cv_macro_f1", m["selected_model"],
                                                "CV macro F1", lower_is_better=False),
                        width="stretch", config={"displayModeBar": False})
        st.dataframe(pd.DataFrame(m["cv_model_selection"]), hide_index=True, width="stretch")


def _regression(market: str, m: dict) -> None:
    if not m:
        st.info("Regression metrics not found. Run `python -m scripts.train_models`.")
        return
    t = m["test"]
    base = next(r for r in m["test_all_candidates"] if r["model"] == "baseline_mean")
    st.markdown(f"Selected model: `{m['selected_model']}`: Ridge regression on a smooth (spline) curve of "
                f"duration, trained on {LANGUAGE_NAMES[market]} videos only. Inputs: {', '.join(m['features'])}. "
                f"Selection: {m['split'].get('selection_rule', '')}.")
    cols = st.columns(4)
    with cols[0]:
        ui.tile("Hold-out MAE", f"{t['mae']:.1f} pts", f"mean baseline {base['mae']:.1f} pts")
    with cols[1]:
        ui.tile("Hold-out RMSE", f"{t['rmse']:.1f} pts", f"mean baseline {base['rmse']:.1f} pts")
    with cols[2]:
        ui.tile("Hold-out R²", f"{t['r2']:.2f}", f"n = {t['n']} videos")
    with cols[3]:
        cov = m["interval_coverage_test"]
        ui.tile("Range coverage", ui.pct(cov["observed"]), f"nominal {ui.pct(cov['nominal'])}")

    a, b = st.columns([6, 5], gap="large")
    with a:
        ui.section("Actual vs predicted APV (hold-out test)")
        tp = art.load_table("regression_test_predictions.csv", market=market)
        if tp is not None:
            st.plotly_chart(charts.actual_vs_predicted(tp), width="stretch", config={"displayModeBar": False})
    with b:
        ui.section("Does the hook text improve the APV estimate?")
        ab = m.get("text_ablation_cv", {})
        names = {"mean_only": "mean only", "duration_only": "duration (Ridge)",
                 "duration_random_forest": "duration (random forest)",
                 "text_and_duration": "hook text + duration (Ridge)",
                 "text_and_duration_random_forest": "hook text + duration (random forest)"}
        rows = [{"Inputs": names.get(k, k), "CV MAE": v["cv_mae"], "± SE": v["cv_mae_se"], "CV R²": v["cv_r2"]}
                for k, v in ab.items() if v]
        st.dataframe(pd.DataFrame(rows).style.format({"CV MAE": "{:.2f}", "± SE": "{:.2f}", "CV R²": "{:.3f}"}),
                     hide_index=True, width="stretch")
        if "hook_text" in m["features"]:
            msg = ("The selected model uses the hook wording (language-specific TF-IDF) as well as duration, "
                   "because it beat the duration-only model by more than one standard error.")
        else:
            msg = (f"Within the {LANGUAGE_NAMES[market]} data, adding the hook wording (language-specific TF-IDF) "
                   "changes the cross-validated error by less than one standard error, so the simpler "
                   "duration-only model is selected. The measurable signal for APV in this channel is mainly "
                   "duration: shorter Shorts are replayed more.")
        st.markdown(f"<div class='rl-muted'>{msg}</div>", unsafe_allow_html=True)

    with st.expander("Model selection: all candidates"):
        st.plotly_chart(charts.model_comparison(m["cv_model_selection"], "cv_mae", m["selected_model"], "CV MAE (pts)"),
                        width="stretch", config={"displayModeBar": False})
        cv = pd.DataFrame(m["cv_model_selection"]).merge(pd.DataFrame(m["test_all_candidates"]), on="model")
        st.dataframe(cv, hide_index=True, width="stretch")
