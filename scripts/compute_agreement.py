"""Inter-annotator reliability for the 20-hook human validation sample.

Annotator A = Hüseyin Furkan Yavuz (Hook_Human_Validation_A.xlsx)
Annotator B = Yağız Ömür Arık   (Hook_Human_Validation_B.xlsx)

Claude's preliminary labels are NOT one of the two annotators; they are
compared separately as a supplementary check.

Usage:
    python -m scripts.compute_agreement

Writes reports/validation/agreement.json, reports/validation/*.csv and
docs/HUMAN_VALIDATION_RESULTS.md. The validation sheets are never modified.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config
from src.analysis import agreement as ag
from src.data.loaders import (
    load_ai_annotations,
    load_channel_workbook,
    load_validation_sheet,
    tag_column,
)
from src.data.taxonomy import (
    DECISION_STEP,
    NO_VERBAL_GAP,
    RELIABILITY_LABELS,
    SECONDARY_TAGS,
)

SHORT = {
    "Emotional / Heartwarming Curiosity": "Heartwarming",
    "Heartbreaking / Sadness Curiosity": "Sadness",
    "Shock / Twist Curiosity": "Twist",
    "Danger / Threat Curiosity": "Danger",
    "Mystery / Hidden Information": "Mystery",
    "Lesson / Practical Takeaway": "Lesson",
    "Anticipation / Reveal Curiosity": "Anticipation",
    NO_VERBAL_GAP: "No Verbal Gap",
}


def interpret_kappa(k: float | None) -> str:
    """Project-specific thresholds from pilot protocol v1.0a §8."""
    if k is None or np.isnan(k):
        return "undefined"
    if k >= 0.70:
        return "meets the project target (>= 0.70)"
    if k >= 0.60:
        return "intermediate (0.60-0.69): review category-level disagreements"
    return "below 0.60: insufficient under the protocol"


def step_of(label: str) -> int:
    return DECISION_STEP.get(label, 7)


def main() -> None:
    a, meta_a = load_validation_sheet(config.raw_path("validation_a"))
    b, meta_b = load_validation_sheet(config.raw_path("validation_b"))
    ai = load_ai_annotations(config.raw_path("ai_annotations"))
    wb = pd.concat([
        load_channel_workbook(config.raw_path("english_workbook"), "English"),
        load_channel_workbook(config.raw_path("turkish_workbook"), "Turkish"),
    ])

    # ---------------- integrity checks ----------------
    checks = {}
    checks["same_items_same_order"] = list(zip(a.dataset, a.video_id)) == list(zip(b.dataset, b.video_id))
    merged = a[["dataset", "video_id", "hook_text"]].merge(
        wb[["dataset", "video_id", "hook_text"]], on=["dataset", "video_id"], how="left", suffixes=("", "_wb"))
    checks["hook_text_unchanged_vs_workbook"] = bool((merged["hook_text"] == merged["hook_text_wb"]).all())
    checks["items_in_ai_validation_flag"] = bool(
        a.merge(ai, on=["dataset", "video_id"])["in_validation_sample"].all())
    checks["language_split"] = a["dataset"].value_counts().to_dict()
    for name, s in [("A", a), ("B", b)]:
        blank_primary_without_nvg = s["primary_category"].isna() & (s["no_verbal_gap"] != True)  # noqa: E712
        checks[f"sheet_{name}_blank_primary_without_nvg"] = int(blank_primary_without_nvg.sum())
        checks[f"sheet_{name}_primary_and_nvg_both_set"] = int(
            (s["primary_category"].notna() & (s["no_verbal_gap"] == True)).sum())  # noqa: E712
        checks[f"sheet_{name}_tag_cells_filled_yes"] = int(sum(s[tag_column(t)].sum() for t in SECONDARY_TAGS))
        checks[f"sheet_{name}_tag_cells_blank"] = int(sum(s[tag_column(t) + "_blank"].sum() for t in SECONDARY_TAGS))
        checks[f"sheet_{name}_notes_filled"] = int(s["notes"].notna().sum())

    la, lb = a["reliability_label"].tolist(), b["reliability_label"].tolist()

    # ---------------- primary category ----------------
    combined = ag.summarise(la, lb)
    per_lang = {}
    for ds in ["English", "Turkish"]:
        m = (a["dataset"] == ds).to_numpy()
        s = ag.summarise(np.array(la, dtype=object)[m], np.array(lb, dtype=object)[m])
        per_lang[ds] = s.as_dict() | {"interpretation": "preliminary only (n = 10); not a reliability estimate"}
    psa = ag.positive_specific_agreement(la, lb, RELIABILITY_LABELS)
    cm = ag.confusion(la, lb, list(RELIABILITY_LABELS))
    pairs = ag.disagreement_pairs(la, lb)

    ai_lab = a[["dataset", "video_id"]].merge(ai, on=["dataset", "video_id"], how="left")
    claude = [NO_VERBAL_GAP if (n or pd.isna(p)) else p for p, n in zip(ai_lab["ai_primary"], ai_lab["ai_no_verbal_gap"])]

    dis = []
    for i in range(len(a)):
        if la[i] != lb[i]:
            dis.append({
                "item": int(a.loc[i, "item"]),
                "dataset": a.loc[i, "dataset"],
                "video_id": a.loc[i, "video_id"],
                "hook_text": a.loc[i, "hook_text"],
                "annotator_A": la[i],
                "annotator_B": lb[i],
                "earliest_step_fired": min(step_of(la[i]), step_of(lb[i])),
                "claude_preliminary": claude[i],
            })

    # ---------------- other fields ----------------
    fields = {}
    for col, label in [("emotional_register", "Emotional Register"), ("visual_dependency", "Visual Dependency"),
                       ("content_type", "Content Type")]:
        x, y = a[col].fillna("(blank)").tolist(), b[col].fillna("(blank)").tolist()
        s = ag.summarise(x, y, with_ci=False)
        fields[label] = s.as_dict()
    fields["No Verbal Gap"] = ag.binary_field_agreement(a["no_verbal_gap"].fillna(False), b["no_verbal_gap"].fillna(False))
    fields["Hook Boundary Issue"] = ag.binary_field_agreement(
        a["hook_boundary_issue"].fillna(False), b["hook_boundary_issue"].fillna(False))
    tags = {t: ag.binary_field_agreement(a[tag_column(t)], b[tag_column(t)]) for t in SECONDARY_TAGS}

    # ---------------- supplementary: Claude vs humans ----------------
    agree_idx = [i for i in range(len(la)) if la[i] == lb[i]]
    claude_vs = {
        "claude_vs_A": round(ag.raw_agreement(claude, la), 4),
        "claude_vs_B": round(ag.raw_agreement(claude, lb), 4),
        "claude_vs_A_kappa": round(ag.cohens_kappa(claude, la), 4),
        "claude_vs_B_kappa": round(ag.cohens_kappa(claude, lb), 4),
        "claude_vs_human_consensus_n": len(agree_idx),
        "claude_vs_human_consensus": round(ag.raw_agreement([claude[i] for i in agree_idx], [la[i] for i in agree_idx]), 4),
        "consensus_items_where_claude_differs": [
            {"item": int(a.loc[i, "item"]), "dataset": a.loc[i, "dataset"], "video_id": a.loc[i, "video_id"],
             "hook_text": a.loc[i, "hook_text"], "human_consensus": la[i], "claude_preliminary": claude[i]}
            for i in agree_idx if claude[i] != la[i]
        ],
        "note": "Claude's labels are preliminary AI annotations, not a third human annotator and not ground truth.",
    }

    out = {
        "sample": {"n": len(a), "annotator_A": meta_a, "annotator_B": meta_b,
                   "codebook": "v1.0a", "label_set": list(RELIABILITY_LABELS)},
        "integrity_checks": checks,
        "interpretation_rules": [
            "Reliability label = Primary Category, or 'No Verbal Gap' when No Verbal Gap = Yes (protocol §7.1).",
            "Blank secondary-tag cells are read as 'not tagged' (No); both sheets only contain explicit 'Yes' entries.",
            "Combined kappa is reported because the same two annotators labelled both languages (protocol §7.1).",
            "Per-language figures (n = 10 each) are descriptive and preliminary.",
            "No adjudicated labels are used; hooks on which A and B disagree are excluded from classifier training.",
        ],
        "primary_combined": combined.as_dict() | {"interpretation": interpret_kappa(combined.kappa)},
        "primary_by_language": per_lang,
        "primary_psa": psa.to_dict(orient="records"),
        "primary_disagreement_pairs": pairs.to_dict(orient="records"),
        "primary_disagreements": dis,
        "other_fields": fields,
        "secondary_tags": tags,
        "claude_comparison": claude_vs,
    }
    config.VALIDATION_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (config.VALIDATION_REPORT_DIR / "agreement.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    cm.to_csv(config.VALIDATION_REPORT_DIR / "primary_confusion_matrix.csv", encoding="utf-8-sig")
    side = pd.DataFrame({"item": a["item"], "dataset": a["dataset"], "video_id": a["video_id"],
                         "annotator_A": la, "annotator_B": lb, "agree": [x == y for x, y in zip(la, lb)],
                         "claude_preliminary": claude})
    side.to_csv(config.VALIDATION_REPORT_DIR / "primary_labels_side_by_side.csv", index=False, encoding="utf-8-sig")
    write_markdown(out, cm)
    write_markdown(out, cm, item_level=True)
    print(json.dumps({"primary_combined": out["primary_combined"], "by_language": per_lang,
                      "pairs": out["primary_disagreement_pairs"]}, indent=2, ensure_ascii=False))


def _fmt(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write_markdown(out: dict, cm: pd.DataFrame, item_level: bool = False) -> None:
    """Write the report. ``item_level=False`` (docs/, may be committed) has aggregate
    counts only; ``item_level=True`` (reports/, git-ignored) adds one row per hook with video
    IDs and the verbatim hook text for the adjudication meeting."""
    p = out["primary_combined"]
    s = out["sample"]
    L = []
    L += ["# Human Validation Results — 20-hook pilot sample", "",
          "_Generated by `python -m scripts.compute_agreement` from the submitted validation sheets. "
          "The sheets were read only; no label was changed._", "",
          f"* Annotator A: {s['annotator_A']['name']} (submitted {s['annotator_A']['date_submitted']})",
          f"* Annotator B: {s['annotator_B']['name']} (submitted {s['annotator_B']['date_submitted']})",
          f"* Codebook {s['codebook']}; 20 hooks (10 English, 10 Turkish); label set = 7 primary categories + No Verbal Gap",
          "* Claude's preliminary labels are **not** treated as an annotator.", "",
          "## 1. Primary category (A vs B)", "",
          "| Sample | n | Raw agreement | Cohen's κ | 95% bootstrap CI | Protocol §8 reading |",
          "|---|---|---|---|---|---|",
          f"| Combined | {p['n']} | {p['raw_agreement']:.0%} | {_fmt(p['kappa'])} | "
          f"{_fmt(p['kappa_95ci'][0]) + ' – ' + _fmt(p['kappa_95ci'][1]) if p['kappa_95ci'] else '—'} | {p['interpretation']} |"]
    for ds, v in out["primary_by_language"].items():
        ci = f"{_fmt(v['kappa_95ci'][0])} – {_fmt(v['kappa_95ci'][1])}" if v["kappa_95ci"] else "—"
        L.append(f"| {ds} (preliminary) | {v['n']} | {v['raw_agreement']:.0%} | {_fmt(v['kappa'])} | {ci} | {v['interpretation']} |")
    L += ["", f"Bootstrap: 2,000 item resamples (seed 20261125); resamples with undefined κ skipped "
          f"(combined: {p['bootstrap_undefined_resamples']}).", "",
          "**Caution.** With n = 20 the interval is wide; the sample was stratified on Claude's labels and "
          "excludes codebook examples, so it is not a simple random sample. Treat these figures as a "
          "preliminary pilot estimate, not as established reliability.", "",
          "### Confusion matrix (A in rows, B in columns)", ""]
    short_cols = [SHORT[c] for c in cm.columns]
    L.append("| A \\ B | " + " | ".join(short_cols) + " |")
    L.append("|---|" + "---|" * len(short_cols))
    for idx, row in cm.iterrows():
        L.append(f"| **{SHORT[idx]}** | " + " | ".join(str(int(v)) if v else "·" for v in row) + " |")
    L += ["", "### Disagreements", ""]
    if item_level:
        L += ["| # | Dataset | Video ID | Hook Text (verbatim) | A | B | Earliest step fired* | Claude (prelim.) |",
              "|---|---|---|---|---|---|---|---|"]
        for d in out["primary_disagreements"]:
            L.append(f"| {d['item']} | {d['dataset']} | {d['video_id']} | {d['hook_text']} | {SHORT[d['annotator_A']]} | "
                     f"{SHORT[d['annotator_B']]} | {d['earliest_step_fired']} | {SHORT[d['claude_preliminary']]} |")
        L += ["", "*Earliest decision-procedure step at which one of the two labels fires — a pointer for the "
              "adjudication meeting, not the recorded 'first divergent step' (that is decided at adjudication)."]
    else:
        L += ["| Label pair (either order) | Hooks |", "|---|---|"]
        L += [f"| {p_['pair']} | {p_['count']} |" for p_ in out["primary_disagreement_pairs"]]
        L += ["", "The item-level list is in the local, git-ignored "
              "`reports/validation/HUMAN_VALIDATION_DETAILS.md`."]
    L += ["", "### Per-category positive specific agreement", "",
          "| Category | Used by A | Used by B | Both | PSA | Interpretable (≥5 uses)? |", "|---|---|---|---|---|---|"]
    for r in out["primary_psa"]:
        L.append(f"| {r['label']} | {r['used_by_A']} | {r['used_by_B']} | {r['both']} | {_fmt(r['psa'], 2)} | "
                 f"{'yes' if r['interpretable'] else 'no'} |")
    L += ["", "## 2. Other annotation fields", "", "| Field | Raw agreement | κ | Note |", "|---|---|---|---|"]
    for k, v in out["other_fields"].items():
        note = v.get("kappa_note", "") or (f"PABAK {v['pabak']:.2f}" if "pabak" in v else "")
        L.append(f"| {k} | {v['raw_agreement']:.0%} | {_fmt(v['kappa'])} | {note} |")
    L += ["", "## 3. Secondary tags (blank cell read as No)", "",
          "| Tag | Yes (A/B) | Prevalence | Raw agreement | κ | PABAK |", "|---|---|---|---|---|---|"]
    for t, v in out["secondary_tags"].items():
        L.append(f"| {t} | {v['yes_A']}/{v['yes_B']} | {v['prevalence']:.0%} | {v['raw_agreement']:.0%} | "
                 f"{_fmt(v['kappa'])} | {_fmt(v.get('pabak'), 2)} |")
    c = out["claude_comparison"]
    L += ["", "## 4. Supplementary: Claude's preliminary labels vs the human annotators", "",
          f"* Claude vs A: {c['claude_vs_A']:.0%} raw agreement (κ {_fmt(c['claude_vs_A_kappa'])})",
          f"* Claude vs B: {c['claude_vs_B']:.0%} raw agreement (κ {_fmt(c['claude_vs_B_kappa'])})",
          f"* Claude vs human consensus (the {c['claude_vs_human_consensus_n']} items where A = B): "
          f"{c['claude_vs_human_consensus']:.0%}"]
    if item_level:
        L += ["", "Consensus items where Claude's label differs:", "",
              "| # | Dataset | Video ID | Human consensus | Claude (prelim.) |", "|---|---|---|---|---|"]
        for d in c["consensus_items_where_claude_differs"]:
            L.append(f"| {d['item']} | {d['dataset']} | {d['video_id']} | {SHORT[d['human_consensus']]} | "
                     f"{SHORT[d['claude_preliminary']]} |")
    L += ["", "## 5. Interpretation rules applied", ""] + [f"* {r}" for r in out["interpretation_rules"]]
    if item_level:
        L += ["", "## 6. Integrity checks", ""] + [f"* `{k}`: {v}" for k, v in out["integrity_checks"].items()]
        L[0] += " (item-level details, local only)"
        target = config.VALIDATION_REPORT_DIR / "HUMAN_VALIDATION_DETAILS.md"
    else:
        target = config.DOCS_DIR / "HUMAN_VALIDATION_RESULTS.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
