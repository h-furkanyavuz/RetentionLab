"""Hook Analyzer: the creator-facing prediction page.

The audience selection decides which of the two independent systems answers:
Turkish / Turkish audience (models trained on Turkish hooks only) or English /
Global audience (models trained on English hooks only).
"""
from __future__ import annotations

import streamlit as st

from app.ui import components as ui
from src.data.taxonomy import CATEGORY_DESCRIPTIONS, CODEBOOK_SECTION, NO_VERBAL_GAP_DESCRIPTION
from src.models.predict import LANGUAGE_NAMES, SYSTEM_LABELS, PredictionResult, RetentionLabPredictor
from src.visualization import charts
from src.visualization.theme import MARKET_NAMES, SHORT_LABELS

AUDIENCES = {"TR": "Turkish / Turkish Audience", "EN": "English / Global Audience"}

# Illustrative inputs written for the demo. They are NOT taken from the research dataset.
EXAMPLES = {
    "EN": {
        "Twist": ("She thought her parents forgot her birthday, but they had planned something much bigger.", 28),
        "Lesson": ("This is why you should never leave your phone charging on your bed overnight.", 24),
        "Heartwarming": ("This grandpa got the sweetest surprise from his grandkids, and his reaction was priceless.", 35),
    },
    "TR": {
        "Gizem": ("Bu adam eski bir lastiği kimsenin tahmin edemeyeceği bir şeye dönüştürecek.", 32),
        "Ders": ("Eğer telefonunuz suya düşerse sakın onu pirincin içine koymayın.", 27),
        "Ters köşe": ("Çoğu insan bu bitkinin zararsız olduğunu düşünüyor ama gerçek bambaşka.", 30),
    },
}
PLACEHOLDER = {
    "EN": "Type the opening narration exactly as it will be spoken, in English…",
    "TR": "Videonun açılış cümlesini, söyleneceği gibi Türkçe yazın…",
}


def _init_state() -> None:
    st.session_state.setdefault("hook_text", "")
    st.session_state.setdefault("duration", 30)
    st.session_state.setdefault("market", "TR")
    st.session_state.setdefault("result", None)


def _on_audience_change() -> None:
    if st.session_state.get("market") is None:      # segmented control was clicked off: keep a mode
        st.session_state.market = st.session_state.get("_last_market", "TR")
    st.session_state._last_market = st.session_state.market
    st.session_state.result = None


def _apply_example() -> None:
    market = st.session_state.market
    choice = st.session_state.get(f"example_{market}")
    if choice and choice in EXAMPLES[market]:
        st.session_state.hook_text, st.session_state.duration = EXAMPLES[market][choice]
        st.session_state.result = None


def render(predictor: RetentionLabPredictor) -> None:
    _init_state()
    left, right = st.columns([5, 7], gap="large")

    with left:
        ui.section("1 · Choose the target audience")
        st.segmented_control(
            "Target audience", options=list(AUDIENCES), format_func=AUDIENCES.get, key="market",
            on_change=_on_audience_change, label_visibility="collapsed", width="stretch",
        )
        market = st.session_state.market or "TR"
        system = predictor.system(market)
        n_hooks = system.cls_metrics.get("split", {}).get("total", "?")
        st.markdown(
            f"<div class='rl-muted'>Uses the <b>{ui.esc(SYSTEM_LABELS[market])}</b> models only: trained on "
            f"{n_hooks} labelled {LANGUAGE_NAMES[market]} hooks, with {LANGUAGE_NAMES[market]}-specific text "
            "processing. The other audience's models are not used.</div>",
            unsafe_allow_html=True,
        )

        ui.section("2 · Describe your Short")
        st.pills("Try an example (written for this demo, not from the dataset)", list(EXAMPLES[market]),
                 key=f"example_{market}", on_change=_apply_example, selection_mode="single")
        with st.form("hook_form", border=False):
            st.text_area(
                "Hook text", key="hook_text", height=120, max_chars=600, placeholder=PLACEHOLDER[market],
                help="Only the opening hook (usually the first one or two sentences), in its original language. "
                     "Do not translate it.",
            )
            st.slider("Planned video duration (seconds)", 5, 180, key="duration",
                      help="YouTube Shorts length. Most training videos are 10–75 seconds.")
            submitted = st.form_submit_button("Analyze hook", type="primary", width="stretch")
        st.markdown(
            '<div class="rl-muted">Estimates describe typical patterns in one reference channel per audience. '
            "They are <b>not guarantees</b> for a new video.</div>",
            unsafe_allow_html=True,
        )

    if submitted:
        try:
            st.session_state.result = predictor.predict(st.session_state.hook_text, st.session_state.duration,
                                                        market)
        except ValueError as e:
            st.session_state.result = None
            with left:
                st.error(str(e))

    with right:
        result: PredictionResult | None = st.session_state.result
        if result is None or result.market != market:
            _empty_state(market, system.unsupported)
        else:
            _results(predictor, result)


def _empty_state(market: str, unsupported: list) -> None:
    ui.section("Your results will appear here")
    missing = ""
    if unsupported:
        missing = (f"<br><br>Note: the {LANGUAGE_NAMES[market]} data contain no hooks labelled "
                   + ", ".join(f"<b>{ui.esc(SHORT_LABELS[c])}</b>" for c in unsupported)
                   + ", so this audience's classifier cannot predict those categories.")
    ui.callout(
        "Choose the audience, enter a hook and the planned duration, then press <b>Analyze hook</b>. "
        "RetentionLab will show:<br>• the <b>hook category</b> (from the project's 7-category codebook) "
        "with the model's confidence, and<br>• an <b>estimated Average Percentage Viewed (APV)</b> with a "
        "typical error range, compared with the audience's reference channel." + missing,
        kind="info",
    )


def _results(predictor: RetentionLabPredictor, r: PredictionResult) -> None:
    system = predictor.system(r.market)
    for w in r.warnings:
        st.warning(w, icon="⚠️")
    st.markdown(f"<span class='rl-badge'><span class='rl-dot' style='background:#257de0'></span>"
                f"Predicted by the {ui.esc(r.system)} models</span>", unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        ui.card(
            "Predicted hook category",
            SHORT_LABELS[r.category],
            note=f"{ui.esc(r.category)}<br><div style='margin-top:8px'>{ui.confidence_badge(r.confidence_level, r.confidence)}</div>",
            accent=True,
        )
    with c2:
        cov = system.reg_metrics.get("interval_coverage_test", {}).get("observed")
        cov_txt = (f"In held-out testing, {cov:.0%} of {LANGUAGE_NAMES[r.market]} videos fell inside this kind "
                   "of range." if cov is not None else "")
        ui.card(
            "Estimated APV",
            f"{r.apv:.0f}%",
            note=f"Typical range <b>{r.apv_low:.0f}–{r.apv_high:.0f}%</b>. {ui.esc(cov_txt)}",
            big=True, accent=True,
        )

    tab_cat, tab_apv = st.tabs(["Hook category", "Retention estimate"])
    with tab_cat:
        _category_panel(r)
    with tab_apv:
        _apv_panel(predictor, r)


def _category_panel(r: PredictionResult) -> None:
    st.markdown(f'<div class="rl-hook-quote">“{ui.esc(r.hook_text)}”</div>', unsafe_allow_html=True)
    a, b = st.columns([6, 5], gap="large")
    with a:
        ui.section("How likely is each category?")
        st.plotly_chart(charts.category_probabilities(r.probabilities, r.category, r.unsupported_categories),
                        width="stretch", config={"displayModeBar": False})
        if r.unsupported_categories:
            st.caption(f"“no data”: the {LANGUAGE_NAMES[r.market]} training data contain no hooks in this "
                       "category, so this audience's model cannot predict it.")
        with st.expander("Show probabilities as a table"):
            st.dataframe(
                {"Category": list(r.probabilities),
                 "Probability": ["not trained (no examples)" if c in r.unsupported_categories else f"{p:.1%}"
                                 for c, p in r.probabilities.items()]},
                hide_index=True, width="stretch",
            )
    with b:
        ui.section(SHORT_LABELS[r.category])
        st.markdown(
            f"<div class='rl-muted'>Codebook v1.0a §{CODEBOOK_SECTION[r.category]}</div>"
            f"<p style='margin-top:6px'>{ui.esc(CATEGORY_DESCRIPTIONS[r.category])}</p>",
            unsafe_allow_html=True,
        )
        if r.category_terms:
            st.markdown("<b>Words in your hook that pushed the model toward this category</b>", unsafe_allow_html=True)
            st.markdown(ui.terms(r.category_terms), unsafe_allow_html=True)
        st.markdown(
            f"<p class='rl-muted' style='margin-top:10px'>Runner-up: <b>{ui.esc(SHORT_LABELS[r.runner_up])}</b> "
            f"({r.runner_up_probability:.0%}). "
            + ("The two are close: the hook may fit either reading of the codebook."
               if r.confidence - r.runner_up_probability < 0.15 else "")
            + "</p>",
            unsafe_allow_html=True,
        )
    ui.callout(
        "<b>How to read this.</b> The classifier learned from this audience's working labels (mostly preliminary "
        "AI-assisted labels under codebook v1.0a; only 20 hooks have been double-coded by the researchers so far). It always "
        "chooses a category and cannot detect the <i>No Verbal Gap</i> flag: "
        + ui.esc(NO_VERBAL_GAP_DESCRIPTION),
    )


def _apv_panel(predictor: RetentionLabPredictor, r: PredictionResult) -> None:
    summary = predictor.summary
    ref = r.reference
    if ref:
        ui.section(f"Where the estimate sits among {MARKET_NAMES[r.market]} videos")
        st.plotly_chart(charts.apv_position(r.apv, r.apv_low, r.apv_high, ref, r.market), width="stretch",
                        config={"displayModeBar": False})
        pct = ref.get("percentile_of_estimate")
        st.markdown(
            f"<div class='rl-muted'>Shaded band: the middle 50% of the channel's videos "
            f"({ref['q25']:.0f}–{ref['q75']:.0f}% APV). "
            + (f"The estimate is higher than roughly {pct:.0f}% of them. " if pct is not None else "")
            + "APV above 100% is normal for Shorts because viewers replay them.</div>",
            unsafe_allow_html=True,
        )

    a, b = st.columns(2, gap="large")
    with a:
        ui.section("What drives this estimate")
        bd = r.apv_breakdown
        if bd and bd.get("hook_wording") is None:
            st.markdown(
                f"<p>The selected {ui.esc(r.system)} APV model uses <b>duration</b> only "
                f"(estimate at {r.duration_s:.0f}s: <b>{bd['duration']:.1f}%</b>).</p>"
                f"<p class='rl-muted'>We also trained {LANGUAGE_NAMES[r.market]} models that read the hook text. "
                "In cross-validation they were <b>not more accurate beyond noise</b>, so the simpler model was "
                "chosen and the wording does not change this number. That is a finding about this channel's data, "
                "not proof that hooks do not matter.</p>",
                unsafe_allow_html=True,
            )
        elif bd:
            st.markdown(
                f"<p>Duration baseline: <b>{bd['duration']:.1f}%</b><br>"
                f"Hook wording adjustment: <b>{bd['hook_wording']:+.1f} pts</b></p>",
                unsafe_allow_html=True,
            )
    with b:
        ui.section("Context for this category")
        cat_stats = summary.get("apv_by_category", {}).get(r.market, {}).get(r.category, {}).get("apv", {})
        if cat_stats.get("n"):
            st.markdown(
                f"<p class='rl-muted'>In the {MARKET_NAMES[r.market]}, past hooks labelled "
                f"<b>{ui.esc(SHORT_LABELS[r.category])}</b> had a median APV of <b>{cat_stats['median']:.0f}%</b> "
                f"(middle 50%: {cat_stats['q25']:.0f}–{cat_stats['q75']:.0f}%, n = {cat_stats['n']}). This is a "
                "descriptive association in past videos, not an effect of the category.</p>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<p class='rl-muted'>The {MARKET_NAMES[r.market]} has no past hooks labelled "
                f"<b>{ui.esc(SHORT_LABELS[r.category])}</b>, so there is no historical comparison.</p>",
                unsafe_allow_html=True,
            )
    ui.section("Duration matters most in this data")
    curve = summary.get("duration_curve", {}).get(r.market, [])
    if curve:
        st.plotly_chart(charts.duration_curve(curve, r.market, r.duration_s, r.apv), width="stretch",
                        config={"displayModeBar": False})
        st.caption("Median APV of the channel's past videos by duration band (shaded: middle 50%). "
                   "Shorter Shorts are replayed more, so their APV is higher.")
    ui.callout(
        "<b>Not a guarantee.</b> APV also depends on the visuals, topic, timing and how YouTube distributes the "
        "video. None of these are visible to the models. Use the estimate to compare drafts, not to promise results.",
    )
