# ==============================================================================
# AI SPAM DETECTOR - Streamlit app
# Run with:  streamlit run app.py
# ==============================================================================
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

import config
from charts import confusion_matrix_chart, contribution_chart, threshold_chart, top_terms_chart
from examples import SAFE_EXAMPLES, SPAM_EXAMPLES
from explain import (
    analyze_message,
    highlight_message,
    metrics_at,
    sample_verified,
    split_triggers,
    threshold_curve,
    top_spam_terms,
)
from model import train_model
from storage import log_feedback
from themes import THEMES, build_css

st.set_page_config(page_title="AI Spam Detector", page_icon=":material/shield:", layout="wide")

theme_name = st.session_state.get("theme", config.DEFAULT_THEME)
theme = THEMES[theme_name]
st.markdown(build_css(theme_name), unsafe_allow_html=True)

bundle = train_model()
metrics = bundle.metrics


# ------------------------------------------------------------------ helpers
def new_chips() -> dict:
    b = train_model()
    return {
        "spam": sample_verified(SPAM_EXAMPLES, 1, b.model, b.vectorizer, config.N_CHIPS, config.EXAMPLE_MIN_CONF),
        "safe": sample_verified(SAFE_EXAMPLES, 0, b.model, b.vectorizer, config.N_CHIPS, config.EXAMPLE_MIN_CONF),
    }


def chip_labels(kind: str) -> dict:
    """{chip label: full message} for the current chip set."""
    icon = "🚨" if kind == "spam" else "✅"
    out = {}
    for text in st.session_state.chips[kind]:
        short = text if len(text) <= config.CHIP_LABEL_CHARS else text[: config.CHIP_LABEL_CHARS].rstrip() + "…"
        out[f"{icon} {short}"] = text
    return out


for key, default in {
    "msg": "",
    "history": [],
    "last_result": None,
    "feedback": {"correct": 0, "wrong": 0},
}.items():
    st.session_state.setdefault(key, default)
if "chips" not in st.session_state:
    st.session_state.chips = new_chips()


def threshold() -> float:
    return st.session_state.get("spam_threshold_slider", config.DEFAULT_THRESHOLD)


def label_for(spam_prob: float) -> str:
    return "SPAM" if spam_prob / 100 >= threshold() else "SAFE"


# ------------------------------------------------------------------ callbacks
def add_to_history(result: dict) -> None:
    """Newest first; re-checking the same message bumps its counter instead of adding a duplicate."""
    hist = st.session_state.history
    existing = next((r for r in hist if r["Message"] == result["text"]), None)
    checks = existing["Checks"] + 1 if existing else 1
    if existing:
        hist.remove(existing)
    hist.insert(
        0,
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Verdict": label_for(result["spam_prob"]),
            "Spam %": round(result["spam_prob"], 1),
            "Checks": checks,
            "Message": result["text"],
        },
    )


def run_analysis(text: str) -> None:
    text = text.strip()
    if not text:
        st.session_state.warning = "Please enter a message first."
        return
    b = train_model()  # cached; called here so callbacks never depend on script-level globals
    st.session_state.last_result = analyze_message(text, b.model, b.vectorizer)
    add_to_history(st.session_state.last_result)


def analyze_clicked() -> None:
    run_analysis(st.session_state.msg)


def chip_clicked(widget_key: str, kind: str) -> None:
    label = st.session_state.get(widget_key)
    st.session_state[widget_key] = None          # reset so the same chip can be clicked again
    text = chip_labels(kind).get(label)
    if text:
        st.session_state.msg = text
        run_analysis(text)                       # auto-analyze


def shuffle_chips() -> None:
    st.session_state.chips = new_chips()


def clear_clicked() -> None:
    st.session_state.msg = ""
    st.session_state.last_result = None


def clear_history() -> None:
    st.session_state.history = []


def rate(correct: bool) -> None:
    res = st.session_state.last_result
    if not res or res["rated"]:
        return
    st.session_state.feedback["correct" if correct else "wrong"] += 1
    res["rated"] = True
    log_feedback(res["text"], res["spam_prob"], label_for(res["spam_prob"]), correct)


# ------------------------------------------------------------------ render helpers
def kpi_card(css_class: str, label: str, value: str, color: str = "") -> str:
    style = f' style="color:{color};"' if color else ""
    return (
        f'<div class="{css_class}"><div class="metric-label">{label}</div>'
        f'<div class="metric-value"{style}>{value}</div></div>'
    )


def gauge_html(spam_prob: float, thr: float, color: str, rgb: str) -> str:
    return (
        '<div class="gauge-wrap">'
        f'<div class="gauge" style="--p:{spam_prob:.1f};--gauge:{color};--gauge-rgb:{rgb};">'
        f'<div class="gauge-tick" style="transform:rotate({thr * 360:.1f}deg);"></div>'
        f'<div class="gauge-inner"><div class="gauge-value">{spam_prob:.0f}%</div>'
        '<div class="gauge-label">spam score</div></div></div>'
        f'<div class="gauge-caption">Tick marks your {thr:.0%} threshold</div></div>'
    )


def fmt_pct(x: float) -> str:
    return "n/a" if x != x else f"{x * 100:.1f}%"   # NaN-safe


def show_fig(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### :material/shield: AI Spam Detector")
    st.selectbox(
        "Theme",
        list(THEMES),
        index=list(THEMES).index(config.DEFAULT_THEME),
        key="theme",
        help="Dataframes and dropdown menus follow Streamlit's own light/dark setting (⋮ menu → Settings).",
    )
    st.markdown(
        f"""
- **Algorithm:** Multinomial Naive Bayes
- **Features:** TF-IDF ({config.NGRAM_RANGE[0]}–{config.NGRAM_RANGE[1]} n-grams, {config.MAX_FEATURES:,} max)
- **Dataset:** Combined SMS + Email ({bundle.total_rows:,} unique)
- **Estimated accuracy:** {metrics['accuracy']:.2f}% (held-out test split)
- **Language:** English only
        """
    )
    st.divider()
    st.slider(
        "Spam Threshold",
        min_value=0.20,
        max_value=0.90,
        value=config.DEFAULT_THRESHOLD,
        step=0.05,
        help="Messages with Spam probability ≥ this value are flagged as SPAM. "
             "See the Model Insights tab for the precision/recall trade-off.",
        key="spam_threshold_slider",
    )

    fb = st.session_state.feedback
    total_fb = fb["correct"] + fb["wrong"]
    if total_fb:
        st.caption(
            f"Feedback agreement: **{fb['correct'] / total_fb:.0%}** ({fb['correct']}/{total_fb} ratings). "
            "A small sample, so not a true accuracy. Wrong predictions are saved to `data/feedback.csv`."
        )

    st.button(":material/delete: Clear Check History", use_container_width=True,
              key="clear_history_btn", on_click=clear_history)
    st.caption("Built for AI Micro-Project")

# ------------------------------------------------------------------ header & tabs
st.title(":material/shield: AI Spam Detector")
st.caption("Analyze any SMS or email to check if it's Spam or Safe (Ham) with trigger-word explainability.")

tab1, tab2, tab3 = st.tabs(
    [":material/search: Live Analyzer", ":material/analytics: Model Insights", ":material/history: Session History"]
)

# ------------------------------------------------------------------ TAB 1
with tab1:
    st.caption("Try an example (click a chip to load and analyze it):")
    spam_map, safe_map = chip_labels("spam"), chip_labels("safe")
    st.pills("Spam-like examples", list(spam_map), key="chip_spam", label_visibility="collapsed",
             on_change=chip_clicked, args=("chip_spam", "spam"))
    st.pills("Safe examples", list(safe_map), key="chip_safe", label_visibility="collapsed",
             on_change=chip_clicked, args=("chip_safe", "safe"))
    b1, b2, _ = st.columns([1, 1, 2])
    b1.button(":material/shuffle: Shuffle examples", use_container_width=True, on_click=shuffle_chips)
    b2.button(":material/cleaning_services: Clear", use_container_width=True, on_click=clear_clicked)

    st.text_area(
        "Type or paste a custom message:",
        key="msg",
        height=110,
        max_chars=config.MAX_MESSAGE_CHARS,
        placeholder="Enter your own SMS or email here to test the model...",
    )
    st.button("Analyze Message", type="primary", use_container_width=True, on_click=analyze_clicked)

    if warning := st.session_state.pop("warning", None):
        st.warning(warning)

    res = st.session_state.last_result
    if res:
        spam_prob, ham_prob = res["spam_prob"], res["ham_prob"]
        is_spam = spam_prob / 100 >= threshold()
        st.write("")

        if is_spam:
            st.markdown(
                f'<div class="verdict-banner verdict-spam">🚨 SPAM DETECTED (Threshold: {threshold():.0%})</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="verdict-banner verdict-safe">✅ SAFE MESSAGE (HAM) (Threshold: {threshold():.0%})</div>',
                unsafe_allow_html=True,
            )

        card = "metric-card" if is_spam else "metric-card metric-card-safe"
        color = theme["spam_text"] if is_spam else theme["safe_text"]
        g_color = theme["spam_bar"] if is_spam else theme["safe_bar"]
        g_rgb = theme["spam_rgb"] if is_spam else theme["safe_rgb"]

        g_col, k_col = st.columns([1, 2])
        g_col.markdown(gauge_html(spam_prob, threshold(), g_color, g_rgb), unsafe_allow_html=True)
        k_col.markdown(
            '<div class="kpi-grid">'
            + kpi_card(card, "Verdict", "🚨 SPAM" if is_spam else "✅ SAFE", color)
            + kpi_card(card, "Spam Probability", f"{spam_prob:.1f}%", color)
            + kpi_card(card, "Safe Probability", f"{ham_prob:.1f}%")
            + "</div>",
            unsafe_allow_html=True,
        )
        st.write("")

        if res["flags"]:
            chips = "".join(f'<span class="flag-chip">{f}</span>' for f in res["flags"])
            st.markdown(f"**Red flags spotted**<br>{chips}", unsafe_allow_html=True)
            st.caption("Quick heuristics for context; they don't change the model's score.")

        f1_, f2_, f3_ = st.columns([1.4, 1, 1])
        f1_.caption("Was this prediction accurate?")
        if not res["rated"]:
            f2_.button("👍 Correct", use_container_width=True, on_click=rate, args=(True,))
            f3_.button("👎 Wrong", use_container_width=True, on_click=rate, args=(False,))
        else:
            f2_.caption("Thanks for the feedback!")

        scores = res["word_scores"]
        if not scores:
            st.info(
                "None of the words in this message are in the model's vocabulary, so the result only "
                "reflects the dataset's base rate. Treat it as unreliable (the model is English-only)."
            )
        else:
            with st.expander(":material/search: See why the AI made this decision", expanded=True):
                spam_terms, safe_terms = split_triggers(scores, config.TOP_TRIGGER_WORDS)
                st.markdown(
                    f'<div class="highlighted-box">{highlight_message(res["text"], spam_terms, safe_terms)}</div>',
                    unsafe_allow_html=True,
                )
                st.write("")
                if spam_terms:
                    st.markdown(f"🚨 **Spam triggers found:** {', '.join(spam_terms)}")
                if safe_terms:
                    st.markdown(f"✅ **Safe words found:** {', '.join(safe_terms)}")
                show_fig(contribution_chart(scores, theme, config.TOP_CHART_WORDS))
                st.caption("Contribution = the term's TF-IDF weight in this message × its spam log-ratio.")

# ------------------------------------------------------------------ TAB 2
with tab2:
    st.subheader(f"Model Evaluation (on {metrics['test_size']:,} unseen test messages)")
    mc = st.columns(4)
    mc[0].markdown(kpi_card("metric-card", "Accuracy", f"{metrics['accuracy']:.2f}%", theme["spam_text"]), unsafe_allow_html=True)
    mc[1].markdown(kpi_card("metric-card", "Precision", f"{metrics['precision']:.2f}%"), unsafe_allow_html=True)
    mc[2].markdown(kpi_card("metric-card", "Recall", f"{metrics['recall']:.2f}%"), unsafe_allow_html=True)
    mc[3].markdown(kpi_card("metric-card", "F1-Score", f"{metrics['f1']:.2f}%", theme["safe_text"]), unsafe_allow_html=True)

    st.divider()
    st.subheader("Threshold tuning")
    cur = threshold()
    p_, r_, f_ = metrics_at(metrics["y_test"], metrics["test_probs"], cur)
    tc = st.columns(3)
    tc[0].markdown(kpi_card("metric-card", f"Precision @ {cur:.0%}", fmt_pct(p_)), unsafe_allow_html=True)
    tc[1].markdown(kpi_card("metric-card", f"Recall @ {cur:.0%}", fmt_pct(r_)), unsafe_allow_html=True)
    tc[2].markdown(kpi_card("metric-card", f"F1 @ {cur:.0%}", fmt_pct(f_)), unsafe_allow_html=True)
    st.write("")
    show_fig(threshold_chart(threshold_curve(metrics["y_test"], metrics["test_probs"]), cur, theme))
    st.caption(
        "Raising the threshold flags fewer messages: precision (flagged messages that really are spam) "
        "tends to rise while recall (spam that gets caught) falls. Move the sidebar slider to see the dotted line move."
    )

    st.divider()
    show_fig(confusion_matrix_chart(metrics["cm"], theme))

    st.divider()
    st.subheader("Top Influential Words Learned by the Model")
    words, weights = top_spam_terms(bundle.model, bundle.vectorizer, config.TOP_GLOBAL_TERMS)
    show_fig(top_terms_chart(words, weights, theme))

# ------------------------------------------------------------------ TAB 3
with tab3:
    if st.session_state.history:
        df_hist = pd.DataFrame(st.session_state.history)
        st.dataframe(df_hist, use_container_width=True, hide_index=True)
        st.download_button(
            ":material/download: Export history (CSV)",
            data=df_hist.to_csv(index=False).encode("utf-8"),
            file_name="spam_check_history.csv",
            mime="text/csv",
        )
    else:
        st.info("No messages analyzed yet in this session. Test a message in the **Live Analyzer** tab!")
