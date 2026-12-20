# ==============================================================================
# AI SPAM DETECTOR - Streamlit app
# Run with:  streamlit run app.py
# ==============================================================================
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

import config
from charts import confusion_matrix_chart, contribution_chart, top_terms_chart
from examples import SAFE_EXAMPLES, SPAM_EXAMPLES
from explain import (
    analyze_message,
    highlight_message,
    pick_verified_example,
    split_triggers,
    top_spam_terms,
)
from model import train_model
from storage import log_feedback

st.set_page_config(page_title="AI Spam Detector", page_icon=":material/shield:", layout="wide")
st.markdown(f"<style>{config.CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

bundle = train_model()
metrics = bundle.metrics

# ------------------------------------------------------------------ session state
for key, default in {
    "msg": "",
    "history": [],
    "last_result": None,
    "feedback": {"correct": 0, "wrong": 0},
}.items():
    st.session_state.setdefault(key, default)


# ------------------------------------------------------------------ callbacks
def threshold() -> float:
    return st.session_state.get("spam_threshold_slider", config.DEFAULT_THRESHOLD)


def label_for(spam_prob: float) -> str:
    return "SPAM" if spam_prob / 100 >= threshold() else "SAFE"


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


def example_clicked(examples: list, target_class: int) -> None:
    b = train_model()
    st.session_state.msg = pick_verified_example(
        examples, target_class, b.model, b.vectorizer, config.EXAMPLE_MIN_CONF
    )
    run_analysis(st.session_state.msg)  # auto-analyze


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


def kpi_card(css_class: str, label: str, value: str, color: str = "") -> str:
    style = f' style="color:{color};"' if color else ""
    return (
        f'<div class="{css_class}"><div class="metric-label">{label}</div>'
        f'<div class="metric-value"{style}>{value}</div></div>'
    )


def show_fig(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### :material/shield: AI Spam Detector")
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
        help="Messages with Spam probability ≥ this value are flagged as SPAM.",
        key="spam_threshold_slider",
    )

    fb = st.session_state.feedback
    total_fb = fb["correct"] + fb["wrong"]
    if total_fb:
        st.caption(
            f"Feedback agreement: **{fb['correct'] / total_fb:.0%}** ({fb['correct']}/{total_fb} ratings). "
            "A small sample, so not a true accuracy. Wrong predictions are saved to `data/feedback.csv`."
        )

    st.button(
        ":material/delete: Clear Check History",
        use_container_width=True,
        key="clear_history_btn",
        on_click=clear_history,
    )
    st.caption("Built for AI Micro-Project")

# ------------------------------------------------------------------ header & tabs
st.title(":material/shield: AI Spam Detector")
st.caption("Analyze any SMS or email to check if it's Spam or Safe (Ham) with trigger-word explainability.")

tab1, tab2, tab3 = st.tabs(
    [":material/search: Live Analyzer", ":material/analytics: Model Insights", ":material/history: Session History"]
)

# ------------------------------------------------------------------ TAB 1
with tab1:
    st.caption("Quick Examples (click to load and analyze instantly):")
    c1, c2, c3 = st.columns(3)
    c1.button(":material/warning: Spam Example", use_container_width=True,
              on_click=example_clicked, args=(SPAM_EXAMPLES, 1))
    c2.button(":material/check_circle: Safe Example", use_container_width=True,
              on_click=example_clicked, args=(SAFE_EXAMPLES, 0))
    c3.button(":material/cleaning_services: Clear", use_container_width=True, on_click=clear_clicked)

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
        color = "#FBBF24" if is_spam else "#4ade80"
        m1, m2, m3 = st.columns(3)
        m1.markdown(kpi_card(card, "Verdict", "🚨 SPAM" if is_spam else "✅ SAFE", color), unsafe_allow_html=True)
        m2.markdown(kpi_card(card, "Spam Probability", f"{spam_prob:.1f}%", color), unsafe_allow_html=True)
        m3.markdown(kpi_card(card, "Safe Probability", f"{ham_prob:.1f}%"), unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="prob-bar-bg"><div class="prob-bar-fill" style="width: {spam_prob:.1f}%;"></div></div>
            <div class="prob-labels"><span>Safe ({ham_prob:.1f}%)</span><span>Spam ({spam_prob:.1f}%)</span></div>
            """,
            unsafe_allow_html=True,
        )

        # Red-flag chips (heuristics only, not model inputs)
        if res["flags"]:
            chips = "".join(f'<span class="flag-chip">{f}</span>' for f in res["flags"])
            st.markdown(f"**Red flags spotted**<br>{chips}", unsafe_allow_html=True)
            st.caption("Quick heuristics for context; they don't change the model's score.")

        # Feedback
        f1_, f2_, f3_ = st.columns([1.4, 1, 1])
        f1_.caption("Was this prediction accurate?")
        if not res["rated"]:
            f2_.button("👍 Correct", use_container_width=True, on_click=rate, args=(True,))
            f3_.button("👎 Wrong", use_container_width=True, on_click=rate, args=(False,))
        else:
            f2_.caption("Thanks for the feedback!")

        # Explanation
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
                show_fig(contribution_chart(scores, config.TOP_CHART_WORDS))
                st.caption("Contribution = the term's TF-IDF weight in this message × its spam log-ratio.")

# ------------------------------------------------------------------ TAB 2
with tab2:
    st.subheader(f"Model Evaluation (on {metrics['test_size']:,} unseen test messages)")
    mc = st.columns(4)
    mc[0].markdown(kpi_card("metric-card", "Accuracy", f"{metrics['accuracy']:.2f}%", "#FBBF24"), unsafe_allow_html=True)
    mc[1].markdown(kpi_card("metric-card", "Precision", f"{metrics['precision']:.2f}%"), unsafe_allow_html=True)
    mc[2].markdown(kpi_card("metric-card", "Recall", f"{metrics['recall']:.2f}%"), unsafe_allow_html=True)
    mc[3].markdown(kpi_card("metric-card", "F1-Score", f"{metrics['f1']:.2f}%", "#4ade80"), unsafe_allow_html=True)

    st.write("")
    show_fig(confusion_matrix_chart(metrics["cm"]))

    st.divider()
    st.subheader("Top Influential Words Learned by the Model")
    words, weights = top_spam_terms(bundle.model, bundle.vectorizer, config.TOP_GLOBAL_TERMS)
    show_fig(top_terms_chart(words, weights))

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
