# AI Spam Detector

An interactive **Streamlit** application that classifies English SMS and email messages as **Spam** or **Safe (Ham)** using a **TF-IDF + Multinomial Naive Bayes** pipeline. Beyond binary verdicts, the app exposes token-level log-ratio contributions, safe HTML trigger highlighting, heuristic red-flag badges, an adjustable decision threshold with a circular spam gauge, confidence-sampled example chips, held-out evaluation charts, deduplicated session history with CSV export, and persistent user-feedback logging.

---

## Table of Contents

- [Features & Workflows](#features--workflows)
- [Architecture & Data Pipeline](#architecture--data-pipeline)
- [Module-by-Module Reference](#module-by-module-reference)
- [Project Layout](#project-layout)
- [Setup & Installation](#setup--installation)
- [Running & Testing](#running--testing)
- [Configuration Reference](#configuration-reference)
- [Data & Persistence Schema](#data--persistence-schema)
- [Limitations, Edge Cases & Security Notes](#limitations-edge-cases--security-notes)

---

## Features & Workflows

### 1. Live Analyzer (`app.py`, `explain.py`, `examples.py`)
- **Verified Example Chips:** Samples `N_CHIPS` (4) spam and safe candidates from `SPAM_EXAMPLES` and `SAFE_EXAMPLES` using `sample_verified()` against `EXAMPLE_MIN_CONF` (0.75), falling back to highest-probability candidates if fewer pass. Clicking a chip sets `st.session_state.msg`, resets the pill widget so it can be re-clicked, and immediately runs analysis.
- **Custom Input & Guardrails:** Accepts up to `MAX_MESSAGE_CHARS` (5,000) characters; trims whitespace and warns if empty.
- **Verdict & Gauge:** Compares `spam_prob / 100` against the sidebar threshold slider (`0.20`–`0.90`, step `0.05`, default `0.50`), rendering a verdict banner, radial gauge with threshold tick rotation, and KPI cards (`Verdict`, `Spam Probability`, `Safe Probability`).
- **Token-Level Explainability:** Computes per-term contributions via `message_contributions()`, splits non-overlapping spam (`s > 0`) and safe (`s < 0`) triggers via `split_triggers()`, highlights raw text with `highlight_message()` (preserving contractions and bigram components), and plots a horizontal bar chart (`contribution_chart()`).
- **Heuristic Red Flags:** `red_flags()` checks for links/domains (`URL_RE`), phone numbers (`PHONE_RE`), currency/amounts (`CURRENCY_RE`), urgency terms (`URGENCY_RE`), ALL-CAPS ratios, and exclamation counts. These chips are strictly informational and do not alter the model probability.
- **Feedback Ratings:** `👍` / `👎` buttons update session feedback counters once per result (`res["rated"]`) and log to `data/feedback.csv`.

### 2. Model Insights (`app.py`, `model.py`, `explain.py`, `charts.py`)
- **Held-Out Metrics:** Displays Accuracy, Precision, Recall, and F1-Score computed on the stratified test split (`test_size`).
- **Interactive Threshold Tuning:** Recomputes Precision, Recall, and F1 at the current slider threshold via `metrics_at()` (NaN-safe via `fmt_pct()`) and plots the `0.05`–`0.95` sweep with `threshold_chart()`.
- **Diagnostics & Vocabulary:** Renders a confusion matrix (`confusion_matrix_chart()`) and global top spam terms (`top_spam_terms()` + `top_terms_chart()`) after filtering dataset artifacts in `BLOCKED_TERMS`.

### 3. Session History (`app.py`)
- Stores checks newest-first in `st.session_state.history`.
- Re-analyzing an identical message increments `Checks` and moves the entry to the top instead of duplicating rows.
- Columns: `Time` (`%H:%M:%S`), `Verdict`, `Spam %`, `Checks`, `Message`.
- Supports UTF-8 CSV download (`spam_check_history.csv`).

---

## Architecture & Data Pipeline

1. **Ingestion & Deduplication (`model.py:load_data`)**
   - Downloads `uciml/sms-spam-collection-dataset` (`spam.csv`, `latin-1`, columns `v1`/`v2`, mapped `ham -> 0`, `spam -> 1`).
   - Downloads `venky73/spam-mails-dataset` (`spam_ham_dataset.csv`, columns `label_num`/`text`).
   - Concatenates both frames, drops null `message` values, and deduplicates on `message`.
2. **Evaluation Split & Dual Fit (`model.py:train_model`, cached with `@st.cache_resource`)**
   - Splits deduplicated data with `train_test_split(..., test_size=0.2, random_state=42, stratify=df["label_num"])`.
   - Fits an evaluation `TfidfVectorizer` + `MultinomialNB` on `X_train` to capture held-out metrics, confusion matrix, `y_test`, and `test_probs`.
   - Refits a second `TfidfVectorizer` + `MultinomialNB` on **all** deduplicated rows and returns a `TrainedModel(model, vectorizer, total_rows, metrics)` namedtuple for live inference.
3. **Inference & Explainability (`explain.py`)**
   - Zero Streamlit dependency so scoring, highlighting, heuristics, sampling, and threshold math can be tested directly with `pytest`.

---

## Module-by-Module Reference

| File | Key Symbols | Responsibilities |
|---|---|---|
| `app.py` | `new_chips`, `chip_labels`, `add_to_history`, `run_analysis`, `rate`, `gauge_html`, `kpi_card` | UI layout, callbacks, session state, sidebar controls, three tabs, CSV export |
| `config.py` | `BASE_DIR`, `CSS_PATH`, `FEEDBACK_PATH`, `BLOCKED_TERMS` | Paths, Kaggle dataset slugs, TF-IDF/split constants, UI limits, heuristic thresholds |
| `model.py` | `TrainedModel`, `load_data`, `train_model` | Dataset download/merge, stratified evaluation, cached full-dataset refit |
| `explain.py` | `log_ratio`, `message_contributions`, `split_triggers`, `red_flags`, `highlight_message`, `analyze_message`, `pick_verified_example`, `sample_verified`, `top_spam_terms`, `metrics_at`, `threshold_curve` | Pure-Python scoring, explainability, HTML highlighting, heuristics, evaluation curves |
| `charts.py` | `contribution_chart`, `confusion_matrix_chart`, `top_terms_chart`, `threshold_chart` | Theme-aware Matplotlib figure builders (`_style` applies `bg`, `panel`, `soft`, `spine`) |
| `examples.py` | `SPAM_EXAMPLES`, `SAFE_EXAMPLES` | 30 spam and 30 safe test messages |
| `storage.py` | `FIELDS`, `log_feedback` | Creates `data/` if needed and appends CSV feedback rows |
| `pytest.ini` | `[pytest]` | Sets `pythonpath = .` and `testpaths = tests` |
| `requirements.txt` | — | `streamlit>=1.44`, `pandas`, `scikit-learn`, `matplotlib`, `kagglehub`, `pytest` |

---

## Project Layout

- `app.py` — Streamlit application entry point (provided)
- `charts.py` — Matplotlib visualization helpers (provided)
- `config.py` — Central configuration constants (provided)
- `examples.py` — Quick-test spam and safe message pools (provided)
- `explain.py` — Explainability, red-flag heuristics, and threshold metrics (provided)
- `model.py` — Dataset loading, training, and evaluation (provided)
- `pytest.ini` — Pytest configuration (provided)
- `README.md` — Concise project overview (provided)
- `requirements.txt` — Python dependencies (provided)
- `storage.py` — Feedback CSV logger (provided)
- `styles.css` — Referenced stylesheet; **not included in provided context**
- `themes.py` — Referenced theme registry (`THEMES`, `build_css`); **not included in provided context**
- `tests/test_app_smoke.py`, `tests/test_explain.py`, `tests/test_themes.py` — Referenced test suite; **not included in provided context**

---

## Setup & Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
