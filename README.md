AI Spam Detector

A Streamlit web app that classifies an SMS or email as Spam or Safe (Ham) and explains why. Built with Python, scikit-learn (TF-IDF + Multinomial Naive Bayes), Pandas, Matplotlib and Streamlit.

Features
Live Analyzer: paste a message and get a spam probability, a circular gauge with your threshold marked, and a Spam/Safe verdict.
Explainability: trigger words highlighted in the message, plus a chart of each word's real contribution (TF-IDF weight × spam log-ratio).
Red-flag chips: quick heuristics for links, phone numbers, money amounts, urgency wording, ALL-CAPS and exclamation marks. They are shown for context and do not change the score.
Example chips: click a spam-like or safe example to load and analyze it instantly; shuffle for new ones.
Model Insights: accuracy, precision, recall, F1, confusion matrix, top spam terms, and a threshold-tuning chart showing precision/recall as the sidebar slider moves.
Session History: de-duplicated checks (with a counter) and CSV export.
Themes: Amber Defense (dark), Ocean Blue (dark) and Daylight (light), switchable in the sidebar.
Feedback: 👍/👎 ratings are logged to data/feedback.csv for later review or retraining.
Quick start
bash
pip install -r requirements.txt
streamlit run app.py

The first launch downloads two Kaggle datasets with kagglehub and trains the model (a spinner is shown). You need Kaggle credentials configured (KAGGLE_USERNAME / KAGGLE_KEY environment variables or ~/.kaggle/kaggle.json). Requires Python 3.9+ and Streamlit 1.44+.

How it works
Data: the SMS Spam Collection and a Spam Mails (email) dataset are merged and de-duplicated.
Evaluation: a stratified 80/20 split gives the held-out metrics shown in the app.
Final model: refit on all rows, using TF-IDF (1-2 grams, 5,000 features) and Multinomial Naive Bayes.
Explanation: for each term in your message, contribution = TF-IDF weight × (log P(term|spam) − log P(term|ham)).
Project layout
File	Purpose
app.py	Streamlit UI, session state and callbacks
config.py	All tunable constants (datasets, model settings, limits, heuristics)
model.py	Dataset loading, training, held-out evaluation
explain.py	Contributions, triggers, highlighting, red flags, threshold metrics (no Streamlit, fully testable)
charts.py	Matplotlib figures, themed
themes.py	The three colour themes and the CSS-variable builder
styles.css	Shared stylesheet driven by the theme variables
storage.py	Feedback logging to data/feedback.csv
examples.py	Quick-test sample messages
tests/	pytest suite, including a headless app smoke test (no Kaggle download needed)
Tests
bash
pytest
Limitations
English only. Hinglish or Kannada text will be classified unreliably, and the app warns when none of a message's words are in the model's vocabulary.
The SMS and email datasets differ a lot in style, so one shared model is a compromise.
"Feedback agreement" is the share of 👍 ratings from a handful of clicks, not a true accuracy.
data/feedback.csv is lost on hosts with an ephemeral disk (for example Streamlit Cloud).
Streamlit's own widgets (dataframes, dropdown menus) follow Streamlit's light/dark setting, not the app theme. With Daylight, choose Light under the ⋮ menu → Settings for a fully matching look.
