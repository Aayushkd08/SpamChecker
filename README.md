# AI Spam Detector

Streamlit app that classifies SMS/email text as Spam or Safe (Ham) using TF-IDF + Multinomial Naive Bayes,
with word-level explanations, red-flag heuristics, a circular spam gauge, clickable example chips,
a threshold-tuning chart and selectable themes.

## Run
```bash
pip install -r requirements.txt
# Kaggle credentials are needed for kagglehub dataset downloads
streamlit run app.py
```

## Project layout
| File | Purpose |
|---|---|
| `app.py` | Streamlit UI and session state |
| `config.py` | All tunable constants and chart colours |
| `model.py` | Dataset loading, training, held-out evaluation |
| `explain.py` | Contributions, trigger words, highlighting, red flags (no Streamlit, fully testable) |
| `charts.py` | Matplotlib figures |
| `storage.py` | Feedback logging to `data/feedback.csv` |
| `examples.py` | Quick-test messages |
| `themes.py` | Three colour themes (Amber Defense, Ocean Blue, Daylight) and CSS-variable builder |
| `styles.css` | Shared stylesheet driven by the theme variables |
| `tests/` | `pytest` unit tests (no Kaggle download needed) |

## Test
```bash
pytest
```

## Notes
- Streamlit's own widgets (dataframes, dropdown menus) follow Streamlit's light/dark setting, not the app theme.
  With the Daylight theme, choose Light in the ⋮ menu → Settings for a fully matching look.
- English text only; Hinglish/Kannada input will be classified unreliably.
- "Feedback agreement" is the share of 👍 clicks, not a true accuracy. Wrong predictions are logged to
  `data/feedback.csv` so they can be reviewed or used for retraining.
