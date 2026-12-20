# AI Spam Detector

Streamlit app that classifies SMS/email text as Spam or Safe (Ham) using TF-IDF + Multinomial Naive Bayes,
with word-level explanations and red-flag heuristics.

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
| `styles.css` | "Amber Defense" theme |
| `tests/` | `pytest` unit tests (no Kaggle download needed) |

## Test
```bash
pytest
```

## Notes
- English text only; Hinglish/Kannada input will be classified unreliably.
- "Feedback agreement" is the share of 👍 clicks, not a true accuracy. Wrong predictions are logged to
  `data/feedback.csv` so they can be reviewed or used for retraining.
