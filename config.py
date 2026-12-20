"""Central configuration: tweak behaviour here instead of hunting for magic numbers."""
from pathlib import Path

BASE_DIR = Path(__file__).parent
CSS_PATH = BASE_DIR / "styles.css"
FEEDBACK_PATH = BASE_DIR / "data" / "feedback.csv"

# --- Datasets (Kaggle) ---
SMS_DATASET = "uciml/sms-spam-collection-dataset"
EMAIL_DATASET = "venky73/spam-mails-dataset"

# --- Model ---
NGRAM_RANGE = (1, 2)
MAX_FEATURES = 5000
TEST_SIZE = 0.2
RANDOM_STATE = 42

# --- UI behaviour ---
DEFAULT_THRESHOLD = 0.50
EXAMPLE_MIN_CONF = 0.75        # confidence a quick example must reach to be "verified"
MAX_MESSAGE_CHARS = 5000       # input guardrail
TOP_TRIGGER_WORDS = 6          # spam / safe triggers listed per message
TOP_CHART_WORDS = 5            # bars in the per-message impact chart
TOP_GLOBAL_TERMS = 12          # bars in the global spam-terms chart

# --- Red-flag heuristics (shown as chips, NOT fed to the model) ---
CAPS_MIN_LETTERS = 10
CAPS_RATIO = 0.5
EXCLAMATION_MIN = 2

# --- Tokens hidden from the global chart (dataset artefacts) ---
BLOCKED_TERMS = {"viagra", "cialis", "paliourg", "biz", "150p", "2004", "cs", "tone"}

# --- Chart colours (match styles.css) ---
COLORS = {
    "bg": "#0D0B07",
    "panel": "#14110C",
    "spine": "#3d3119",
    "text": "#e7e5e4",
    "title": "#FAFAFA",
    "muted": "#a8a29e",
    "spam": "#F59E0B",
    "safe": "#4ADE80",
}
