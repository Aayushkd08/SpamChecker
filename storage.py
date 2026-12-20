"""Persist user feedback so wrong predictions can be reviewed / used for retraining."""
import csv
from datetime import datetime

import config

FIELDS = ["timestamp", "message", "spam_prob", "predicted", "user_says_correct"]


def log_feedback(message: str, spam_prob: float, predicted: str, correct: bool) -> None:
    config.FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_file = not config.FEEDBACK_PATH.exists()
    with config.FEEDBACK_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "message": message,
                "spam_prob": round(spam_prob, 2),
                "predicted": predicted,
                "user_says_correct": correct,
            }
        )
