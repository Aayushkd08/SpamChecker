"""Dataset loading, training and held-out evaluation (cached by Streamlit)."""
import os
from typing import NamedTuple

import kagglehub
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

import config


class TrainedModel(NamedTuple):
    model: MultinomialNB
    vectorizer: TfidfVectorizer
    total_rows: int
    metrics: dict


def load_data() -> pd.DataFrame:
    """Merge the SMS and email datasets into one deduplicated frame (label_num, message)."""
    p1 = kagglehub.dataset_download(config.SMS_DATASET)
    df1 = pd.read_csv(os.path.join(p1, "spam.csv"), encoding="latin-1")[["v1", "v2"]]
    df1.columns = ["label", "message"]
    df1["label_num"] = df1["label"].map({"ham": 0, "spam": 1})
    df1 = df1[["label_num", "message"]]

    p2 = kagglehub.dataset_download(config.EMAIL_DATASET)
    df2 = pd.read_csv(os.path.join(p2, "spam_ham_dataset.csv"))[["label_num", "text"]]
    df2.columns = ["label_num", "message"]

    df = pd.concat([df1, df2], ignore_index=True)
    return df.dropna(subset=["message"]).drop_duplicates(subset="message")


def _new_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=config.NGRAM_RANGE, max_features=config.MAX_FEATURES)


@st.cache_resource(show_spinner="Downloading datasets and training the model…")
def train_model() -> TrainedModel:
    df = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["label_num"],
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=df["label_num"],
    )

    vec = _new_vectorizer()
    eval_model = MultinomialNB().fit(vec.fit_transform(X_train), y_train)
    X_test_vec = vec.transform(X_test)
    y_pred = eval_model.predict(X_test_vec)
    test_probs = eval_model.predict_proba(X_test_vec)[:, list(eval_model.classes_).index(1)]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred) * 100,
        "precision": precision_score(y_test, y_pred) * 100,
        "recall": recall_score(y_test, y_pred) * 100,
        "f1": f1_score(y_test, y_pred) * 100,
        "cm": confusion_matrix(y_test, y_pred),
        "test_size": len(y_test),
        "y_test": y_test.to_numpy(),      # kept for the threshold-tuning chart
        "test_probs": test_probs,
    }

    # Refit on all deduplicated rows for live inference
    final_vec = _new_vectorizer()
    final_model = MultinomialNB().fit(final_vec.fit_transform(df["message"]), df["label_num"])
    return TrainedModel(final_model, final_vec, len(df), metrics)
