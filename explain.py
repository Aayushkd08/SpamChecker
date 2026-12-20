"""Explainability helpers. No Streamlit imports, so everything here is unit-testable."""
import html
import random
import re

import numpy as np

import config

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
URL_RE = re.compile(r"(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|net|org|biz|info|xyz|ly)\b", re.I)
PHONE_RE = re.compile(r"(?<!\d)\+?\d[\d\s\-()]{8,}\d(?!\d)")
CURRENCY_RE = re.compile(r"[$£€₹]\s?\d|\b\d+\s?(?:usd|rs|inr)\b", re.I)
URGENCY_RE = re.compile(
    r"\b(urgent|immediately|final notice|act now|expires?|limited time|last chance|hurry)\b", re.I
)


def log_ratio(model) -> np.ndarray:
    """Per-feature log P(feature|spam) - log P(feature|ham)."""
    spam_idx = list(model.classes_).index(1)
    ham_idx = list(model.classes_).index(0)
    return model.feature_log_prob_[spam_idx] - model.feature_log_prob_[ham_idx]


def message_contributions(vec, feature_names, ratio) -> dict:
    """Actual contribution of each known term to THIS message: TF-IDF weight x spam log-ratio."""
    return {
        str(feature_names[i]): float(w * ratio[i]) for i, w in zip(vec.indices, vec.data)
    }


def split_triggers(scores: dict, n: int = config.TOP_TRIGGER_WORDS):
    """Top spam and safe terms. Filtering by sign first guarantees the two lists never overlap."""
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    spam = [w for w, s in ordered if s > 0][:n]
    safe = [w for w, s in reversed(ordered) if s < 0][:n]
    return spam, safe


def red_flags(text: str) -> list:
    """Intuitive heuristics shown as chips. They are NOT inputs to the model."""
    flags = []
    if URL_RE.search(text):
        flags.append("🔗 Contains a link")
    if PHONE_RE.search(text):
        flags.append("📞 Phone number")
    if CURRENCY_RE.search(text):
        flags.append("💰 Money amount")
    if URGENCY_RE.search(text):
        flags.append("⏰ Urgency wording")
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= config.CAPS_MIN_LETTERS:
        if sum(c.isupper() for c in letters) / len(letters) >= config.CAPS_RATIO:
            flags.append("🔠 Mostly ALL-CAPS")
    bangs = text.count("!")
    if bangs >= config.EXCLAMATION_MIN:
        flags.append(f"❗ {bangs} exclamation marks")
    return flags


def _component_words(terms) -> set:
    """Unigrams and the parts of bigrams ('click here' -> 'click', 'here')."""
    return {part for t in terms for part in t.lower().split()}


def highlight_message(text: str, spam_terms, safe_terms) -> str:
    """HTML-escape the message and wrap trigger words in spans.

    Works on the raw text token by token (so escaping never splits a word like "don't"),
    and bigram triggers highlight both of their words.
    """
    spam_words = _component_words(spam_terms)
    safe_words = _component_words(safe_terms) - spam_words

    def lookup(word: str, bucket: set) -> bool:
        low = word.lower()
        return low in bucket or low.split("'")[0] in bucket

    out, last = [], 0
    for m in WORD_RE.finditer(text):
        out.append(html.escape(text[last : m.start()]))
        word = m.group(0)
        safe_word = html.escape(word)
        if lookup(word, spam_words):
            out.append(f'<span class="tag-spam">{safe_word}</span>')
        elif lookup(word, safe_words):
            out.append(f'<span class="tag-safe">{safe_word}</span>')
        else:
            out.append(safe_word)
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def analyze_message(text: str, model, vectorizer) -> dict:
    vec = vectorizer.transform([text])
    probs = model.predict_proba(vec)[0]
    classes = list(model.classes_)
    scores = message_contributions(vec, vectorizer.get_feature_names_out(), log_ratio(model))
    return {
        "text": text,
        "ham_prob": float(probs[classes.index(0)] * 100),
        "spam_prob": float(probs[classes.index(1)] * 100),
        "word_scores": scores,
        "flags": red_flags(text),
        "rated": False,
    }


def pick_verified_example(candidates, target_class, model, vectorizer, min_conf=config.EXAMPLE_MIN_CONF):
    """Random candidate the model is confident about; otherwise the single most confident one."""
    col = list(model.classes_).index(target_class)
    probs = model.predict_proba(vectorizer.transform(candidates))[:, col]
    valid = [c for c, p in zip(candidates, probs) if p >= min_conf]
    if valid:
        return random.choice(valid)
    return candidates[int(np.argmax(probs))]


def top_spam_terms(model, vectorizer, n: int = config.TOP_GLOBAL_TERMS):
    """Cleanest globally spammy terms (ascending, so a barh puts the strongest on top)."""
    names = vectorizer.get_feature_names_out()
    ratio = log_ratio(model)
    clean = [
        i
        for i, w in enumerate(names)
        if not any(b in w for b in config.BLOCKED_TERMS) and re.fullmatch(r"[a-z ]{3,}", w)
    ]
    top = sorted(clean, key=lambda i: ratio[i])[-n:]
    return [str(names[i]) for i in top], ratio[top]


def sample_verified(candidates, target_class, model, vectorizer, k=config.N_CHIPS,
                    min_conf=config.EXAMPLE_MIN_CONF):
    """k distinct examples the model is confident about (topped up with the next most confident)."""
    col = list(model.classes_).index(target_class)
    probs = model.predict_proba(vectorizer.transform(candidates))[:, col]
    valid = [c for c, p in zip(candidates, probs) if p >= min_conf]
    chosen = random.sample(valid, min(k, len(valid)))
    if len(chosen) < k:
        ranked = [candidates[i] for i in np.argsort(-probs) if candidates[i] not in chosen]
        chosen += ranked[: k - len(chosen)]
    return chosen


def metrics_at(y_true, probs, threshold: float):
    """(precision, recall, f1) at one threshold; NaN where undefined (e.g. nothing flagged)."""
    y = np.asarray(y_true).astype(bool)
    pred = np.asarray(probs) >= threshold
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else (0.0 if tp + fp + fn else float("nan"))
    return precision, recall, f1


def threshold_curve(y_true, probs, thresholds=None) -> dict:
    thresholds = np.arange(0.05, 0.951, 0.05) if thresholds is None else np.asarray(thresholds)
    rows = [metrics_at(y_true, probs, t) for t in thresholds]
    return {
        "thresholds": thresholds,
        "precision": [r[0] for r in rows],
        "recall": [r[1] for r in rows],
        "f1": [r[2] for r in rows],
    }
