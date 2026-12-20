"""Matplotlib figures. Every function takes the active theme dict from themes.THEMES."""
import matplotlib.pyplot as plt
import numpy as np

import config


def _style(fig, ax, t):
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["panel"])
    ax.tick_params(colors=t["soft"])
    for spine in ax.spines.values():
        spine.set_color(t["spine"])


def contribution_chart(word_scores: dict, t: dict, top_n: int = config.TOP_CHART_WORDS):
    top = sorted(word_scores.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
    top.reverse()
    labels = [w for w, _ in top]
    vals = [s for _, s in top]
    fig, ax = plt.subplots(figsize=(7, 2.4))
    _style(fig, ax, t)
    ax.barh(labels, vals, color=[t["spam_bar"] if v > 0 else t["safe_bar"] for v in vals], alpha=0.92)
    ax.axvline(0, color=t["muted"], linewidth=0.8)
    ax.set_title("Contribution to this message's score (← Safe | Spam →)", color=t["text"], fontsize=10)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    return fig


def confusion_matrix_chart(cm, t: dict):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    _style(fig, ax, t)
    ax.imshow(cm, cmap="YlOrBr" if t["mode"] == "dark" else "Oranges", alpha=0.88)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Safe", "Predicted Spam"], color=t["soft"])
    ax.set_yticklabels(["Actual Safe", "Actual Spam"], color=t["soft"])
    ax.set_title("Confusion Matrix (Test Set)", color=t["text"], pad=12)
    names = [["True Neg", "False Pos"], ["False Neg", "True Pos"]]
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            ax.text(j, i, f"{names[i][j]}\n{val:,}", ha="center", va="center", fontsize=11,
                    fontweight="bold", color="#0D0B07" if val > cm.max() * 0.5 else t["text"])
    fig.tight_layout()
    return fig


def top_terms_chart(words, scores, t: dict):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _style(fig, ax, t)
    ax.barh(words, scores, color=t["spam_bar"], alpha=0.92)
    ax.set_title(f"Top {len(words)} Spam Indicator Terms (Log-Probability Ratio)", color=t["text"])
    ax.set_xlabel("Spam Weight", color=t["muted"])
    return fig


def threshold_chart(curve: dict, current: float, t: dict):
    """Precision / recall / F1 on the held-out test set as the spam threshold moves."""
    x = np.asarray(curve["thresholds"])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    _style(fig, ax, t)
    ax.plot(x, curve["precision"], color=t["spam_bar"], linewidth=2.2, marker="o", markersize=3, label="Precision")
    ax.plot(x, curve["recall"], color=t["safe_bar"], linewidth=2.2, marker="o", markersize=3, label="Recall")
    ax.plot(x, curve["f1"], color=t["accent"], linewidth=1.6, linestyle="--", label="F1")
    ax.axvline(current, color=t["text"], linewidth=1.2, linestyle=":")
    ax.text(current, 1.02, f" {current:.0%}", color=t["text"], fontsize=9, va="bottom")
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Spam threshold", color=t["muted"])
    ax.set_title("Precision vs. recall as the threshold moves (test set)", color=t["text"], fontsize=11)
    legend = ax.legend(facecolor=t["panel"], edgecolor=t["spine"], labelcolor=t["soft"], loc="lower left")
    legend.get_frame().set_alpha(0.9)
    fig.tight_layout()
    return fig
