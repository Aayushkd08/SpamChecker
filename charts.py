"""Matplotlib figures styled for the dark amber theme."""
import matplotlib.pyplot as plt

import config

C = config.COLORS


def _style(fig, ax):
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["panel"])
    ax.tick_params(colors=C["text"])
    for spine in ax.spines.values():
        spine.set_color(C["spine"])


def contribution_chart(word_scores: dict, top_n: int = config.TOP_CHART_WORDS):
    top = sorted(word_scores.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
    top.reverse()
    labels = [w for w, _ in top]
    vals = [s for _, s in top]
    fig, ax = plt.subplots(figsize=(7, 2.4))
    _style(fig, ax)
    ax.barh(labels, vals, color=[C["spam"] if v > 0 else C["safe"] for v in vals], alpha=0.92)
    ax.axvline(0, color=C["muted"], linewidth=0.8)
    ax.set_title("Contribution to this message's score (← Safe | Spam →)", color=C["title"], fontsize=10)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    return fig


def confusion_matrix_chart(cm):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    _style(fig, ax)
    ax.imshow(cm, cmap="YlOrBr", alpha=0.88)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Safe", "Predicted Spam"], color=C["text"])
    ax.set_yticklabels(["Actual Safe", "Actual Spam"], color=C["text"])
    ax.set_title("Confusion Matrix (Test Set)", color=C["title"], pad=12)
    names = [["True Neg", "False Pos"], ["False Neg", "True Pos"]]
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            ax.text(
                j, i, f"{names[i][j]}\n{val:,}",
                ha="center", va="center", fontsize=11, fontweight="bold",
                color=C["bg"] if val > cm.max() * 0.5 else C["title"],
            )
    fig.tight_layout()
    return fig


def top_terms_chart(words, scores):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _style(fig, ax)
    ax.barh(words, scores, color=C["spam"], alpha=0.92)
    ax.set_title(f"Top {len(words)} Spam Indicator Terms (Log-Probability Ratio)", color=C["title"])
    ax.set_xlabel("Spam Weight", color=C["muted"])
    return fig
