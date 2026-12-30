"""Metrics, charts and a look at which words a model relies on."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def spam_scores(model, features):
    """Score for ranking emails. The perceptron has no probabilities, so use its decision value."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    return model.decision_function(features)


def score_model(model, features, labels):
    """Spam is the positive class."""
    predicted = model.predict(features)
    _, false_positives, false_negatives, _ = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "precision": round(float(precision_score(labels, predicted)), 4),
        "recall": round(float(recall_score(labels, predicted)), 4),
        "f1": round(float(f1_score(labels, predicted)), 4),
        "roc_auc": round(float(roc_auc_score(labels, spam_scores(model, features))), 4),
        "false_positives": int(false_positives),
        "false_negatives": int(false_negatives),
        "errors": int(false_positives + false_negatives),
    }


def top_words(model, vectorizer, count=10):
    """Words that push a linear model most strongly towards spam and towards ham."""
    words = vectorizer.get_feature_names_out()
    order = np.argsort(model.coef_[0])
    return {"spam": list(words[order[::-1][:count]]), "ham": list(words[order[:count]])}


def save_charts(models, features, labels, folder):
    names = ["Perceptron", "MLP (1 hidden layer)", "MLP (2 hidden layers)"]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, name in zip(axes, names):
        ConfusionMatrixDisplay.from_predictions(
            labels, models[name].predict(features), display_labels=["Ham", "Spam"],
            cmap="Blues", colorbar=False, ax=axis,
        )
        axis.set_title(name)
    figure.tight_layout()
    figure.savefig(folder / "confusion_matrices.png", dpi=120)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 5))
    for name, model in models.items():
        scores = spam_scores(model, features)
        false_rate, true_rate, _ = roc_curve(labels, scores)
        axis.plot(false_rate, true_rate, label=f"{name} (AUC {roc_auc_score(labels, scores):.4f})")
    axis.set(xlim=(0, 0.2), ylim=(0.8, 1.0), title="ROC curves (zoomed to the top-left corner)",
             xlabel="False positive rate", ylabel="True positive rate")
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(folder / "roc_curves.png", dpi=120)
    plt.close(figure)
