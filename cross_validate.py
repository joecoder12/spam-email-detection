"""Check that the results are stable with 5-fold cross-validation."""
import json
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from spam_detector.data import SEED, load_emails
from spam_detector.models import build_models, build_vectorizer

NEURAL_MODELS = ["Perceptron", "MLP (1 hidden layer)", "MLP (2 hidden layers)"]


def main():
    emails, _ = load_emails()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    for name in NEURAL_MODELS:
        # The pipeline fits TF-IDF again inside each fold, on that fold's training emails only.
        pipeline = make_pipeline(build_vectorizer(), build_models()[name])
        scores = cross_val_score(pipeline, emails["text"], emails["label"], cv=folds, scoring="f1", n_jobs=5)
        results[name] = {"f1_mean": round(float(scores.mean()), 4), "f1_std": round(float(scores.std()), 4)}
        print(f"{name:<24}F1 {scores.mean():.4f} ± {scores.std():.4f}")
    Path("results").mkdir(exist_ok=True)
    Path("results/cross_validation.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
