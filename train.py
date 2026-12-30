"""Train and compare the five models, then save the results and the best model."""
import json
import time
from pathlib import Path

import joblib

from spam_detector.data import load_emails, split
from spam_detector.evaluate import save_charts, score_model, top_words
from spam_detector.models import BEST_MODEL, build_models, build_vectorizer

RESULTS = Path("results")
MODEL_FILE = Path("models/spam_model.joblib")


def main():
    emails, counts = load_emails()
    train_text, test_text, train_labels, test_labels = split(emails)
    print(f"Emails: {counts}  Training: {len(train_text)}  Test: {len(test_text)}")

    # Fit on the training emails only, so nothing about the test emails leaks into training.
    vectorizer = build_vectorizer()
    train_features = vectorizer.fit_transform(train_text)
    test_features = vectorizer.transform(test_text)

    # Emails can become identical once numbers and links are replaced. Check that the
    # score does not depend on test emails that also appear in the training set.
    seen = test_text.isin(set(train_text)).to_numpy()

    models, results = build_models(), {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(train_features, train_labels)
        seconds = time.perf_counter() - start
        results[name] = score_model(model, test_features, test_labels)
        results[name]["accuracy_without_repeats"] = score_model(
            model, test_features[~seen], test_labels[~seen]
        )["accuracy"]
        print(f"{name:<24}{results[name]['accuracy']:.2%}  "
              f"{results[name]['errors']:>4} errors  trained in {seconds:.2f}s")

    RESULTS.mkdir(exist_ok=True)
    summary = {
        "emails": counts,
        "training_emails": len(train_text),
        "test_emails": len(test_text),
        "test_emails_also_in_training": int(seen.sum()),
        "models": results,
        "perceptron_top_words": top_words(models["Perceptron"], vectorizer),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    save_charts(models, test_features, test_labels, RESULTS)

    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "model": models[BEST_MODEL]}, MODEL_FILE)
    print(f"Saved {RESULTS}/ and {MODEL_FILE}")


if __name__ == "__main__":
    main()
