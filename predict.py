"""Classify one email: python predict.py "Subject and message text" """
import sys

import joblib

from spam_detector.data import clean_text
from train import MODEL_FILE


def predict(text, saved):
    features = saved["vectorizer"].transform([clean_text(text)])
    chance = float(saved["model"].predict_proba(features)[0, 1])
    return ("spam" if chance >= 0.5 else "ham"), chance


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python predict.py "Subject and message text"')
    if not MODEL_FILE.exists():
        raise SystemExit("No trained model yet. Run: python train.py")
    label, chance = predict(sys.argv[1], joblib.load(MODEL_FILE))
    print(f"{label} (spam score {chance:.1%})")
