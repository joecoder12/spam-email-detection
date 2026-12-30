import hashlib
import io

import numpy as np
import pytest

import download_data
from predict import predict
from spam_detector.data import clean_text, split
from spam_detector.evaluate import save_charts, score_model, top_words
from spam_detector.models import build_models, build_vectorizer


@pytest.fixture
def trained(emails):
    emails["text"] = emails["text"].map(clean_text)
    train_text, test_text, train_labels, test_labels = split(emails)
    vectorizer = build_vectorizer()
    features = vectorizer.fit_transform(train_text)
    models = {name: model.fit(features, train_labels) for name, model in build_models().items()}
    return vectorizer, models, vectorizer.transform(test_text), test_labels


def test_all_five_models_learn_easy_emails(trained):
    _, models, features, labels = trained
    assert len(models) == 5
    for name, model in models.items():
        assert score_model(model, features, labels)["accuracy"] == 1.0, name


def test_vectorizer_uses_word_pairs_and_drops_rare_words():
    vectorizer = build_vectorizer().fit(["free money offer"] * 3 + ["rareword free money"])
    words = set(vectorizer.get_feature_names_out())
    assert "free money" in words
    assert "rareword" not in words


def test_score_model_counts_each_kind_of_error():
    class FixedModel:
        def predict(self, features):
            return np.array([1, 1, 0, 0, 1])

        def decision_function(self, features):
            return np.array([0.9, 0.8, 0.2, 0.1, 0.7])

    scores = score_model(FixedModel(), None, np.array([1, 0, 1, 0, 1]))
    assert (scores["false_positives"], scores["false_negatives"], scores["errors"]) == (1, 1, 2)
    assert scores["accuracy"] == 0.6


def test_top_words_separates_spam_and_ham(trained):
    vectorizer, models, _, _ = trained
    words = top_words(models["Perceptron"], vectorizer, count=5)
    assert "free" in " ".join(words["spam"])
    assert "meeting" in " ".join(words["ham"])


def test_predict_classifies_new_emails(trained):
    vectorizer, models, _, _ = trained
    # Neural networks need more than this tiny sample, so check the prediction steps
    # with logistic regression, which learns well from little data.
    saved = {"vectorizer": vectorizer, "model": models["Logistic Regression"]}
    assert predict("Claim your FREE money prize now!", saved)[0] == "spam"
    assert predict("Please review the project notes", saved)[0] == "ham"


def test_charts_are_saved(trained, tmp_path):
    _, models, features, labels = trained
    save_charts(models, features, labels, tmp_path)
    assert (tmp_path / "confusion_matrices.png").stat().st_size > 0
    assert (tmp_path / "roc_curves.png").stat().st_size > 0


def test_download_rejects_an_unexpected_file(tmp_path, monkeypatch):
    target = tmp_path / "data" / "emails.zip"
    monkeypatch.setattr(download_data.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"not the dataset"))
    with pytest.raises(SystemExit, match="not the expected dataset"):
        download_data.download(target)
    assert not target.exists()


def test_download_saves_the_expected_file(tmp_path, monkeypatch):
    target = tmp_path / "data" / "emails.zip"
    monkeypatch.setattr(download_data, "SHA256", hashlib.sha256(b"dataset").hexdigest())
    monkeypatch.setattr(download_data.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"dataset"))
    download_data.download(target)
    assert target.read_bytes() == b"dataset"
