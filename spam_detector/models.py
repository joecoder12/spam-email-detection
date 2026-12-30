"""The TF-IDF vectorizer and the five models that are compared."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier

from spam_detector.data import SEED

BEST_MODEL = "MLP (2 hidden layers)"


def build_vectorizer():
    """Turn text into 5,000 TF-IDF features made of single words and word pairs."""
    return TfidfVectorizer(
        max_features=5000, ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english"
    )


def build_mlp(hidden_layers):
    """Neural network that stops training when the validation score stops improving."""
    return MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=128,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        max_iter=50,
        random_state=SEED,
    )


def build_models():
    return {
        "Perceptron": Perceptron(max_iter=1000, tol=1e-3, random_state=SEED),
        "MLP (1 hidden layer)": build_mlp((128,)),
        BEST_MODEL: build_mlp((128, 64)),
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
    }
