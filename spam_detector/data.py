"""Load the Enron-Spam dataset, clean it and split it into training and test sets."""
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_FILE = Path("data/enron_spam_data.zip")
SEED = 42


def clean_text(text):
    """Lower-case the text, replace links, addresses and numbers with tokens, keep only letters."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " url ", text)
    text = re.sub(r"\S+@\S+", " emailaddr ", text)
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def prepare(raw):
    """Join subject and message, then drop empty and duplicate emails.

    Returns the prepared emails (columns: text, label) and the count after each step.
    """
    text = (raw["Subject"].fillna("") + " " + raw["Message"].fillna("")).str.strip()
    emails = pd.DataFrame({"text": text, "label": (raw["Spam/Ham"] == "spam").astype(int)})
    counts = {"original": len(emails)}

    emails = emails[emails["text"] != ""]
    counts["after_removing_empty"] = len(emails)

    emails = emails.drop_duplicates("text")
    counts["after_removing_duplicates"] = len(emails)

    emails["text"] = emails["text"].map(clean_text)
    return emails.reset_index(drop=True), counts


def load_emails(path=DATA_FILE):
    if not Path(path).exists():
        raise SystemExit(f"{path} not found. Run: python download_data.py")
    return prepare(pd.read_csv(path))


def split(emails):
    """80% training, 20% test, with the same share of spam in both."""
    return train_test_split(
        emails["text"], emails["label"], test_size=0.2, stratify=emails["label"], random_state=SEED
    )
