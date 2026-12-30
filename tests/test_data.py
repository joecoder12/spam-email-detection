import pandas as pd
import pytest

from spam_detector.data import DATA_FILE, clean_text, load_emails, prepare, split


def raw_emails(rows):
    return pd.DataFrame(rows, columns=["Subject", "Message", "Spam/Ham"])


def test_clean_text_replaces_links_addresses_and_numbers():
    text = "WIN $500!! Visit http://spam.example or mail bob@spam.example"
    assert clean_text(text) == "win num visit url or mail emailaddr"


def test_clean_text_handles_text_without_letters():
    assert clean_text("!!! ???") == ""


def test_prepare_removes_empty_and_duplicate_emails():
    emails, counts = prepare(raw_emails([
        ("Hello", "See you at noon", "ham"),
        ("Hello", "See you at noon", "ham"),
        (None, None, "spam"),
        ("Offer", "Buy now", "spam"),
    ]))
    assert counts == {"original": 4, "after_removing_empty": 3, "after_removing_duplicates": 2}
    assert list(emails["text"]) == ["hello see you at noon", "offer buy now"]
    assert list(emails["label"]) == [0, 1]


def test_prepare_keeps_email_with_only_a_subject():
    emails, _ = prepare(raw_emails([("Lunch today", None, "ham")]))
    assert list(emails["text"]) == ["lunch today"]


def test_split_is_80_20_balanced_and_repeatable(emails):
    train_text, test_text, _, test_labels = split(emails)
    assert (len(train_text), len(test_text)) == (96, 24)
    assert test_labels.sum() == 12
    assert set(train_text.index).isdisjoint(test_text.index)
    assert list(split(emails)[1]) == list(test_text)


def test_missing_dataset_gives_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="download_data.py"):
        load_emails(tmp_path / "missing.zip")


@pytest.mark.skipif(not DATA_FILE.exists(), reason="dataset not downloaded")
def test_real_dataset_counts():
    emails, counts = load_emails()
    assert counts == {"original": 33716, "after_removing_empty": 33665, "after_removing_duplicates": 30462}
    assert emails["label"].sum() == 14552
