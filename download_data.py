"""Download the Enron-Spam dataset (about 16 MB) into data/."""
import hashlib
import ssl
import urllib.request

import certifi

from spam_detector.data import DATA_FILE

URL = "https://github.com/MWiechmann/enron_spam_data/raw/master/enron_spam_data.zip"
SHA256 = "e994ad3c09fd7528b397e1f921742da5dd59f19695bc25cdb3617eb3ded17634"


def download(target=DATA_FILE):
    target.parent.mkdir(exist_ok=True)
    # Python on macOS does not always find the system certificates, so use certifi's list.
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(URL, timeout=60, context=context) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise SystemExit("The downloaded file is not the expected dataset. Nothing was saved.")
    target.write_bytes(content)
    print(f"Saved {target}")


if __name__ == "__main__":
    download()
