import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def emails():
    """120 small made-up emails that are easy to tell apart."""
    spam = [f"Win free money now, claim prize {i} at http://offer.example" for i in range(60)]
    ham = [f"Please review the meeting notes for project {i} before Monday" for i in range(60)]
    return pd.DataFrame({"text": spam + ham, "label": [1] * 60 + [0] * 60})
