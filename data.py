"""Step 1: get the data and split it."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

SEED = 42


def load() -> tuple[pd.DataFrame, pd.Series]:
    """Measurements of 569 tumours. The answer is 1 for malignant (cancer) and 0 for benign."""
    raw = load_breast_cancer(as_frame=True)
    # The original uses 0 for malignant. Turned around, "positive" means what a doctor looks for.
    return raw.data, (raw.target == 0).astype(int).rename("malignant")


def split(x: pd.DataFrame, y: pd.Series):
    """Keeps 20% away for one last test. stratify gives both parts the same share of cancer."""
    return train_test_split(x, y, test_size=0.2, stratify=y, random_state=SEED)
