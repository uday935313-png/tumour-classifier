"""Steps 2 to 5: compare models, choose a threshold, test once, save the results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import SEED, load, split

HERE = Path(__file__).parent
WANTED_RECALL = 0.98
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def models() -> dict:
    return {
        # Always gives the most common answer. A real model must beat this.
        "Baseline": DummyClassifier(strategy="most_frequent"),
        # Scaling is inside the pipeline, so it never sees the part used for checking
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
    }


def compare(x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Average scores of 5-fold cross-validation, on the training data only."""
    rows = {}
    for name, model in models().items():
        scores = cross_validate(model, x, y, cv=FOLDS, scoring=["accuracy", "recall", "roc_auc"])
        rows[name] = {key: scores[f"test_{key}"].mean() for key in ("accuracy", "recall", "roc_auc")}
    return pd.DataFrame(rows).T


def choose_threshold(y: pd.Series, chance: np.ndarray, wanted: float = WANTED_RECALL) -> float:
    """The highest threshold that still finds the wanted share of cancers."""
    cancers = np.sort(chance[y == 1])
    may_miss = int(np.floor((1 - wanted) * len(cancers) + 1e-9))
    return float(cancers[may_miss])


def scores(y: pd.Series, chance: np.ndarray, threshold: float) -> dict:
    answer = (chance >= threshold).astype(int)
    right_benign, false_alarms, missed, found = confusion_matrix(y, answer, labels=[0, 1]).ravel()
    return {
        "threshold": round(threshold, 3), "recall": round(recall_score(y, answer), 3),
        "precision": round(precision_score(y, answer, zero_division=0), 3),
        "found": int(found), "missed": int(missed), "false_alarms": int(false_alarms), "right_benign": int(right_benign),
    }


def run() -> dict:
    x, y = load()
    x_train, x_test, y_train, y_test = split(x, y)

    table = compare(x_train, y_train)
    best = table["roc_auc"].idxmax()
    model = models()[best]

    # Every chance here comes from a model that did not see that tumour in training
    chance = cross_val_predict(model, x_train, y_train, cv=FOLDS, method="predict_proba")[:, 1]
    threshold = choose_threshold(y_train, chance)

    model.fit(x_train, y_train)
    test_chance = model.predict_proba(x_test)[:, 1]
    return {
        "model": model, "best": best, "table": table, "threshold": threshold,
        "test": {
            "roc_auc": round(roc_auc_score(y_test, test_chance), 3),
            "usual_threshold": scores(y_test, test_chance, 0.5),
            "chosen_threshold": scores(y_test, test_chance, threshold),
        },
    }


if __name__ == "__main__":
    from figures import save_all

    result = run()
    print(result["table"].round(3).to_string(), "\n\nBest:", result["best"])
    print(json.dumps(result["test"], indent=2))
    saved = {"best": result["best"], "cross_validation": result["table"].round(3).to_dict("index"), "test": result["test"]}
    (HERE / "results.json").write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    save_all(HERE / "figures")
