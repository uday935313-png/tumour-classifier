import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from data import load, split
from train import choose_threshold, run, scores

HERE = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def result():
    return run()


def test_data_is_complete_and_the_right_way_round():
    x, y = load()
    assert x.shape == (569, 30) and not x.isna().any().any()
    assert y.sum() == 212  # malignant
    assert x.loc[y == 1, "mean radius"].mean() > x.loc[y == 0, "mean radius"].mean()


def test_no_tumour_is_in_both_parts():
    x_train, x_test, y_train, y_test = split(*load())
    assert not set(x_train.index) & set(x_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_threshold_finds_the_wanted_share():
    y = pd.Series([0, 0, 1, 1, 1, 1])
    chance = np.array([0.1, 0.6, 0.3, 0.7, 0.8, 0.9])
    assert choose_threshold(y, chance, wanted=1.0) == 0.3
    assert choose_threshold(y, chance, wanted=0.75) == 0.7


def test_scores_are_counted_right():
    row = scores(pd.Series([0, 0, 1, 1]), np.array([0.2, 0.9, 0.4, 0.8]), 0.5)
    assert (row["found"], row["missed"], row["false_alarms"], row["right_benign"]) == (1, 1, 1, 1)


def test_the_model_beats_the_baseline(result):
    assert result["table"].loc["Baseline", "recall"] == 0
    assert result["test"]["roc_auc"] > 0.95


def test_saved_results_are_up_to_date(result):
    saved = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    assert saved["best"] == result["best"]
    assert saved["test"]["roc_auc"] == pytest.approx(result["test"]["roc_auc"], abs=0.01)


def test_app_runs():
    app = AppTest.from_file(str(HERE / "app.py"), default_timeout=60).run()
    assert not app.exception
    before = app.metric[2].value
    app.slider[0].set_value(app.slider[0].max).run()
    assert not app.exception and app.metric[2].value != before
