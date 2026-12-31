# Tumour classifier: a first machine learning project

A small project to learn how a machine learning project works from start to end: data, models, an honest test and an app.
It predicts from 30 measurements whether a breast tumour is malignant (cancer) or benign.

> A learning project, not a medical device.

![Tumour size of the two groups](figures/radius.png)

## What I wanted to learn

| Question | Where | Short answer |
|---|---|---|
| How do I test a model honestly? | `data.py` | Keep 20% of the data away, and use it only once, at the end |
| How do I compare models? | `compare` in `train.py` | 5-fold cross-validation on the training data, with a baseline that a real model must beat |
| Why is accuracy not enough? | Results below | The baseline is right 62.6% of the time and finds no cancer at all |
| What is data leakage? | `models` in `train.py` | Scaling with all the data would let the model peek. A pipeline prevents it |
| How do I choose a threshold? | `choose_threshold` in `train.py` | Missing a cancer is worse than a false alarm, so the usual 0.5 is not the best choice |
| How do people use a model? | `app.py` | A Streamlit app with sliders |

## Results

Cross-validation on the 455 training tumours:

| Model | Accuracy | Recall (cancers found) | ROC AUC |
|---|---|---|---|
| Baseline | 0.626 | 0.000 | 0.500 |
| **Logistic regression** | **0.974** | **0.953** | **0.996** |
| Random forest | 0.960 | 0.935 | 0.988 |

The simple model won. The last test, on 114 tumours it had never seen (42 are cancer):

| Threshold | Cancers found | Cancers missed | False alarms |
|---|---|---|---|
| 0.50 | 39 | 3 | 1 |
| 0.21, chosen on the training data | 41 | 1 | 3 |

**Limits:** the test has only 42 cancers, so one tumour more or less changes the recall by over 2 points. All the data comes from one
hospital, so the results may be worse elsewhere.

## Run it

You need Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
python train.py                 # compare the models and save the results
streamlit run app.py            # open the app
python -m pytest                # run the tests
```

## Data

[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), 569
tumours, from the UCI Machine Learning Repository. It comes with scikit-learn, so there is nothing to download.

## Built with

Python, pandas, scikit-learn, Matplotlib, Streamlit, pytest
