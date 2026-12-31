"""Step 6: a small app to look at the model. Start it with: streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

from data import load, split
from train import run

HERE = Path(__file__).parent
SHOWN = ["worst radius", "worst concave points", "worst texture", "mean concavity"]

st.set_page_config(page_title="Tumour classifier", page_icon=":material/biotech:")


@st.cache_resource(show_spinner="Training the models")
def trained() -> dict:
    return run()


result = trained()
x, y = load()
x_train, x_test, y_train, y_test = split(x, y)

st.title("Tumour classifier")
st.warning("A learning project. It is not a medical device: only a doctor can say if a tumour is cancer.")
data_tab, model_tab, try_tab = st.tabs(["The data", "The models", "Try it"])

with data_tab:
    left, right = st.columns(2)
    left.metric("Benign", int((y == 0).sum()))
    right.metric("Malignant", int((y == 1).sum()))
    st.image(str(HERE / "figures" / "radius.png"))
    st.image(str(HERE / "figures" / "links.png"))

with model_tab:
    st.write("Average scores of 5-fold cross-validation. Recall is the share of cancers that the model finds.")
    st.dataframe(result["table"].rename(columns={"accuracy": "Accuracy", "recall": "Recall", "roc_auc": "ROC AUC"}).round(3))
    st.write(f"Best model: **{result['best']}**. These are its answers for the {len(y_test)} tumours kept for the last test:")
    test = result["test"]
    st.table(pd.DataFrame({
        f"Threshold {row['threshold']:.2f}": {"Cancers found": row["found"], "Cancers missed": row["missed"],
                                             "False alarms": row["false_alarms"]}
        for row in (test["usual_threshold"], test["chosen_threshold"])
    }))

with try_tab:
    number = st.selectbox("Start from a tumour of the test data", range(len(x_test)), format_func=lambda n: f"Tumour {n + 1}")
    tumour = x_test.iloc[[number]].copy()
    st.write("Change a measurement to see how the answer moves. The other 26 stay as they are.")
    for name in SHOWN:
        low, high = float(x[name].min()), float(x[name].max())
        tumour[name] = st.slider(name.capitalize(), low, high, float(tumour[name].iloc[0]), key=f"{name}-{number}")
    chance = float(result["model"].predict_proba(tumour)[0, 1])
    st.metric("Chance of malignant, says the model", f"{chance:.1%}")
    st.write("The model says: **check for cancer**" if chance >= result["threshold"] else "The model says: **looks benign**")
    st.caption(f"Real answer before any change: {'malignant' if y_test.iloc[number] else 'benign'}")
