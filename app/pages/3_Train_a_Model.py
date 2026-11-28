"""Train a model on the app sample, choose the algorithm and hyperparameters, and evaluate on held-out blocks."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from utils import BLUE, F, footer, prepared_sample

st.set_page_config(page_title="Train a model", layout="wide")
st.title("Train a model")
st.write("Pick a task, an algorithm and its hyperparameters, then train on the 50,000-row app sample. The model is scored on "
         "**held-out ocean blocks**. The notebooks run the same steps on the full 320,000-row sample with tuning, "
         "so scores here are lower and noisier.")

df = prepared_sample()
st.sidebar.header("Settings")
task = st.sidebar.radio("Task", ["Will fishing occur? (classification)", "How many hours? (regression)"])
is_clf = task.startswith("Will")
fset = st.sidebar.radio("Feature set", ["A (deployable)", "B (adds total vessel hours)"])
n_train = st.sidebar.slider("Training rows", 3000, 30000, 12000, 1000)

algo = st.sidebar.selectbox("Algorithm", ["Logistic regression", "Random forest", "Hist gradient boosting"] if is_clf
                            else ["Ridge regression", "Random forest", "Hist gradient boosting"])
st.sidebar.subheader("Hyperparameters")
if algo == "Logistic regression":
    C = st.sidebar.select_slider("C (inverse regularisation)", [0.01, 0.1, 1.0, 10.0], value=1.0)
    model = LogisticRegression(C=C, max_iter=500, class_weight="balanced")
    params = f"C={C}"
elif algo == "Ridge regression":
    alpha = st.sidebar.select_slider("alpha (regularisation)", [0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
    model = Ridge(alpha=alpha)
    params = f"alpha={alpha}"
elif algo == "Random forest":
    n_est = st.sidebar.slider("Trees", 20, 150, 60, 10)
    depth = st.sidebar.slider("Maximum depth", 3, 20, 10)
    leaf = st.sidebar.slider("Minimum rows per leaf", 1, 50, 10)
    cls = RandomForestClassifier if is_clf else RandomForestRegressor
    model = cls(n_estimators=n_est, max_depth=depth, min_samples_leaf=leaf, n_jobs=2, random_state=F.SEED)
    params = f"trees={n_est}, depth={depth}, leaf={leaf}"
else:
    lr = st.sidebar.select_slider("Learning rate", [0.02, 0.05, 0.1, 0.2, 0.3], value=0.1)
    iters = st.sidebar.slider("Boosting rounds", 50, 300, 120, 10)
    leaves = st.sidebar.slider("Maximum leaves per tree", 8, 64, 31)
    cls = HistGradientBoostingClassifier if is_clf else HistGradientBoostingRegressor
    model = cls(learning_rate=lr, max_iter=iters, max_leaf_nodes=leaves, random_state=F.SEED)
    params = f"lr={lr}, rounds={iters}, leaves={leaves}"

if "runs" not in st.session_state:
    st.session_state["runs"] = []

if st.button("Train and evaluate", type="primary"):
    tr_idx, te_idx = F.geo_split(df)                      # same block split as the notebooks
    train, test = df.iloc[tr_idx], df.iloc[te_idx]
    target = "any_fishing" if is_clf else "log_fishing_hours"
    if not is_clf:                                        # hours are modelled only where fishing occurs
        train, test = train[train["any_fishing"] == 1], test[test["any_fishing"] == 1]
    train = train.sample(min(n_train, len(train)), random_state=F.SEED)
    fs = F.feature_sets(with_activity=fset.startswith("B"))
    cols = fs["num"] + fs["cat"]
    pipe = Pipeline([("prep", F.make_preprocessor(fs["num"], fs["cat"])), ("model", model)])
    with st.spinner("Training..."):
        t0 = time.time(); pipe.fit(train[cols], train[target]); secs = time.time() - t0
    st.caption(f"Trained on {len(train):,} rows, tested on {len(test):,} rows from blocks never used for training ({secs:.1f} s).")
    row = {"Task": "Occurrence" if is_clf else "Hours", "Algorithm": algo, "Settings": params,
           "Feature set": fset[0], "Training rows": len(train)}
    if is_clf:
        p = pipe.predict_proba(test[cols])[:, 1]
        y = test[target]
        thr = 0.5
        row.update({"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
                    "F1 @0.5": f1_score(y, p >= thr), "Balanced acc.": balanced_accuracy_score(y, p >= thr)})
        c1, c2, c3 = st.columns(3)
        c1.metric("ROC-AUC", f"{row['ROC-AUC']:.3f}", help="0.5 = guessing")
        c2.metric("PR-AUC", f"{row['PR-AUC']:.3f}", help=f"A random guesser scores {y.mean():.2f} here")
        c3.metric("F1 at 0.5", f"{row['F1 @0.5']:.3f}")
        fpr, tpr, _ = roc_curve(y, p)
        fig = px.line(pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr}), x="False positive rate",
                      y="True positive rate", title="ROC curve on held-out blocks")
        fig.update_traces(line_color=BLUE, line_width=2)
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="grey"))
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    else:
        pred = pipe.predict(test[cols])
        y = test[target]
        row.update({"RMSE (log h)": float(np.sqrt(mean_squared_error(y, pred))), "MAE": mean_absolute_error(y, pred), "R-squared": r2_score(y, pred)})
        c1, c2, c3 = st.columns(3)
        c1.metric("RMSE (log hours)", f"{row['RMSE (log h)']:.3f}")
        c2.metric("MAE", f"{row['MAE']:.3f}")
        c3.metric("R-squared", f"{row['R-squared']:.3f}", help="0 = as good as always predicting the average")
        s = pd.DataFrame({"Actual": y.values, "Predicted": pred}).sample(min(3000, len(y)), random_state=F.SEED)
        fig = px.scatter(s, x="Actual", y="Predicted", opacity=0.35, title="Predicted vs actual log hours (3,000 test rows)")
        fig.update_traces(marker=dict(color=BLUE, size=5))
        mx = float(max(s.max()))
        fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(dash="dash", color="grey"))
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    st.session_state["runs"].append(row)

if st.session_state["runs"]:
    st.subheader("Your runs")
    st.dataframe(pd.DataFrame(st.session_state["runs"]).round(3), hide_index=True, width="stretch")
    if st.button("Clear runs"):
        st.session_state["runs"] = []
        st.rerun()
st.caption("Compare algorithms by training several and reading the table. Feature set B scores much higher only because total hours already contain the fishing hours.")
footer()
