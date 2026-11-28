"""Preprocessing choices: what was done to the data and why, with live evidence from the app sample."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils import BLUE, ORANGE, F, footer, prepared_sample

st.set_page_config(page_title="Preprocessing", layout="wide")
st.title("Preprocessing choices")
st.write("Every step below is applied by `src/features.py`. The same code prepares the training data and the rows typed into the "
         "prediction page, so the app and the notebooks cannot drift apart.")

steps = pd.DataFrame([
    ("1. Targets", "any_fishing = fishing_hours > 0; log1p(fishing_hours) modelled where fishing occurs",
     "68% of rows have zero fishing and the hours are very right-skewed, so one model would handle both badly."),
    ("2. Missing values", "Median imputation inside the model pipeline",
     "Only mean_class_score has gaps (0.4%). Fitting the imputer on training rows only stops test information leaking in."),
    ("3. Skewed numbers", "log1p of hours and n_vessels",
     "Skewness falls from hundreds to about 1, so a few huge cells no longer dominate linear models."),
    ("4. Redundant features", "Drop mean_engine_kw and mean_tonnage_gt, keep mean_length_m",
     "Spearman correlation 0.90 to 0.94 with length: same information, unstable for linear models."),
    ("5. Cyclic month", "month_sin and month_cos", "December is next to January; a plain 1 to 12 number hides that."),
    ("6. Categories", "One-hot encoding; flags under 1% of rows pooled; UNKNOWN flags kept",
     "274 flags would add hundreds of sparse columns. Unseen flags are tolerated at prediction time."),
    ("7. Scaling", "StandardScaler on numeric columns", "Needed by logistic and ridge regression; harmless for trees."),
    ("8. Train/test split", "Hold out whole 10 x 10 degree blocks (80/20)",
     "Neighbouring cells are near-copies; a random split lets models memorise places."),
    ("9. Leakage controls", "Gear model excludes vessel columns; hours tested separately",
     "Vessel columns are gear averages (they give away the label); hours already includes fishing hours."),
], columns=["Step", "What is done", "Why"])
st.dataframe(steps, hide_index=True, width="stretch")

df = prepared_sample()

st.subheader("See the effect of the log transform")
col = st.selectbox("Column", ["hours", "fishing_hours", "n_vessels", "mean_tonnage_gt"])
x = df[col].dropna()
if col == "fishing_hours":
    x = x[x > 0]
    st.caption("Rows with zero fishing are left out of this histogram (there are many) so the shape of the rest is visible.")
c1, c2 = st.columns(2)
for c, vals, title in [(c1, x, f"{col} (raw)"), (c2, np.log1p(x), f"log(1 + {col})")]:
    fig = px.histogram(vals, nbins=60, title=title)
    fig.update_traces(marker_color=BLUE); fig.update_layout(showlegend=False, height=300, margin=dict(l=10, r=10, t=40, b=10), xaxis_title="")
    c.plotly_chart(fig, width="stretch")
    c.metric("Skewness", f"{pd.Series(vals).skew():.2f}")

st.subheader("Feature sets")
which = st.radio("Feature set", ["A (deployable)", "B (A + total vessel hours)"], horizontal=True)
fs = F.feature_sets(with_activity=which.startswith("B"))
c1, c2 = st.columns(2)
c1.write("**Numeric (imputed and scaled)**"); c1.write(", ".join(fs["num"]))
c2.write("**Categorical (one-hot)**"); c2.write(", ".join(fs["cat"]))
if which.startswith("B"):
    st.warning("Set B includes total vessel hours, which already contain the fishing hours. It is an upper bound, not a usable model.")

st.subheader("Train/test split by geographic block")
test_size = st.slider("Share of blocks held out for testing", 0.1, 0.4, 0.2, 0.05)
tr, te = F.geo_split(df, test_size=test_size)
split = np.where(np.isin(np.arange(len(df)), te), "Test blocks", "Train blocks")
m1, m2, m3 = st.columns(3)
m1.metric("Train rows", f"{len(tr):,}"); m2.metric("Test rows", f"{len(te):,}")
m3.metric("Blocks shared by train and test", f"{len(set(df.iloc[tr]['block']) & set(df.iloc[te]['block']))}")
fig = go.Figure()
for name, col_ in [("Train blocks", BLUE), ("Test blocks", ORANGE)]:
    m = split == name
    fig.add_trace(go.Scattergl(x=df.loc[m, "cell_ll_lon"], y=df.loc[m, "cell_ll_lat"], mode="markers", name=name,
                               marker=dict(size=3, color=col_, opacity=0.6)))
fig.update_xaxes(title="Longitude", range=[-180, 180]); fig.update_yaxes(title="Latitude", range=[-90, 90])
fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, width="stretch")
st.caption("Each 10 x 10 degree block goes entirely to train or to test, so the test score measures performance in places the model has not seen.")
footer()
