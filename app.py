import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

try:  # Part C: shared with the notebook, so features are computed the same way in training and serving
    from features import add_features, validate_input
except ImportError:
    add_features = validate_input = None

ARTIFACTS = Path(__file__).parent / "artifacts"
USD = 100_000  # the target is in units of $100,000
PROBLEM_TEXT = {
    "unknown": "is not a model feature",
    "type": "is not a number",
    "range": "is outside the plausible range (Latitude 32 to 42, Longitude -125 to -114, others not negative)",
    "inconsistent": "is larger than AveRooms (more bedrooms than rooms)",
}

st.set_page_config(page_title="House value dashboard", layout="wide")


@st.cache_resource
def load_bundle():
    with open(ARTIFACTS / "model_bundle.pkl", "rb") as f:  # only load pickles you trust
        return pickle.load(f)


@st.cache_data
def load_test_predictions():
    df = pd.read_csv(ARTIFACTS / "test_predictions.csv")
    df["residual"] = df.actual - df.predicted
    df["abs_error"] = df.residual.abs()
    return df


@st.cache_resource
def load_challenge(version):
    """`version` is the file's modification time, so a retrained challenge model is picked up (see Bug 1)."""
    with open(ARTIFACTS / "challenge_bundle.pkl", "rb") as f:
        return pickle.load(f)


bundle = load_bundle()
model, FEATURES, stats = bundle["model"], bundle["features"], bundle["feature_stats"]
results = load_test_predictions()
challenge_path = ARTIFACTS / "challenge_bundle.pkl"
challenge = (load_challenge(challenge_path.stat().st_mtime_ns)
             if add_features is not None and challenge_path.exists() else None)

st.title("California house value model")
st.caption("Teaching demo on 1990 census data. Not a real valuation tool.")

st.sidebar.header("Block features")
st.sidebar.caption("Tick 'unknown' to send a missing value.")
exact = st.sidebar.toggle("Type exact values instead of sliders", key="exact_inputs")
record = {}
for name in FEATURES:
    s = stats[name]
    unknown = st.sidebar.checkbox(f"{name} unknown", key=f"unknown_{name}")
    if exact:  # no limits, so a user can enter anything and the validator gets a chance to complain
        value = st.sidebar.number_input(name, value=s["median"], disabled=unknown,
                                        help=bundle["feature_help"][name], key=f"num_{name}")
    else:
        value = st.sidebar.slider(name, s["low"], s["high"], s["median"], disabled=unknown,
                                  help=bundle["feature_help"][name], key=f"value_{name}")
    record[name] = np.nan if unknown else value
row = pd.DataFrame([record], columns=FEATURES).astype(float)
prediction = float(model.predict(row)[0])
problems = validate_input(record) if validate_input is not None else []

tab_predict, tab_analysis, tab_whatif, tab_data, tab_batch, tab_compare = st.tabs(
    ["Predict", "Model analysis", "What-if", "Data quality", "Batch", "Compare models"])

with tab_predict:
    left, right = st.columns(2)
    left.metric("Predicted median house value", f"${prediction * USD:,.0f}")
    rmse = bundle["metrics"]["RMSE"]
    left.write(f"Test RMSE is about **${rmse * USD:,.0f}**. This is an average error measure, "
               "not a guaranteed range for this prediction.")
    percentile = (results.actual < prediction).mean()
    left.write(f"Higher than **{percentile:.0%}** of actual values in the test set.")
    for name, code in problems:
        left.error(f"{name} {PROBLEM_TEXT[code]}. Do not trust this prediction.")
    if row.isna().any(axis=None):
        left.warning("Some inputs are unknown, so expect a less reliable prediction.")
    right.dataframe(row.T.rename(columns={0: "value"}))
    st.subheader("Location")
    st.caption("The sliders allow latitude/longitude pairs outside California. Check the point on the map.")
    if row[["Latitude", "Longitude"]].notna().all(axis=None):
        st.map(row.rename(columns={"Latitude": "lat", "Longitude": "lon"}), zoom=5)
    else:
        st.info("Location unknown.")

with tab_analysis:
    m = bundle["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE", f"{m['RMSE']:.3f}")
    c2.metric("MAE", f"{m['MAE']:.3f}")
    c3.metric("R²", f"{m['R2']:.3f}")
    c4.metric("Better than dummy (RMSE)", f"{1 - m['RMSE'] / bundle['dummy_rmse']:.0%}")

    left, right = st.columns(2)
    left.subheader("Actual vs predicted")
    left.scatter_chart(results, x="actual", y="predicted", size=8)
    right.subheader("Residuals (actual − predicted)")
    counts, edges = np.histogram(results.residual, bins=40, range=(-2, 2))
    centres = ((edges[:-1] + edges[1:]) / 2).round(2)
    right.bar_chart(pd.DataFrame({"residual": centres, "blocks": counts}), x="residual", y="blocks")

    left.subheader("Mean absolute error by actual price")
    band = pd.cut(results.actual, [0, 1, 2, 3, 4, 6],
                  labels=["1: <100k", "2: 100-200k", "3: 200-300k", "4: 300-400k", "5: 400k+"])
    left.bar_chart(results.groupby(band, observed=True).abs_error.mean())
    right.subheader("Feature importance")
    right.bar_chart(pd.Series(model.feature_importances_, index=FEATURES, name="importance"))

    st.subheader("Where are the errors?")
    limit = st.slider("Show blocks with absolute error of at least ($100k)", 0.0, 2.0, 0.5, 0.1)
    bad = results[results.abs_error >= limit]
    st.write(f"{len(bad)} of {len(results)} test blocks")
    st.scatter_chart(bad, x="Longitude", y="Latitude", color="abs_error", size=10)

with tab_whatif:
    feature = st.selectbox("Feature to vary (others stay as set in the sidebar)", FEATURES)
    grid = np.linspace(stats[feature]["low"], stats[feature]["high"], 60)
    sweep = pd.concat([row] * len(grid), ignore_index=True)
    sweep[feature] = grid
    st.line_chart(pd.DataFrame({feature: grid, "predicted_usd": model.predict(sweep) * USD}),
                  x=feature, y="predicted_usd")
    st.caption("This shows how the model behaves, not what would happen in the real world.")

with tab_data:
    gaps = results[FEATURES].isna()
    st.subheader("Missing values in the test set (%)")
    st.bar_chart(gaps.mean() * 100)
    st.subheader("Does missing data increase error?")
    per_row = results.assign(missing_in_row=gaps.sum(axis=1))
    st.dataframe(per_row.groupby("missing_in_row").abs_error.agg(["size", "mean"])
                 .rename(columns={"size": "rows", "mean": "MAE"}))
    st.subheader("Sample rows")
    st.dataframe(results.head(100))

with tab_batch:
    st.write("Upload a CSV with these columns. Empty cells are allowed.")
    st.code(",".join(FEATURES))
    st.download_button("Download example CSV", results[FEATURES].head(20).to_csv(index=False),
                       "example.csv", "text/csv")
    upload = st.file_uploader("CSV file", type="csv")
    if upload is not None:
        try:
            frame = pd.read_csv(upload)
            absent = [c for c in FEATURES if c not in frame.columns]
            if absent:
                st.error(f"Missing columns: {', '.join(absent)}")
            else:
                inputs = frame[FEATURES].apply(pd.to_numeric).astype(float)
                output = frame.assign(predicted_usd=model.predict(inputs) * USD)
                if validate_input is not None:
                    output["input_problems"] = [
                        "; ".join(f"{n}: {c}" for n, c in validate_input(r))
                        for r in inputs.to_dict(orient="records")]
                    flagged = int((output.input_problems != "").sum())
                    if flagged:
                        st.warning(f"{flagged} of {len(output)} rows have input problems (see input_problems).")
                st.dataframe(output)
                st.download_button("Download predictions", output.to_csv(index=False),
                                   "predictions.csv", "text/csv")
        except (ValueError, pd.errors.ParserError) as error:
            st.error(f"Could not read the file: {error}")
with tab_compare:
    if challenge is None:
        st.info("Challenge model not found. Run train.py (or the notebook's Part 9C cell) "
                "to create artifacts/challenge_bundle.pkl, and keep features.py next to app.py.")
    else:
        challenge_prediction = float(challenge["model"].predict(add_features(row))[0])
        c1, c2 = st.columns(2)
        c1.metric("Baseline prediction", f"${prediction * USD:,.0f}")
        c2.metric("Challenge prediction", f"${challenge_prediction * USD:,.0f}",
                  delta=f"{(challenge_prediction - prediction) * USD:+,.0f} vs baseline", delta_color="off")

        st.subheader("Test-set metrics")
        st.dataframe(pd.DataFrame({"baseline": bundle["metrics"], "challenge": challenge["metrics"]})
                     .T[["RMSE", "MAE", "R2"]].round(4))
        st.caption(f"Challenge = baseline features + {', '.join(challenge['new_features'])}; "
                   f"params: {challenge['params']}")

        left, right = st.columns(2)
        left.subheader("Mean absolute error by actual price")
        band = pd.cut(results.actual, [0, 1, 2, 3, 4, 6],
                      labels=["1: <100k", "2: 100-200k", "3: 200-300k", "4: 300-400k", "5: 400k+"])
        both = pd.DataFrame({"baseline": results.abs_error,
                             "challenge": (results.actual - np.asarray(challenge["test_preds"])).abs()})
        left.bar_chart(both.groupby(band, observed=True).mean(), stack=False)
        right.subheader("Challenge feature importance")
        right.bar_chart(pd.Series(challenge["model"].feature_importances_,
                                  index=challenge["model"].get_booster().feature_names, name="importance"))
