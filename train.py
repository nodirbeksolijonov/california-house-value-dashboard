"""Seminar 12, Parts 1-6: train the deployment model and save the artifacts the app needs.

Run once before starting the app:
    python train.py
"""
import os
import pickle
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import sklearn
import xgboost
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

try:  # python.org builds on macOS ship without CA certificates; certifi fixes the dataset download
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

HERE = Path(__file__).parent
ARTIFACTS = HERE / "artifacts"

FEATURE_HELP = {
    "MedInc": "Median income in the block (tens of thousands of USD)",
    "HouseAge": "Median house age (years)",
    "AveRooms": "Average rooms per household",
    "AveBedrms": "Average bedrooms per household",
    "Population": "People living in the block",
    "AveOccup": "Average people per household",
    "Latitude": "Block latitude",
    "Longitude": "Block longitude",
}

BASE_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
)

MISSING_RATES = {"MedInc": 0.05, "HouseAge": 0.08, "AveRooms": 0.10,
                 "AveBedrms": 0.15, "Population": 0.03}


def score(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MSE": mse, "RMSE": mse ** 0.5,
            "MAE": mean_absolute_error(y_true, y_pred), "R2": r2_score(y_true, y_pred)}


def main():
    # Part 1: data
    data = fetch_california_housing(as_frame=True)
    X, y = data.data, data.target
    features = list(X.columns)

    # Part 4: inject MCAR gaps (same seed as the notebook)
    rng = np.random.default_rng(42)
    X_missing = X.copy()
    for col, rate in MISSING_RATES.items():
        X_missing.loc[rng.random(len(X_missing)) < rate, col] = np.nan
    X_train_m, X_test_m, y_train, y_test = train_test_split(X_missing, y, test_size=0.2, random_state=42)

    # Part 6: deployment model, trained on data with gaps (XGBoost handles NaN natively)
    final_model = XGBRegressor(**BASE_PARAMS).fit(X_train_m, y_train)
    final_preds = final_model.predict(X_test_m)
    final_metrics = {k: float(v) for k, v in score(y_test, final_preds).items()}
    for k, v in final_metrics.items():
        print(f"{k:5} {v:.4f}")

    # Model bundle: model + everything the app needs to use it correctly
    ARTIFACTS.mkdir(exist_ok=True)
    feature_stats = {c: {"low": float(X_train_m[c].quantile(.01)),
                         "median": float(X_train_m[c].median()),
                         "high": float(X_train_m[c].quantile(.99))} for c in features}
    bundle = {
        "model": final_model,
        "features": features,
        "feature_help": FEATURE_HELP,
        "feature_stats": feature_stats,
        "metrics": final_metrics,
        "dummy_rmse": float(score(y_test, np.full(len(y_test), y_train.mean()))["RMSE"]),
        "versions": {"python": platform.python_version(), "xgboost": xgboost.__version__,
                     "scikit-learn": sklearn.__version__},
    }
    with open(ARTIFACTS / "model_bundle.pkl", "wb") as f:
        pickle.dump(bundle, f)

    X_test_m.assign(actual=y_test, predicted=final_preds).to_csv(
        ARTIFACTS / "test_predictions.csv", index=False)

    # Pin the exact versions used here
    packages = ["streamlit", "xgboost", "scikit-learn", "numpy", "pandas"]
    (HERE / "requirements.txt").write_text("".join(f"{p}=={version(p)}\n" for p in packages))

    # Part 9 / Part C: challenge model for the "Compare models" tab (features shared with the app)
    from features import CHALLENGE_PARAMS, add_features
    challenge_model = XGBRegressor(**CHALLENGE_PARAMS).fit(add_features(X_train_m), y_train)
    challenge_full = add_features(X_test_m)
    challenge_preds = challenge_model.predict(challenge_full)
    challenge_bundle = {
        "model": challenge_model,
        "params": CHALLENGE_PARAMS,
        "new_features": [c for c in challenge_full.columns if c not in features],
        "metrics": {k: float(v) for k, v in score(y_test, challenge_preds).items()},
        "test_preds": challenge_preds.tolist(),
    }
    with open(ARTIFACTS / "challenge_bundle.pkl", "wb") as f:
        pickle.dump(challenge_bundle, f)
    print(f"Challenge model test RMSE: {challenge_bundle['metrics']['RMSE']:.4f}")

    print("Versions:", bundle["versions"])
    for p in sorted(ARTIFACTS.iterdir()):
        print(f"  {p.name}  ({p.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
