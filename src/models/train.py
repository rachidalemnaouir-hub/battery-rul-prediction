"""Step 3: training and evaluation."""
import json

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def create_model(nom: str, train: dict):
    if nom == "linear_regression":
        return LinearRegression()
    if nom == "random_forest":
        return RandomForestRegressor(random_state=train["random_state"], **train["random_forest"])
    if nom == "gradient_boosting":
        return GradientBoostingRegressor(random_state=train["random_state"])
    raise ValueError(f"Unknown model: {nom}")


def evaluate(model, scaler, df: pd.DataFrame, params: dict) -> dict:
    """Train on training batteries, evaluate on test batteries."""
    data, feat = params["data"], params["features"]
    train = df[df["battery"].isin(data["train_batteries"])]
    test = df[df["battery"].isin(data["test_batteries"])]
    model.fit(scaler.transform(train[feat["numerical"]]), train[feat["target"]])
    pred = model.predict(scaler.transform(test[feat["numerical"]]))
    y = test[feat["target"]]
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(mean_squared_error(y, pred) ** 0.5),
        "r2": float(r2_score(y, pred)),
    }


def main() -> None:
    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    df = pd.read_csv(params["data"]["features_path"])
    scaler = joblib.load("models/preprocessor.pkl")
    model = create_model(params["train"]["model"], params["train"])
    metrics = evaluate(model, scaler, df, params)
    joblib.dump(model, "models/model.pkl")
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(metrics)


if __name__ == "__main__":
    main()
