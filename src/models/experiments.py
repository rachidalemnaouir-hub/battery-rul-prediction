"""Compare models and track each run with MLflow."""
import mlflow
import joblib
import pandas as pd
import yaml

from train import create_model, evaluate

with open("params.yaml", encoding="utf-8") as f:
    params = yaml.safe_load(f)
df = pd.read_csv(params["data"]["features_path"])
scaler = joblib.load("models/preprocessor.pkl")

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("battery-rul")

for name in ["linear_regression", "random_forest", "gradient_boosting"]:
    with mlflow.start_run(run_name=name):
        model = create_model(name, params["train"])
        metrics = evaluate(model, scaler, df, params)
        mlflow.log_param("model", name)
        if name == "random_forest":
            mlflow.log_params(params["train"]["random_forest"])
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"])
        print(name, metrics)
