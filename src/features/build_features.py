"""Step 2: features, RUL computation and preprocessor."""
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler


def add_features(df: pd.DataFrame, threshold: float, window: int) -> pd.DataFrame:
    """RUL = end-of-life cycle - current cycle (rows after end of life are removed)."""
    groups = []
    for nom, g in df.groupby("battery"):
        g = g.sort_values("cycle").copy()
        below = g.loc[g["capacity"] < threshold, "cycle"]
        if below.empty:
            raise ValueError(f"{nom} never drops below {threshold} Ah")
        # Rolling values use past cycles only (no data leakage)
        g["capacity_mean"] = g["capacity"].rolling(window, min_periods=1).mean()
        g["capacity_diff"] = g["capacity"].diff().fillna(0)
        g["rul"] = below.iloc[0] - g["cycle"]
        groups.append(g[g["rul"] >= 0])
    return pd.concat(groups, ignore_index=True)


def main() -> None:
    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    data, feat = params["data"], params["features"]

    df = add_features(pd.read_csv(data["cleaned_path"]),
                          feat["eol_capacity"], feat["rolling_window"])

    # The scaler is fitted on training batteries only
    scaler = StandardScaler()
    scaler.fit(df.loc[df["battery"].isin(data["train_batteries"]), feat["numerical"]])
    Path("models").mkdir(exist_ok=True)
    joblib.dump(scaler, "models/preprocessor.pkl")

    df.to_csv(data["features_path"], index=False)
    print(df.groupby("battery")[feat["target"]].agg(["count", "max"]))


if __name__ == "__main__":
    main()
