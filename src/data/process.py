"""Step 1: read NASA .mat files and build a CSV (1 row = 1 discharge)."""
from pathlib import Path

import pandas as pd
import yaml
from scipy.io import loadmat


def read_battery(path: Path) -> list[dict]:
    """Return one row per discharge cycle of a battery."""
    nom = path.stem
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    rows = []
    for operation in mat[nom].cycle:
        if operation.type != "discharge":
            continue
        d = operation.data
        rows.append({
            "battery": nom,
            "cycle": len(rows) + 1,
            "capacity": float(d.Capacity),
            "discharge_time": float(d.Time[-1] - d.Time[0]),
            "temp_mean": float(d.Temperature_measured.mean()),
            "voltage_min": float(d.Voltage_measured.min()),
        })
    return rows


def main() -> None:
    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)["data"]

    rows = []
    for nom in params["batteries"]:
        rows += read_battery(Path(params["raw_dir"]) / f"{nom}.mat")

    output = Path(params["cleaned_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output, index=False)
    print(df.groupby("battery")["capacity"].agg(["count", "first", "last"]))
    print(f"{len(df)} rows saved to {output}")


if __name__ == "__main__":
    main()
