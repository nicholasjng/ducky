"""Fit on 1949-58, then forecast 1959-60 from calendar information alone.

Uses the bundled AirPassengers series (see air_passengers.py for provenance).
Unlike a rolling forecast, this predicts all 24 months from a single origin.
Run with Python, Ducky and NumPy. Temporary model files are removed on exit.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import ducky

DATA = Path(__file__).with_name("data") / "AirPassengers.csv"


def design(features: dict[str, np.ndarray], months: int) -> np.ndarray:
    # Each month gets its own intercept. Never index the last month with an unknown code.
    code = features["month"]
    if (code < 0).any():
        raise ValueError("unseen calendar month")
    return np.column_stack((features["trend"], np.eye(months)[code]))


def train(folder: Path) -> None:
    with ducky.connect() as con:
        con.execute(
            """
            CREATE TABLE history AS
            SELECT rownames - 1 AS t, value AS passengers
            FROM read_csv_auto(?) WHERE rownames <= 120
            """,
            [str(DATA)],
        )
        fitted = ducky.pipeline(
            fields={
                "trend": ducky.vector("t", standardize=True, dtype="f64"),
                "month": ducky.category("t % 12"),
                "y": ducky.vector("ln(passengers)", dtype="f64"),
            }
        ).fit("history", con=con)
        rows = fitted.dataset("history", con=con)["train"]
        x = design(rows.fields, len(fitted.categories["month"]))
        weights = np.linalg.lstsq(x, rows["y"], rcond=None)[0]
        fitted.save(folder / "features.json")
        np.save(folder / "weights.npy", weights)


def forecast(folder: Path) -> np.ndarray:
    fitted = ducky.load_pipeline(folder / "features.json")
    weights = np.load(folder / "weights.npy")
    with ducky.connect() as con:
        # Only the month index is known. The target column does not exist here.
        con.execute("CREATE TABLE future AS SELECT range AS t FROM range(120, 144)")
        future = fitted.stream("future", include=["trend", "month"], batch_size=6, con=con)
        months = len(fitted.categories["month"])
        return np.concatenate([np.exp(design(batch, months) @ weights) for batch in future])


def main() -> None:
    with TemporaryDirectory() as tmp:
        train(Path(tmp))
        prediction = forecast(Path(tmp))
    with ducky.connect() as con:
        values = con.execute(
            "SELECT value FROM read_csv_auto(?) WHERE rownames > 108 ORDER BY rownames",
            [str(DATA)],
        ).to_numpy()["value"]
    # Repeat 1958 twice so the baseline uses no observations beyond the origin.
    seasonal, actual = np.tile(values[:12], 2), values[12:]
    print("Forecast from December 1958 (thousands of passengers)")
    for i in range(0, len(actual), 12):
        print(f"{1959 + i // 12}: {prediction[i : i + 12].round().astype(int)}")
    print(f"Seasonal MAE: {np.mean(np.abs(actual - seasonal)):.2f}")
    print(f"Regression MAE: {np.mean(np.abs(actual - prediction)):.2f}")


if __name__ == "__main__":
    main()
