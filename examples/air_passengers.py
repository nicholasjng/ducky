"""One-month-ahead demand forecasting and capacity planning with Ducky and NumPy.

Data in thousands of passengers, from R's Box & Jenkins AirPassengers series.
https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html
https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/AirPassengers.csv

Run with the project's Python environment. No download or accelerator needed.
"""

from pathlib import Path

import numpy as np

import ducky

DATA = Path(__file__).with_name("data") / "AirPassengers.csv"
FEATURES = ["recent", "quarter", "year_mean"]
SHORTAGE_COST = 3
SURPLUS_COST = 1


def prepare() -> list[dict[str, np.ndarray]]:
    # Compute windows before splitting so January can use the preceding December.
    # Row offsets represent months because this series has no missing months.
    with ducky.connect() as con:
        con.execute(
            """
            CREATE TEMP TABLE demand AS
            SELECT round((time - 1949) * 12)::BIGINT AS m, value::DOUBLE AS y
            FROM read_csv_auto(?)
            """,
            [str(DATA)],
        )
        if con.sql("""
            SELECT count(*), count(DISTINCT m), min(m), max(m), countif(y > 0)
            FROM demand
        """).fetchone() != (144, 144, 0, 143, 144):
            raise ValueError("Expected one positive observation per month from 1949 to 1960")

        return con.sql("""
            WITH seasonal AS (
                SELECT m, y, lag(y, 12) OVER (ORDER BY m) AS last_year
                FROM demand
            ), growth AS (
                SELECT *, ln(y / last_year) AS target FROM seasonal
            )
            SELECT 1949 + m // 12 AS yr, m, y, last_year, target,
                   lag(target) OVER (ORDER BY m) AS recent,
                   avg(target) OVER (ORDER BY m ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING)
                       AS quarter,
                   avg(target) OVER (ORDER BY m ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING)
                       AS year_mean
            FROM growth
            QUALIFY m >= 24
            ORDER BY m
        """).to_numpy_folds("yr", [1951, 1957, 1959, 1961], {"X": FEATURES})


def main() -> None:
    train, calibration, test = prepare()
    # Fit log year-over-year growth once. At each forecast origin the previous
    # month's actual demand is available, including during the holdout.
    x = train["X"]
    weights = np.linalg.lstsq(x - x.mean(0), train["target"] - train["target"].mean(), rcond=None)[
        0
    ]

    def forecast(rows: dict[str, np.ndarray]) -> np.ndarray:
        growth = train["target"].mean() + (rows["X"] - x.mean(0)) @ weights
        return rows["last_year"] * np.exp(growth)

    # A shortage costs three times as much as an unused seat. Estimate the
    # corresponding 75th percentile of relative errors on 1957-58 only.
    q = SHORTAGE_COST / (SHORTAGE_COST + SURPLUS_COST)
    factor = np.quantile(calibration["y"] / forecast(calibration), q)
    actual = test["y"]
    predicted = forecast(test)
    print("1959-60 rolling forecasts (thousands of passengers)")
    for name, estimate in [
        ("Seasonal naive", test["last_year"]),
        ("Repeat recent growth", test["last_year"] * np.exp(test["X"][:, 0])),
        ("Regression", predicted),
    ]:
        print(f"{name:20} MAE {np.abs(actual - estimate).mean():.2f}")
    print(f"Capacity multiplier from 1957-58: {factor:.3f}")
    for name, capacity in [
        ("Point forecast", predicted),
        ("Adjusted capacity", predicted * factor),
    ]:
        gap = actual - capacity
        cost = SHORTAGE_COST * np.maximum(gap, 0) + SURPLUS_COST * np.maximum(-gap, 0)
        print(f"{name:20} mean cost {cost.mean():.2f}, shortages {(gap > 0).sum()}/{len(gap)}")


if __name__ == "__main__":
    main()
