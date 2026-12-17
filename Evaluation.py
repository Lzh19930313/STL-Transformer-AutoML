import argparse
from pathlib import Path
import numpy as np
import pandas as pd

TRAIN_START = "2010-01"
TEST_START = {"T1": "2024-01", "T2": "2023-01", "T3": "2022-01"}
TEST_END = "2025-05"

def calculate_metrics(observed, estimated):
    """Positive PBIAS indicates underestimation. R2 is squared Pearson correlation."""
    obs = np.asarray(observed, dtype=float)
    pred = np.asarray(estimated, dtype=float)
    if obs.ndim != 1 or obs.shape != pred.shape or obs.size == 0:
        raise ValueError("Expected two nonempty one-dimensional arrays of equal length.")
    if not (np.isfinite(obs).all() and np.isfinite(pred).all()):
        raise ValueError("Observations and estimates must be finite.")

    error = obs - pred
    total = obs.sum()
    variable = np.ptp(obs) > 0 and np.ptp(pred) > 0
    return {
        "RMSE_m": np.sqrt(np.mean(error ** 2)),
        "MAE_m": np.mean(np.abs(error)),
        "MAPE_pct": np.mean(100 * np.abs(error) / np.abs(obs)) if np.all(obs != 0) else np.nan,
        "PBIAS_pct": 100 * error.sum() / total if total != 0 else np.nan,
        "R2": np.corrcoef(obs, pred)[0, 1] ** 2 if variable else np.nan,
    }

def read_results(path):
    data = pd.read_csv(path)
    if not {"year", "month"}.issubset(data.columns):
        raise ValueError("The input file must contain year and month.")
    if {"gwl", "pred"}.issubset(data.columns):
        obs, pred = "gwl", "pred"
    elif {"water_level", "estimated"}.issubset(data.columns):
        obs, pred = "water_level", "estimated"
    else:
        raise ValueError("Expected gwl and pred, or water_level and estimated.")

    dates = pd.to_datetime(dict(year=data["year"], month=data["month"], day=1))
    data.index = pd.PeriodIndex(dates, freq="M")
    if data.index.hasnans or data.index.has_duplicates:
        raise ValueError("Each row must have a valid, unique month.")
    columns = [obs, pred] + (["stage"] if "stage" in data else [])
    return data[columns].rename(columns={obs: "observed", pred: "estimated"}).sort_index()

def evaluate(data, scenario):
    split = pd.Period(TEST_START[scenario], freq="M")
    periods = [
        ("train", pd.Period(TRAIN_START, freq="M"), split - 1),
        ("test", split, pd.Period(TEST_END, freq="M")),
    ]
    rows = []
    for stage, start, end in periods:
        frame = data.loc[start:end]
        if frame.empty:
            raise ValueError(f"No {stage} data for {scenario} ({start} to {end}).")
        if "stage" in frame and not frame["stage"].isin([stage]).all():
            raise ValueError(f"The input stage labels do not match {scenario}. Check the input file.")
        missing = pd.period_range(start, end, freq="M").difference(frame.index)
        if len(missing):
            print(f"Warning: absent {stage} months: {', '.join(map(str, missing))}")
        values = frame[["observed", "estimated"]].to_numpy(dtype=float)
        invalid = ~np.isfinite(values).all(axis=1)
        if invalid.any():
            months = ", ".join(map(str, frame.index[invalid]))
            raise ValueError(f"Missing or non-finite {stage} values in {months}.")
        rows.append({
            "scenario": scenario,
            "stage": stage,
            "start": str(frame.index[0]),
            "end": str(frame.index[-1]),
            "months": len(frame),
            **calculate_metrics(values[:, 0], values[:, 1]),
        })
    return pd.DataFrame(rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("final_results.csv"))
    parser.add_argument("--scenario", choices=TEST_START, default="T1")
    parser.add_argument("--output", type=Path, help="Output CSV path")
    args = parser.parse_args()

    output = args.output or args.input.with_name(f"{args.input.stem}_{args.scenario}_metrics.csv")
    if output.resolve() == args.input.resolve():
        parser.error("The output file must differ from the input file.")

    try:
        results = evaluate(read_results(args.input), args.scenario)
        output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output, index=False, na_rep="undefined", encoding="utf-8-sig")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}", na_rep="undefined"))
    print(f"Metrics saved to {output.resolve()}")

if __name__ == "__main__":
    main()
