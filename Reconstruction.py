import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

COMPONENTS = ["trend", "seasonal", "resid"]
COLUMNS = ["year", "month", "observed", *COMPONENTS]
TRAIN_START = "2010-01"
TEST_START = "2024-01"
TEST_END = "2025-05"

def monthly_index(df):
    if "date" in df:
        dates = pd.to_datetime(df["date"])
    else:
        dates = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
    months = pd.DatetimeIndex(dates).to_period("M").to_timestamp()
    if months.hasnans or months.has_duplicates:
        raise ValueError("Each row must have a valid, unique month.")
    return months

def read_and_process_data(file_path):
    df = pd.read_csv(file_path)
    if set(COLUMNS).issubset(df.columns):
        df = df[COLUMNS].copy()
    elif len(df.columns) == len(COLUMNS):
        df.columns = COLUMNS
    else:
        raise ValueError("Expected year, month, observed, trend, seasonal, and resid.")
    df.index = monthly_index(df)
    return df.sort_index()

def read_predictions(directory, observed_path):
    frames = {}
    paths = []
    for name in COMPONENTS:
        matches = list(directory.glob(f"{name}_d*.csv"))
        if len(matches) != 1:
            raise ValueError(f"Expected one {name}_d*.csv file in {directory}.")
        path = matches[0]
        frame = pd.read_csv(path, usecols=["date", "predicted", "stage"])
        frame.index = monthly_index(frame)
        frames[name] = frame.sort_index()
        paths.append(path)

    if len({path.name.split("_", 1)[1] for path in paths}) != 1:
        raise ValueError("Component filenames must have matching model and date suffixes.")

    stage = frames["trend"]["stage"]
    if not all(frame["stage"].equals(stage) for frame in frames.values()):
        raise ValueError("Component dates and training/test labels must match.")
    if not stage.isin(["train_fit", "test"]).all():
        raise ValueError("Unexpected stage label in Transformer output.")
    train = stage == "train_fit"
    test = stage == "test"
    if not train.any() or not test.any() or stage[train].index.max() >= stage[test].index.min():
        raise ValueError("Training fits must precede the test forecasts.")

    observed = pd.read_csv(observed_path)
    observed.index = monthly_index(observed)
    key = next((k for k in ["RGWD", "water_level", "observed"] if k in observed), None)
    if key is None:
        raise ValueError("The observation file requires an RGWD, water_level, or observed column.")

    df = pd.DataFrame(index=stage.index)
    df["year"] = df.index.year
    df["month"] = df.index.month
    df["observed"] = observed[key].reindex(df.index)
    for name, frame in frames.items():
        df[name] = frame["predicted"]
    return df, train, test, paths + [observed_path]

def reconstruct_data(df):
    df = df.copy()
    for column in ["observed", *COMPONENTS]:
        df[column] = pd.to_numeric(df[column], errors="raise")
    if not np.isfinite(df[COMPONENTS].to_numpy()).all():
        raise ValueError("All three predicted components must be finite for each month.")
    df["reconstructed"] = df["trend"] + df["seasonal"] + df["resid"]
    return df

def calculate_metrics(observed, predicted, group_name):
    valid = np.isfinite(observed) & np.isfinite(predicted)
    actual = observed[valid]
    estimate = predicted[valid]
    print(f"{group_name}: {len(actual)}/{len(observed)} months evaluated")
    if len(actual) == 0:
        print("No matching observations available.")
        return None

    errors = actual - estimate
    scores = {
        "MSE": mean_squared_error(actual, estimate),
        "MAE": mean_absolute_error(actual, estimate),
        "R2": r2_score(actual, estimate) if len(actual) > 1 else np.nan,
    }
    for name, value in scores.items():
        print(f"{name}: {value:.6f}")
    print(f"Error range (m): [{errors.min():.4f}, {errors.max():.4f}]")
    return scores

def plot_results(groups, output, show):
    comparison, panels = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)
    residuals, errors = plt.subplots(2, 1, figsize=(14, 8), constrained_layout=True)
    for (label, data), ax, err_ax in zip(groups, panels, errors):
        title = f"{label} ({data.index.min():%Y-%m} to {data.index.max():%Y-%m})"
        if data["observed"].notna().any():
            ax.plot(data.index, data["observed"], "b-", label="Observed", linewidth=2)
        ax.plot(data.index, data["reconstructed"], "r--", label="Reconstructed", linewidth=2)
        ax.set_ylabel("Groundwater depth (m)")
        ax.legend()

        residual = data["observed"] - data["reconstructed"]
        err_ax.scatter(data.index, residual, alpha=0.6)
        err_ax.axhline(0, color="red", linestyle="--", alpha=0.8)
        err_ax.set_ylabel("Observed minus reconstructed (m)")
        for axis in (ax, err_ax):
            axis.set_title(title)
            axis.grid(True, alpha=0.3)

    for fig, axes, suffix in [(comparison, panels, "comparison"), (residuals, errors, "residuals")]:
        axes[-1].set_xlabel("Date")
        fig.savefig(output.with_name(f"{output.stem}_{suffix}.png"), dpi=180)
    if show:
        plt.show()
    plt.close(comparison)
    plt.close(residuals)

def main():
    cli = argparse.ArgumentParser(description="Reconstruct predicted monthly groundwater depth.")
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Merged component prediction CSV")
    source.add_argument("--predictions-dir", type=Path, help="One set of Transformer output files")
    cli.add_argument("--observed", type=Path, help="Monthly observations for --predictions-dir")
    cli.add_argument("--output", type=Path, default=Path("STL_reconstruction.csv"))
    cli.add_argument("--test-start", help="First test month for merged input (default: 2024-01)")
    cli.add_argument("--test-end", help="Last test month for merged input (default: 2025-05)")
    cli.add_argument("--no-show", action="store_true", help="Save plots without displaying them")
    args = cli.parse_args()

    if args.output.suffix.lower() != ".csv":
        cli.error("--output must be a CSV file.")
    if bool(args.predictions_dir) != bool(args.observed):
        cli.error("Use --predictions-dir and --observed together.")
    if args.predictions_dir and (args.test_start or args.test_end):
        cli.error("Transformer files already specify the training and test periods.")

    try:
        if args.predictions_dir:
            df, train, test, inputs = read_predictions(args.predictions_dir, args.observed)
        else:
            path = args.input or Path("predictions.csv")
            inputs = [path]
            df = read_and_process_data(path)
            start = pd.Period(args.test_start or TEST_START, freq="M").start_time
            end = pd.Period(args.test_end or TEST_END, freq="M").start_time
            train = (df.index >= pd.Timestamp(TRAIN_START)) & (df.index < start)
            test = (df.index >= start) & (df.index <= end)

        if args.output.resolve() in {path.resolve() for path in inputs}:
            raise ValueError("The output file must differ from the input files.")
        df = reconstruct_data(df)
        groups = [("Training fit", df.loc[train]), ("Test forecast", df.loc[test])]
        for label, data in groups:
            if data.empty:
                raise ValueError(f"No rows for {label}. Check the dates and input file.")
            calculate_metrics(data["observed"], data["reconstructed"], label)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False, encoding="utf-8-sig")
        print(f"Results: {args.output.resolve()}")
        plot_results(groups, args.output, not args.no_show)
    except (OSError, ValueError, KeyError) as error:
        cli.error(str(error))

if __name__ == "__main__":
    main()