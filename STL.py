import argparse
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

def read_and_process_data(file_path, train_end=None):
    df = pd.read_csv(file_path)
    columns = ["year", "month", "water_level"]
    if set(columns).issubset(df.columns):
        df = df[columns].copy()
    elif {"year", "month", "RGWD"}.issubset(df.columns):
        df = df[["year", "month", "RGWD"]].rename(columns={"RGWD": "water_level"})
    elif len(df.columns) == 3:
        df.columns = columns
    else:
        raise ValueError("Expected year, month, and water_level or RGWD columns.")

    df["date"] = pd.to_datetime(dict(year=df.year, month=df.month, day=1))
    df = df.set_index("date").sort_index()

    # Apply the training cutoff before interpolation and decomposition.
    if train_end is not None:
        cutoff = pd.Timestamp(datetime.strptime(train_end, "%Y-%m"))
        if cutoff not in df.index:
            raise ValueError("The training cutoff month is missing from the input.")
        df = df.loc[:cutoff].copy()

    if df.empty:
        raise ValueError("The input series is empty.")
    if df.index.has_duplicates:
        raise ValueError("Duplicate months found in the input data.")
    expected = pd.date_range(df.index.min(), df.index.max(), freq="MS")
    if not df.index.equals(expected):
        raise ValueError("Missing months detected. Provide one row per calendar month.")

    values = pd.to_numeric(df["water_level"]).astype(float)
    df["water_level"] = values.interpolate(method="linear")
    if not np.isfinite(df["water_level"]).all():
        raise ValueError("The series contains missing or nonfinite values after interpolation.")
    return df


def stl_decomposition(water_level_series, period=12):
    return STL(water_level_series, period=period, robust=True).fit()


def plot_stl_results(result, title="STL Decomposition of Groundwater Depth"):
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    series = [
        (result.observed, "Observed groundwater depth"),
        (result.trend, "Trend"),
        (result.seasonal, "Seasonal component"),
        (result.resid, "Residual component"),
    ]
    for ax, (values, label) in zip(axes, series):
        ax.plot(values.index, values)
        ax.set_title(label)
        ax.set_ylabel("Depth (m)")
    axes[-1].axhline(0, color="red", linestyle="--", alpha=0.5)
    axes[-1].set_xlabel("Date")
    fig.suptitle(title, fontsize=16)
    fig.tight_layout()
    return fig

def save_results_to_csv(original_df, result, output_file):
    table = original_df[["year", "month"]].copy()
    table["observed"] = result.observed
    table["trend"] = result.trend
    table["seasonal"] = result.seasonal
    table["resid"] = result.resid
    table.to_csv(output_file, index=False, encoding="utf-8-sig")
    return table


def component_strength(component, residual):
    variance = (component + residual).var()
    return 1 - residual.var() / variance if variance > 0 else np.nan

def main():
    cli = argparse.ArgumentParser(description="Monthly groundwater depth decomposition")
    cli.add_argument("--input", type=Path, default=Path("taiyuan.csv"))
    cli.add_argument("--output", type=Path, help="Output CSV file")
    cli.add_argument("--train-end", help="Last included month (YYYY-MM). Default: all months")
    cli.add_argument("--components-dir", type=Path, help="Export separate Transformer inputs")
    cli.add_argument("--no-show", action="store_true", help="Save the plot without displaying it")
    args = cli.parse_args()

    output = args.output or Path(f"{args.input.stem}_STL_decomposition.csv")
    if output.suffix.lower() != ".csv":
        cli.error("--output must be a CSV file.")
    files = [args.input, output, output.with_suffix(".png")]
    components = ("trend", "seasonal", "resid")
    if args.components_dir:
        files.extend(args.components_dir / f"{name}.csv" for name in components)
    if len({path.resolve() for path in files}) != len(files):
        cli.error("Input and output paths must be distinct.")

    try:
        df = read_and_process_data(args.input, args.train_end)
        result = stl_decomposition(df["water_level"])
        output.parent.mkdir(parents=True, exist_ok=True)
        table = save_results_to_csv(df, result, output)

        if args.components_dir:
            args.components_dir.mkdir(parents=True, exist_ok=True)
            for name in components:
                data = table[["year", "month", name]].rename(columns={name: "water_level"})
                data.to_csv(args.components_dir / f"{name}.csv", index=False, encoding="utf-8-sig")

        fig = plot_stl_results(result)
        fig.savefig(output.with_suffix(".png"), dpi=180)
        print(f"Period: {df.index[0]:%Y-%m} to {df.index[-1]:%Y-%m} ({len(df)} months)")
        print(f"Residual standard deviation: {result.resid.std():.4f}")
        print(f"Trend strength: {component_strength(result.trend, result.resid):.4f}")
        print(f"Seasonal strength: {component_strength(result.seasonal, result.resid):.4f}")
        print(f"Results: {output.resolve()}")
        if not args.no_show:
            plt.show()
        plt.close(fig)
    except (OSError, ValueError) as error:
        cli.error(str(error))

if __name__ == "__main__":
    main()
