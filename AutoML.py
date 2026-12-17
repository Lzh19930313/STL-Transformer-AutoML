import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from tpot import TPOTRegressor

FEATURES = ["feature1", "feature2", "feature3"]
TARGET = "water_level"
TEST_START = "2024-01"

def load_data(path, test_start):
    columns = ["year", "month", *FEATURES, TARGET]
    data = pd.read_csv(path, usecols=columns)[columns]
    dates = pd.to_datetime(dict(year=data["year"], month=data["month"], day=1))
    data.index = pd.DatetimeIndex(dates, name="date")
    data = data.sort_index()
    if data.empty or data.index.hasnans or data.index.has_duplicates:
        raise ValueError("Each row must have a valid, unique month.")
    expected = pd.date_range(data.index[0], data.index[-1], freq="MS")
    if not data.index.equals(expected):
        gaps = expected.difference(data.index).strftime("%Y-%m")
        raise ValueError("Missing calendar months: " + ", ".join(gaps))

    # Reject incomplete inputs before TPOT can apply its own imputer.
    issues = []
    for column in [*FEATURES, TARGET]:
        data[column] = pd.to_numeric(data[column], errors="raise")
        invalid = ~np.isfinite(data[column].to_numpy(dtype=float))
        if invalid.any():
            months = data.index[invalid].strftime("%Y-%m")
            issues.append(f"{column} ({', '.join(months)})")
    if issues:
        raise ValueError("Missing or non-finite values in " + ", ".join(issues))

    start = pd.Period(test_start, freq="M").start_time
    train = data.loc[data.index < start].copy()
    test = data.loc[data.index >= start].copy()
    if len(train) < 4 or test.empty:
        raise ValueError("Check the test start date. At least four training months and one test month are required.")
    return train, test

def validation_folds(train, cv):
    rows = []
    for fold, (fit, valid) in enumerate(cv.split(train), start=1):
        rows.append({
            "fold": fold,
            "train_start": train.index[fit[0]].strftime("%Y-%m"),
            "train_end": train.index[fit[-1]].strftime("%Y-%m"),
            "validation_start": train.index[valid[0]].strftime("%Y-%m"),
            "validation_end": train.index[valid[-1]].strftime("%Y-%m"),
            "train_months": len(fit),
            "validation_months": len(valid),
        })
    return pd.DataFrame(rows)


def fit_automl(train, cv, jobs):
    model = TPOTRegressor(
        generations=5,
        population_size=20,
        offspring_size=20,
        mutation_rate=0.9,
        crossover_rate=0.1,
        scoring="neg_mean_squared_error",
        cv=cv,
        verbosity=2,
        random_state=42,
        n_jobs=jobs,
        max_time_mins=5,
        max_eval_time_mins=1,
        config_dict="TPOT light",
        disable_update_check=True,
    )
    model.fit(train[FEATURES].to_numpy(dtype=float), train[TARGET].to_numpy(dtype=float))
    return model


def percentage_errors(observed, residual):
    errors = np.full(observed.shape, np.nan, dtype=float)
    return np.divide(100 * np.abs(residual), np.abs(observed), out=errors, where=observed != 0)


def calculate_metrics(observed, estimated):
    """PBIAS is positive for underestimation. R2 is squared Pearson correlation."""
    observed = np.asarray(observed, dtype=float)
    estimated = np.asarray(estimated, dtype=float)
    residual = observed - estimated
    total = observed.sum()
    variable = np.ptp(observed) > 0 and np.ptp(estimated) > 0
    return {
        "RMSE_m": np.sqrt(np.mean(residual ** 2)),
        "MAE_m": np.mean(np.abs(residual)),
        "MAPE_pct": np.mean(percentage_errors(observed, residual)),
        "PBIAS_pct": 100 * residual.sum() / total if total != 0 else np.nan,
        "R2": np.corrcoef(observed, estimated)[0, 1] ** 2 if variable else np.nan,
    }

def evaluate(model, data, stage):
    result = data.copy()
    observed = data[TARGET].to_numpy(dtype=float)
    estimated = model.predict(data[FEATURES].to_numpy(dtype=float))
    if not np.isfinite(estimated).all():
        raise ValueError(f"Non-finite estimates in the {stage} period.")
    result["stage"] = stage
    result["estimated"] = estimated
    result["residual_m"] = observed - estimated
    result["absolute_percentage_error"] = percentage_errors(observed, observed - estimated)
    return result, calculate_metrics(observed, estimated)

def export_pipeline(model, path):
    """Keep the optimized TPOT pipeline without its example random data split."""
    source = model.export()
    imports = [line for line in source.splitlines()
               if line.startswith(("from ", "import ")) and "train_test_split" not in line]
    start = source.index("exported_pipeline = ")
    end = source.index("exported_pipeline.fit(", start)
    definition = source[start:end].strip()
    code = "\n".join(imports) + "\n\n" + definition + "\n"
    code += '''

def fit_predict(X_train, y_train, X_test):
    """Use chronological partitions with columns feature1, feature2, feature3."""
    exported_pipeline.fit(X_train, y_train)
    return exported_pipeline.predict(X_test)
'''
    compile(code, str(path), "exec")
    path.write_text(code, encoding="utf-8")

def plot_results(train, test, output, show):
    fig, panels = plt.subplots(3, 2, figsize=(15, 12), constrained_layout=True)
    fit, forecast, residuals, scatter, histogram, series = panels.ravel()
    for ax, frame, label, color in [
        (fit, train, "Training", "tab:green"),
        (forecast, test, "Test", "tab:red"),
    ]:
        ax.plot(frame.index, frame[TARGET], label="Observed", color="tab:blue")
        ax.plot(frame.index, frame["estimated"], "--", label="Estimated", color=color)
        ax.set(title=label, ylabel="RGWD (m)")
        residuals.scatter(frame.index, frame["residual_m"], s=14, color=color, label=label)
        scatter.scatter(frame[TARGET], frame["estimated"], s=18, color=color, label=label)
        histogram.hist(frame["residual_m"], bins=20, alpha=0.55, color=color, label=label)
        series.plot(frame.index, frame["estimated"], "--", color=color, label=label)

    full = pd.concat([train, test])
    bounds = full[[TARGET, "estimated"]].to_numpy()
    limits = [bounds.min(), bounds.max()]
    scatter.plot(limits, limits, "k--", linewidth=1)
    scatter.set(xlabel="Observed RGWD (m)", ylabel="Estimated RGWD (m)")
    residuals.axhline(0, color="black", linewidth=1)
    residuals.set(ylabel="Observed minus estimated (m)")
    histogram.set(xlabel="Residual (m)", ylabel="Frequency")
    series.plot(full.index, full[TARGET], color="tab:blue", label="Observed", zorder=1)
    series.axvline(test.index[0], color="black", linestyle=":")
    series.set(xlabel="Date", ylabel="RGWD (m)")
    for ax in panels.ravel():
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(output, dpi=180)
    if show:
        plt.show()
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("taiyuan3.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("automl_results"))
    parser.add_argument("--test-start", default=TEST_START, help="First test month (YYYY-MM)")
    parser.add_argument("--validation-months", type=int, help="Months per fold (default: training length divided by four, rounded down)")
    parser.add_argument("--jobs", type=int, default=-1, help="Parallel jobs for TPOT")
    parser.add_argument("--no-show", action="store_true", help="Save the plot without opening it")
    args = parser.parse_args()
    if args.validation_months is not None and args.validation_months < 1:
        parser.error("--validation-months must be positive.")
    if args.jobs == 0:
        parser.error("--jobs cannot be zero.")

    try:
        train, test = load_data(args.input, args.test_start)
        cv = TimeSeriesSplit(n_splits=3, test_size=args.validation_months)
        folds = validation_folds(train, cv)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Training months: {len(train)} | Test months: {len(test)}")
    print(folds.to_string(index=False))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out / "tpot_cv_folds.csv", index=False)
    model = fit_automl(train, cv, args.jobs)
    print(model.fitted_pipeline_)
    train_result, train_scores = evaluate(model, train, "train")
    test_result, test_scores = evaluate(model, test, "test")
    scores = pd.DataFrame([train_scores, test_scores], index=["train", "test"])
    scores.index.name = "stage"
    print(scores.to_string(float_format=lambda value: f"{value:.6f}", na_rep="undefined"))
    scores.to_csv(out / "tpot_metrics.csv", na_rep="undefined")
    train_result.to_csv(out / "tpot_train_results.csv", index_label="date")
    test_result.to_csv(out / "tpot_test_results.csv", index_label="date")
    pd.concat([train_result, test_result]).to_csv(out / "tpot_all_results.csv", index_label="date")
    export_pipeline(model, out / "tpot_best_pipeline.py")
    plot_results(train_result, test_result, out / "tpot_results.png", not args.no_show)
    print(f"Results saved to {out.resolve()}")

if __name__ == "__main__":
    main()
