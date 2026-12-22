"""Evaluate held-out experiments and run a paired task-feature comparison."""

import json

import numpy as np
import pandas as pd

from a1.model import fit_model
from a1.report import write_report


def experiment_folds(data):
    for experiment in sorted(data["experiment_id"].unique()):
        held_out = data["experiment_id"].eq(experiment)
        yield experiment, data.loc[~held_out], data.loc[held_out]


def chronological_folds(data):
    """按整段实验前推，只使用在测试开始前已结束的实验。"""
    intervals = data.groupby("experiment_id")["timestamp_utc"].agg(["min", "max"])
    for name, start in intervals["min"].sort_values().items():
        earlier = intervals.index[intervals["max"] < start]
        if len(earlier):
            yield name, data[data["experiment_id"].isin(earlier)], data[data["experiment_id"] == name]


def pi_task_folds(data, fractions=(0.4, 0.7, 1.0)):
    data = data.sort_values("timestamp_utc")
    edges = [int(len(data) * fraction) for fraction in fractions]
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        yield f"pi_inference_{start}_{stop}", data.iloc[:start], data.iloc[start:stop]


def score_window(actual, predicted, threshold):
    result = {
        "actual_temp_c": actual[-1],
        "predicted_temp_c": predicted[-1],
        "abs_error_c": abs(predicted[-1] - actual[-1]),
        "squared_error_c2": (predicted[-1] - actual[-1]) ** 2,
        "trajectory_mae_c": np.abs(predicted - actual).mean(),
        "actual_hot": None,
        "predicted_hot": None,
        "hot_duration_error_min": None,
    }
    if threshold is not None:
        actual_hot = actual >= threshold
        predicted_hot = predicted >= threshold
        result.update(
            actual_hot=int(actual_hot[-1]),
            predicted_hot=int(predicted_hot[-1]),
            hot_duration_error_min=abs(int(predicted_hot.sum()) - int(actual_hot.sum())),
        )
    return result


def forecasts(device, fold, analysis, test, models, config):
    test = test.sort_values("timestamp_utc").reset_index(drop=True)
    temp = test["temp_c"].to_numpy()
    power = test["power_w"].to_numpy()
    task = test["task_fraction"].to_numpy(dtype=float)
    threshold = config["devices"][device]["chip_threshold_c"]
    modes = ("telemetry_forecast", "conditioned_replay") if analysis != "task_ablation" else ("conditioned_replay",)
    for horizon in config["horizons_minutes"]:
        for start in range(0, len(test) - horizon, config["forecast_stride_minutes"]):
            end = start + horizon
            time_span = test["timestamp_utc"].iat[end] - test["timestamp_utc"].iat[start]
            if time_span.total_seconds() != 60 * horizon:
                continue
            actual = temp[start + 1:end + 1]
            recorded_power = power[start + 1:end + 1]
            recorded_task = task[start + 1:end + 1]
            if not np.isfinite(temp[start]) or not np.isfinite(actual).all():
                continue
            if not np.isfinite(power[start]) or not np.isfinite(recorded_power).all():
                continue
            if analysis == "task_ablation" and not np.isfinite(recorded_task).all():
                continue
            for mode in modes:
                supplied_power = np.full(horizon, power[start]) if mode == "telemetry_forecast" else recorded_power
                for method, model in models.items():
                    if model is None:
                        predicted = np.full(horizon, temp[start])
                    else:
                        fractions = recorded_task if method == "thermal_with_tasks" else None
                        predicted = model.rollout(temp[start], supplied_power, fractions)
                    yield {
                        "device": device,
                        "fold": fold,
                        "analysis": analysis,
                        "workload": test["workload"].iat[start],
                        "mode": mode,
                        "method": method,
                        "horizon_min": horizon,
                        "origin_utc": test["timestamp_utc"].iat[start].isoformat(),
                        "target_utc": test["timestamp_utc"].iat[end].isoformat(),
                        **score_window(actual, predicted, threshold),
                    }


def summarize(predictions, keys):
    rows = []
    for labels, group in predictions.groupby(keys, sort=True):
        row = dict(zip(keys, labels, strict=True))
        row.update(
            windows=len(group),
            mae_c=group["abs_error_c"].mean(),
            rmse_c=np.sqrt(group["squared_error_c2"].mean()),
            trajectory_mae_c=group["trajectory_mae_c"].mean(),
            overheat_positive=None,
            overheat_negative=None,
            false_positive=None,
            false_negative=None,
            false_positive_rate=None,
            false_negative_rate=None,
            hot_duration_mae_min=None,
        )
        if group["actual_hot"].notna().all():
            true = group["actual_hot"].eq(1)
            predicted = group["predicted_hot"].eq(1)
            positive = int(true.sum())
            negative = len(group) - positive
            fp = int((~true & predicted).sum())
            fn = int((true & ~predicted).sum())
            row.update(
                overheat_positive=positive,
                overheat_negative=negative,
                false_positive=fp,
                false_negative=fn,
                false_positive_rate=fp / negative if negative else None,
                false_negative_rate=fn / positive if positive else None,
                hot_duration_mae_min=group["hot_duration_error_min"].mean(),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def coverage_row(device, analysis, fold, train, test):
    power = train["power_w"].dropna()
    test_power = test["power_w"].dropna()
    outside = (test_power < power.min()) | (test_power > power.max())
    return {
        "device": device,
        "analysis": analysis,
        "fold": fold,
        "train_experiments": "|".join(sorted(train["experiment_id"].unique())),
        "test_experiment": "|".join(sorted(test["experiment_id"].unique())),
        "train_start_utc": train["timestamp_utc"].min().isoformat(),
        "train_end_utc": train["timestamp_utc"].max().isoformat(),
        "test_start_utc": test["timestamp_utc"].min().isoformat(),
        "test_end_utc": test["timestamp_utc"].max().isoformat(),
        "test_mean_task_fraction": test["task_fraction"].mean(),
        "test_workload": "|".join(sorted(test["workload"].unique())),
        "train_min_w": power.min(),
        "train_max_w": power.max(),
        "test_min_w": test_power.min(),
        "test_max_w": test_power.max(),
        "test_minutes_with_power": len(test_power),
        "test_minutes_outside_train_power_range": int(outside.sum()),
    }


def run_evaluation(minutes, config, output_dir):
    rows, coverage = [], []
    for device, series in minutes.groupby("device", sort=True):
        main = series.loc[series["series"].eq("figure3")]
        for analysis, splitter in [("main", experiment_folds), ("forward", chronological_folds)]:
            for fold, train, test in splitter(main):
                models = {"persistence": None, "thermal": fit_model(train)}
                rows.extend(forecasts(device, fold, analysis, test, models, config))
                coverage.append(coverage_row(device, analysis, fold, train, test))

        task_series = series.loc[
            series["experiment_id"].isin(series.loc[series["task_fraction"].notna(), "experiment_id"])
        ]
        folds = experiment_folds(task_series) if device == "ATLAS_B" else pi_task_folds(
            task_series, config.get("pi_task_edges", (0.4, 0.7, 1.0))
        )
        for fold, train, test in folds:
            # Both models train on the same minute pairs with an observable task state.
            train = train.assign(power_w=train["power_w"].where(train["task_fraction"].notna()))
            models = {
                "thermal": fit_model(train),
                "thermal_with_tasks": fit_model(train, use_tasks=True),
            }
            rows.extend(forecasts(device, fold, "task_ablation", test, models, config))
            coverage.append(coverage_row(device, "task_ablation", fold, train, test))

    predictions = pd.DataFrame(rows)
    keys = ["device", "analysis", "mode", "method", "horizon_min"]
    metrics = summarize(predictions, keys)
    predictions.to_csv(output_dir / "predictions.csv.gz", index=False,
                       compression={"method": "gzip", "mtime": 0})
    metrics.to_csv(output_dir / "metrics.csv", index=False, float_format="%.9g")
    summarize(predictions, keys + ["fold", "workload"]).to_csv(
        output_dir / "fold_metrics.csv", index=False, float_format="%.9g",
    )
    pd.DataFrame(coverage).to_csv(output_dir / "coverage.csv", index=False, float_format="%.9g")
    audit = json.loads((output_dir / "data_audit.json").read_text())
    models = json.loads((output_dir / "models.json").read_text())
    write_report(metrics, audit, models, config, output_dir)
    print(f"Evaluated {len(predictions):,} prediction rows")
