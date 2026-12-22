"""Canonicalize second-resolution telemetry and build minute summaries."""

import io
import json

import numpy as np
import pandas as pd

from a1.sources import read_source


def task_status(experiment, observed, seconds, task_data):
    if task_data is None:
        return pd.Series(pd.NA, index=seconds, dtype="Int64"), {}

    log = pd.DataFrame(json.loads(task_data))
    if experiment["device"] == "PI_A":
        timed = log.dropna(subset=["start_time"])
        check = observed["TASK_INDEX"].reindex(timed["start_time"].astype("int64"))
        matches = np.equal(check.to_numpy(), timed["index"].to_numpy())
        active = observed["TASK_INDEX"].astype("Int64")
        return active.reindex(seconds), {
            "task_records": len(log),
            "timestamped_task_records": len(timed),
            "timestamped_task_index_matches": int(matches.sum()),
        }

    start = log["start_time"].to_numpy(dtype="int64")
    end = log["end_time"].to_numpy(dtype="int64")
    if (start >= end).any() or (start[1:] < end[:-1]).any():
        raise ValueError(f"{experiment['id']}: unordered or overlapping Atlas-B task intervals")
    # 日志区间左闭右开，遥测秒时间戳先换算为毫秒。
    stamps_ms = seconds.to_numpy() * 1000
    previous = np.searchsorted(start, stamps_ms, side="right") - 1
    active = (previous >= 0) & (stamps_ms < end[previous])
    sample_ms = observed.index.to_numpy() * 1000
    first = np.searchsorted(sample_ms, start)
    sample_exists = first < len(observed)
    safe = first.clip(max=len(observed) - 1)
    matches = sample_exists & (sample_ms[safe] < end)
    matches &= observed["INDEX"].to_numpy()[safe] == log["index"].to_numpy()
    task_ids = pd.Series(pd.NA, index=seconds, dtype="Int64")
    task_ids.loc[active] = log["index"].to_numpy()[previous[active]]
    return task_ids, {
        "task_records": len(log),
        "timestamped_task_records": len(log),
        "timestamped_task_index_matches": int(matches.sum()),
    }


def clean_experiment(experiment, spec, raw, task_data):
    stamps = pd.to_numeric(raw["TIME"])
    if stamps.isna().any() or (stamps % 1 != 0).any() or not stamps.is_unique:
        raise ValueError(f"{experiment['id']}: expected unique Unix-second timestamps")
    observed = raw.assign(TIME=stamps.astype("int64")).set_index("TIME").sort_index()
    seconds = pd.RangeIndex(observed.index.min(), observed.index.max() + 1, name="unix_second")
    telemetry = observed.reindex(seconds)
    chip = telemetry["TEMP"].replace([np.inf, -np.inf], np.nan)
    surface = telemetry[spec["surface_column"]].replace([0, np.inf, -np.inf], np.nan)
    current = telemetry[spec["current_column"]].replace([np.inf, -np.inf], np.nan)
    task_ids, task_counts = task_status(experiment, observed, seconds, task_data)
    active = task_ids.ge(1)
    if task_data is not None and experiment["device"] == "ATLAS_B":
        active = task_ids.notna()
    task_column = "INDEX" if experiment["device"] == "ATLAS_B" else "TASK_INDEX"
    source_index = telemetry.get(task_column, pd.Series(pd.NA, index=seconds))
    frame = pd.DataFrame({
        "experiment_id": experiment["id"],
        "device": experiment["device"],
        "workload": experiment["workload"],
        "series": experiment["series"],
        "telemetry_missing": ~seconds.isin(observed.index),
        "chip_temp_c": chip,
        "chip_temp_missing": chip.isna(),
        "surface_temp_c": surface,
        "surface_temp_missing": surface.isna(),
        "input_current_ma": current,
        "input_current_missing": current.isna(),
        "estimated_power_w": current * spec["nominal_voltage_v"] / 1000,
        "telemetry_task_index": source_index.astype("Int64"),
        "task_active": active,
        "task_log_index": task_ids,
    }, index=seconds)
    frame.index = pd.to_datetime(frame.index, unit="s", utc=True).rename("timestamp_utc")
    counts = {
        "experiment_id": experiment["id"],
        "device": experiment["device"],
        "workload": experiment["workload"],
        "observed_seconds": len(observed),
        "missing_seconds": int(frame["telemetry_missing"].sum()),
        "missing_chip_temp": int(frame["chip_temp_missing"].sum()),
        "missing_surface_temp": int(frame["surface_temp_missing"].sum()),
        "missing_current": int(frame["input_current_missing"].sum()),
        "zero_current": int(frame["input_current_ma"].eq(0).sum()),
        "observed_intervals_s": {
            str(int(interval)): int(count)
            for interval, count in observed.index.to_series().diff().value_counts().sort_index().items()
        },
        "start_utc": frame.index[0].isoformat(),
        "end_utc": frame.index[-1].isoformat(),
        **task_counts,
    }
    return frame, counts


def minute_summary(frame, min_samples):
    # Label each interval by its right edge, so all fields there are already observable.
    resample = frame.resample("1min", label="right", closed="left")
    result = resample.agg(
        temp_c=("chip_temp_c", "mean"),
        temp_count=("chip_temp_c", "count"),
        power_w=("estimated_power_w", "mean"),
        power_count=("estimated_power_w", "count"),
        task_fraction=("task_active", "mean"),
        task_count=("task_active", "count"),
    )
    for field, count in [("temp_c", "temp_count"), ("power_w", "power_count"),
                         ("task_fraction", "task_count")]:
        result[field] = result[field].where(result[count] >= min_samples)
    result["usable"] = result[["temp_c", "power_w"]].notna().all(axis=1)
    for key in ("experiment_id", "device", "workload", "series"):
        result[key] = frame[key].iat[0]
    return result


def run_clean(manifest, config, data_dir, output_dir, fetch):
    output_dir.mkdir(parents=True, exist_ok=True)
    revision = manifest["revision"]
    second_frames, minute_frames, audit = [], [], []
    for experiment in manifest["experiments"]:
        raw = pd.read_csv(io.BytesIO(read_source(experiment["telemetry"], revision, data_dir, fetch)))
        tasks = read_source(experiment["tasks"], revision, data_dir, fetch) if "tasks" in experiment else None
        frame, counts = clean_experiment(experiment, config["devices"][experiment["device"]], raw, tasks)
        minutes = minute_summary(frame, config["min_samples_per_minute"])
        counts["usable_minutes"] = int(minutes["usable"].sum())
        second_frames.append(frame.drop(columns="task_log_index"))
        minute_frames.append(minutes)
        audit.append(counts)
    pd.concat(second_frames).to_csv(
        output_dir / "telemetry_seconds.csv.gz", date_format="%Y-%m-%dT%H:%M:%SZ",
        compression={"method": "gzip", "mtime": 0},
    )
    pd.concat(minute_frames).to_csv(output_dir / "telemetry_minutes.csv", date_format="%Y-%m-%dT%H:%M:%SZ")
    (output_dir / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Cleaned {len(audit)} experiments into {output_dir}")
