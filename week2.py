"""第二周 A1：从第一周原始记录复跑五分钟预测对照。"""
import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.dates as dates
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from a1.clean import clean_experiment, minute_summary
from a1.model import fit_model
from a1.sources import read_source

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/week2"


def compare(test, model, steps):
    """只用起点温度和当时可见的功耗，保留未能评分的窗口。"""
    result = test[["temp_c", "power_w"]].rename(columns={"temp_c": "initial_c"}).copy()
    result.index.name = "origin_utc"
    result["target_utc"] = result.index + pd.offsets.Minute(steps)
    result = result.loc[result.target_utc <= test.index.max()].copy()
    result["actual_c"] = test.temp_c.reindex(result.target_utc).to_numpy()
    result["hold_c"] = result.initial_c
    result["thermal_c"] = model.step(result.initial_c, result.power_w, minutes=steps)
    result["status"] = np.select(
        [result.initial_c.isna(), result.power_w.isna(), result.actual_c.isna()],
        ["missing_initial", "missing_power", "missing_target"], default="ok")
    rows = []
    valid = result.status.eq("ok")
    for name in ("hold", "thermal"):
        error = (result[name + "_c"] - result.actual_c).where(valid)
        result[name + "_error_c"] = error
        rows.append(dict(method=name, scored=valid.sum(), skipped=(~valid).sum(),
                         mae_c=error.abs().mean(), rmse_c=np.sqrt(error.pow(2).mean())))
    return result, pd.DataFrame(rows)


def plot(result):
    fig = Figure(figsize=(11, 6), layout="constrained")
    top, bottom = fig.subplots(2, sharex=True, height_ratios=[2, 1])
    fig.suptitle("Atlas-B   /   Five-minute forecasts on held-out telemetry", fontsize=16)
    top.plot(result.target_utc, result.actual_c, color="#192f48", label="Observed", lw=2.6)
    for name, label, color, style in [("hold", "Temperature hold", "#c15c27", "--"),
                                      ("thermal", "First-order model", "#008678", "-")]:
        top.plot(result.target_utc, result[name + "_c"], style, color=color, label=label)
        bottom.plot(result.target_utc, result[name + "_error_c"], style, color=color)
    top.legend(ncols=3)
    top.set_ylabel("Chip temperature (°C)")
    bottom.axhline(0, color="#192f48", lw=0.8)
    bottom.set_ylabel("Forecast − observed (°C)")
    bottom.set_xlabel("Target time   /   2023-06-29 UTC")
    bottom.xaxis.set_major_formatter(dates.DateFormatter("%H:%M", tz="UTC"))
    for axis in (top, bottom):
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "comparison.png", dpi=160)


def main():
    config = json.loads((ROOT / "data/week2.json").read_text())
    manifest = json.loads((ROOT / "data/model_sources.json").read_text())
    case = next(c for c in manifest["experiments"] if c["id"] == config["experiment"])
    spec = json.loads((ROOT / "data/experiment_config.json").read_text())["devices"][case["device"]]
    raw, tasks = [read_source(case[key], manifest["revision"], ROOT / "data/raw")
                  for key in ("telemetry", "tasks")]
    frame, audit = clean_experiment(case, spec, pd.read_csv(io.BytesIO(raw)), tasks)
    minutes = minute_summary(frame, config["min_samples_per_minute"])
    cutoff = pd.Timestamp(config["train_end_utc"])
    train = minutes.loc[:cutoff]
    test = minutes.loc[minutes.index > cutoff]
    model = fit_model(train.reset_index())
    if config["horizon_s"] != 300 or len(test) <= 5:
        raise ValueError("Week 2 requires a five-minute horizon and a longer holdout")
    result, metrics = compare(test, model, config["horizon_s"] // 60)
    OUT.mkdir(parents=True, exist_ok=True)
    utc = "%Y-%m-%dT%H:%M:%SZ"
    frame["source"] = Path(case["telemetry"]["path"]).name
    frame["sample_period_s"] = 1
    frame["power_source"] = f"{spec['current_column']} (mA) x {spec['nominal_voltage_v']} V / 1000"
    frame.to_csv(OUT / "telemetry.csv", date_format=utc)
    sample = frame.loc[frame.task_active & frame.task_log_index.eq(frame.telemetry_task_index) & frame.chip_temp_c.notna() & frame.estimated_power_w.notna()]
    sample.head(60).to_csv(OUT / "a4_sample.csv", date_format=utc)
    result.to_csv(OUT / "predictions.csv", date_format=utc)
    metrics.to_csv(OUT / "errors.csv", index=False)
    sources = ["week2.py","a1/clean.py","a1/model.py","a1/sources.py","data/week2.json",
               "data/model_sources.json","data/experiment_config.json","uv.lock"]
    metadata = dict(device=case["device"], step_s=60, **config, **asdict(model),
                    audit=audit, revision=manifest["revision"], inputs=case,
                    first_test_utc=test.index[0].isoformat(),
                    sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources})
    (OUT / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")
    plot(result)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
