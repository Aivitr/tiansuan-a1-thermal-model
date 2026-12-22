"""Clean the fixed Atlas-B sample and reproduce the curves in Figure 3(h)."""

from a1.clean import clean_experiment
import io
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from a1.sources import read_source


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "EX2_200B_Sun_FULL_1T_180"
ORBIT_VOLTAGE = 12.1
GROUND_VOLTAGE = 12.0
CURRENT = "I_Atlas200DK-B"
SURFACE = "ATLAS_B_TEMP"
SOLAR_FIELDS = ["MPPT1_Uin", "MPPT1_Iin", "MPPT2_Uin", "MPPT2_Iin"]


def load_inputs(data_dir, fetch):
    manifest = json.loads((ROOT / "data" / "sources.json").read_text())
    revision = manifest["revision"]
    inputs = {
        name: read_source(source, revision, data_dir, fetch)
        for name, source in manifest["files"].items()
    }
    return revision, inputs


def clean_telemetry(raw, tasks):
    """复用正式清洗流程，按第一周交付格式导出。"""
    spec = dict(current_column=CURRENT, surface_column=SURFACE, nominal_voltage_v=ORBIT_VOLTAGE)
    experiment = dict(id=EXPERIMENT_ID, device="ATLAS_B", workload="FULL/1T", series="figure3")
    frame, audit = clean_experiment(experiment, spec, raw, tasks)
    table = frame.drop(columns=["workload", "series"]).reset_index().rename(columns={
        "device": "device_id", "estimated_power_w": "estimated_input_power_w",
    })
    table["timestamp_utc"] = table["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return table, {
        "raw_telemetry_rows": len(raw),
        "cleaned_rows": len(table),
        "nominal_sample_interval_s": 1,
        "observed_interval_counts_s": audit["observed_intervals_s"],
        "start_utc": table["timestamp_utc"].iat[0],
        "end_utc": table["timestamp_utc"].iat[-1],
        "missing_telemetry_rows": audit["missing_seconds"],
        "missing_chip_temperature_rows": audit["missing_chip_temp"],
        "missing_surface_temperature_rows": audit["missing_surface_temp"],
        "missing_current_rows": audit["missing_current"],
        "zero_current_rows": audit["zero_current"],
        "task_log_records": audit["task_records"],
        "task_records_matching_first_sample_index": audit["timestamped_task_index_matches"],
    }


def figure_data(raw, *, in_orbit):
    # Follow the upstream processing order, including filtering before smoothing orbit power.
    current = CURRENT if in_orbit else "Main(mA)"
    voltage = ORBIT_VOLTAGE if in_orbit else GROUND_VOLTAGE
    first_task = raw["INDEX"].ne(-1).to_numpy().nonzero()[0][0]
    data = raw.iloc[first_task:].copy()
    minutes = (data["TIME"] - data["TIME"].min()) / 60
    data = data.loc[minutes.lt(270)].copy()
    data["TIME"] = minutes.loc[data.index].rolling(100).mean()
    data["TEMP"] = data["TEMP"].rolling(100).mean()
    if in_orbit:
        data = data.loc[data[SURFACE].notna() & data[SURFACE].ne(0)].copy()
    data["POWER"] = data[current].rolling(100).mean() / 1000 * voltage
    return data.dropna()


def draw_figure(ground, orbit, output):
    fig, temp_axis = plt.subplots(figsize=(9, 5), layout="constrained")
    power_axis = temp_axis.twinx()
    temp_axis.plot(ground["TIME"], ground["TEMP"], "-.", color="darkorange", label="Ground chip")
    temp_axis.plot(orbit["TIME"], orbit["TEMP"], color="red", label="In-orbit chip")
    temp_axis.plot(orbit["TIME"], orbit[SURFACE], color="hotpink", label="In-orbit surface")
    power_axis.plot(ground["TIME"], ground["POWER"], color="green", label="Ground power (est.)")
    power_axis.plot(orbit["TIME"], orbit["POWER"], color="blue", label="In-orbit power (est.)")

    shadow = orbit[SOLAR_FIELDS].eq(0).all(axis="columns")
    shadow_segments = orbit.loc[shadow].groupby(shadow.ne(shadow.shift()).cumsum())
    shaded = (segment for _, segment in shadow_segments if len(segment) >= 100)
    for index, segment in enumerate(shaded):
        span = temp_axis.axvspan(segment["TIME"].iloc[0], segment["TIME"].iloc[-1],
                                alpha=0.3, color="gray", linewidth=0)
        if index == 0:
            span.set_label("Eclipse (MPPT rule)")

    temp_axis.set(title="Figure 3(h) · Atlas, Full power, 1 thread",
                  xlabel="Time since first task sample (min)", ylabel="Temperature (°C)", ylim=(0, 70))
    power_axis.set(ylabel="Estimated input power (W)", ylim=(0, 14))
    temp_axis.grid(axis="y", alpha=0.2)
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run_week1(data_dir, output, fetch):
    revision, inputs = load_inputs(data_dir, fetch)
    satellite = pd.read_csv(io.BytesIO(inputs["satellite"]))
    ground = pd.read_csv(io.BytesIO(inputs["ground"]))
    tasks = inputs["tasks"]
    cleaned, counts = clean_telemetry(satellite, tasks)
    orbit_curve = figure_data(satellite, in_orbit=True)
    ground_curve = figure_data(ground, in_orbit=False)

    output.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output / "telemetry_clean.csv", index=False)
    orbit_curve[["TIME", "POWER", "TEMP", SURFACE]].to_csv(output / "figure3h_orbit.csv", index=False)
    ground_curve[["TIME", "POWER", "TEMP"]].to_csv(output / "figure3h_ground.csv", index=False)
    draw_figure(ground_curve, orbit_curve, output / "figure3h.png")
    summary = {
        "upstream_revision": revision,
        "environment": {"python": sys.version.split()[0], "pandas": pd.__version__,
                        "numpy": np.__version__, "matplotlib": matplotlib.__version__},
        **counts,
        "figure_orbit_rows": len(orbit_curve),
        "figure_ground_rows": len(ground_curve),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(cleaned):,} cleaned rows and Figure 3(h) to {output}")
