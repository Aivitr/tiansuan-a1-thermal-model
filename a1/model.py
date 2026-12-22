"""Fit a separate stable first-order temperature model per device."""

from dataclasses import asdict, dataclass
import json

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear


@dataclass(frozen=True)
class ThermalModel:
    retention: float
    power_coeff: float
    intercept: float
    task_coeff: float = 0.0

    def equilibrium_temperature(self, power_w, task_fraction=0.0):
        """恒功耗下令下一分钟温度等于当前温度，解出稳态温度。"""
        heat = self.intercept + self.power_coeff * power_w + self.task_coeff * task_fraction
        return heat / (1 - self.retention)

    def step(self, temp_c, power_w, minutes=1, task_fraction=0.0):
        """Advance with constant power during the step, in W and minutes."""
        if minutes < 0:
            raise ValueError("minutes must be nonnegative")
        retained = self.retention ** minutes
        equilibrium = self.equilibrium_temperature(power_w, task_fraction)
        return retained * temp_c + (1 - retained) * equilibrium

    def rollout(self, start_temp_c, power_w, task_fractions=None):
        next_temp = start_temp_c
        trajectory = []
        if task_fractions is None:
            task_fractions = np.zeros(len(power_w))
        for power, fraction in zip(power_w, task_fractions, strict=True):
            next_temp = self.step(next_temp, power, task_fraction=fraction)
            trajectory.append(next_temp)
        return np.array(trajectory)


def read_minutes(output_dir):
    return pd.read_csv(output_dir / "telemetry_minutes.csv", parse_dates=["timestamp_utc"])


def fit_model(train, use_tasks=False):
    """按实验构造相邻分钟对，拟合 T_next = a*T + b*P + c，可选任务占比项。"""
    pairs = []
    for _, experiment in train.groupby("experiment_id", sort=False):
        frame = experiment.sort_values("timestamp_utc").copy()
        frame["previous"] = frame["temp_c"].shift()
        adjacent = frame["timestamp_utc"].diff().dt.total_seconds().eq(60)
        pairs.append(frame.loc[adjacent])
    columns = ["previous", "power_w", "temp_c"] + (["task_fraction"] if use_tasks else [])
    rows = pd.concat(pairs).dropna(subset=columns)
    if len(rows) < 10:
        raise ValueError("Too few adjacent valid minute pairs for model fitting")
    predictors = [rows["previous"], rows["power_w"], np.ones(len(rows))]
    lower, upper = [0.001, 0, -np.inf], [0.9999, np.inf, np.inf]
    if use_tasks:
        predictors.append(rows["task_fraction"])
        lower.append(-np.inf)
        upper.append(np.inf)
    fitted = lsq_linear(np.column_stack(predictors), rows["temp_c"], bounds=(lower, upper))
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return ThermalModel(*map(float, fitted.x))


def write_models(minutes, config, output_dir):
    models = {}
    for device, selected in minutes.loc[minutes["series"].eq("figure3")].groupby("device"):
        model = fit_model(selected)
        powers = selected["power_w"].dropna()
        models[device] = {
            **asdict(model),
            "step_minutes": 1,
            "training_experiments": sorted(selected["experiment_id"].unique()),
            "training_workloads": sorted(selected["workload"].unique()),
            "training_power_min_w": float(powers.min()),
            "training_power_max_w": float(powers.max()),
            "training_power_p05_w": float(powers.quantile(0.05)),
            "training_power_p95_w": float(powers.quantile(0.95)),
            "chip_threshold_c": config["devices"][device]["chip_threshold_c"],
        }
    (output_dir / "models.json").write_text(json.dumps(models, indent=2) + "\n", encoding="utf-8")
    print(f"Fitted models for {', '.join(models)}")
