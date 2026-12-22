import json
import unittest

import numpy as np
import pandas as pd

from a1.clean import clean_experiment, minute_summary
from a1.evaluate import chronological_folds, experiment_folds, forecasts, pi_task_folds
from a1.model import ThermalModel, fit_model


class CleaningTests(unittest.TestCase):
    def test_gap_and_atlas_millisecond_task_alignment(self):
        raw = pd.DataFrame({
            "TIME": [103, 100, 101],
            "TEMP": [25, 23, 24],
            "ATLAS_B_TEMP": [3, 0, 2],
            "I_Atlas200DK-B": [1000, 0, 500],
            "INDEX": [-1, -1, 7],
        })
        experiment = {"id": "sample", "device": "ATLAS_B", "workload": "test", "series": "figure3"}
        spec = {"nominal_voltage_v": 12.1, "current_column": "I_Atlas200DK-B",
                "surface_column": "ATLAS_B_TEMP"}
        tasks = json.dumps([{"start_time": 100500, "end_time": 102000, "index": 7}]).encode()
        cleaned, counts = clean_experiment(experiment, spec, raw, tasks)
        self.assertEqual(cleaned["telemetry_missing"].tolist(), [False, False, True, False])
        self.assertEqual(cleaned["surface_temp_missing"].tolist(), [True, False, True, False])
        self.assertEqual(cleaned["task_active"].tolist(), [False, True, False, False])
        self.assertEqual(counts["timestamped_task_index_matches"], 1)
        self.assertEqual(cleaned["estimated_power_w"].iloc[0], 0)
        self.assertAlmostEqual(cleaned["estimated_power_w"].iloc[1], 6.05)
        summary = minute_summary(cleaned, min_samples=3)
        self.assertEqual(summary["temp_count"].item(), 3)
        self.assertTrue(summary["usable"].item())


def temperature_example():
    time = pd.date_range("2023-06-29T01:00:00Z", periods=32, freq="min")
    power = np.resize([3, 3.5, 7, 4, 4.8, 6], len(time))
    model = ThermalModel(0.9, 0.3, 0.2)
    temp = np.append(21.0, model.rollout(21.0, power[1:]))
    return pd.DataFrame({
        "experiment_id": "example",
        "timestamp_utc": time,
        "workload": "test",
        "temp_c": temp,
        "power_w": power,
        "task_fraction": 1.0,
    })


class ThermalTests(unittest.TestCase):
    def test_fit_follows_adjacent_pairs_only(self):
        data = temperature_example().drop(index=[8, 13])
        model = fit_model(data)
        np.testing.assert_allclose([model.retention, model.power_coeff, model.intercept],
                                   [0.9, 0.3, 0.2], atol=1e-10)
        self.assertAlmostEqual(model.step(20, 6, minutes=10), model.rollout(20, np.full(10, 6))[-1])

    def test_forecast_does_not_read_future_power(self):
        test = temperature_example()
        changed = test.copy()
        changed.loc[1:, "power_w"] += 2.5
        config = {"horizons_minutes": [5], "forecast_stride_minutes": 100,
                  "devices": {"PI_A": {"chip_threshold_c": 80}}}
        models = {"thermal": ThermalModel(0.9, 0.3, 0.2)}
        original, modified = [
            {row["mode"]: row["predicted_temp_c"]
             for row in forecasts("PI_A", "fold", "main", table, models, config)}
            for table in (test, changed)
        ]
        self.assertEqual(original["telemetry_forecast"], modified["telemetry_forecast"])
        self.assertNotEqual(original["conditioned_replay"], modified["conditioned_replay"])

    def test_forward_excludes_overlapping_experiments(self):
        first = temperature_example()
        tables = [first]
        for name, offset in [("overlap", 10), ("later", 40)]:
            tables.append(first.assign(experiment_id=name,
                                       timestamp_utc=pd.date_range(first.timestamp_utc.iloc[0] + pd.offsets.Minute(offset), periods=32, freq="min")))
        folds = list(chronological_folds(pd.concat(tables)))
        self.assertEqual(len(folds), 1)
        name, train, test = folds[0]
        self.assertEqual(name, "later")
        self.assertEqual(set(train.experiment_id), {"example"})
        self.assertLess(train.timestamp_utc.max(), test.timestamp_utc.min())

    def test_training_and_holdouts_are_separate(self):
        data = temperature_example()
        both = pd.concat([data, data.assign(experiment_id="second")])
        for _, train, test in experiment_folds(both):
            self.assertTrue(set(train["experiment_id"]).isdisjoint(test["experiment_id"]))
        for _, train, test in pi_task_folds(data):
            self.assertLess(train["timestamp_utc"].max(), test["timestamp_utc"].min())


if __name__ == "__main__":
    unittest.main()
