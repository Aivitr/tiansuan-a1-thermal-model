import pandas as pd


def write_report(metrics, audit, models, config, output_dir):
    lines = [
        "# A1 双设备热模型验收报告",
        "",
        "温度目标为芯片 `TEMP`，每台设备独立拟合。一分钟窗口内须有至少 "
        f"{config['min_samples_per_minute']} 个有效秒样本。训练与评估均使用时间窗右端点。",
        "",
        "## 温度误差",
        "",
        "表中是预测窗口终点 MAE，单位 °C。每个留出窗口从一次温度观测起步。"
        "遥测预测把起点时已知的功耗保持到窗口结束。条件回放输入留出实验的实际功耗序列，"
        "用于检验已知功耗场景下的热响应。",
        "主评估按完整实验逐个留出。Atlas-B 有八段在轨推理，Pi-A 有四段在轨压力测试。",
        "",
        "| 设备 | 用法 | 方法 | " + " | ".join(f"{h} 分钟" for h in config["horizons_minutes"]) + " |",
        "| --- | --- | --- | " + " | ".join("---:" for _ in config["horizons_minutes"]) + " |",
    ]
    main = metrics.loc[metrics["analysis"].eq("main")]
    names = {"telemetry_forecast": "遥测预测", "conditioned_replay": "条件回放",
             "persistence": "温度保持", "thermal": "一阶热模型"}
    for (device, mode, method), group in main.groupby(["device", "mode", "method"], sort=True):
        errors = group.set_index("horizon_min")["mae_c"]
        values = [f"{errors[h]:.2f}" if h in errors else "—" for h in config["horizons_minutes"]]
        lines.append(f"| {device} | {names[mode]} | {names[method]} | " + " | ".join(values) + " |")
    lines.extend(["", "## 按时间前推验证", "",
                  "上表检验跨实验泛化，训练集可包含较晚的实验。下表仅用测试开始前已结束的实验训练，"
                  "每台设备的首段实验只用于训练。表中为终点 MAE（°C），窗口数按每种方法单独计。", "",
                  "| 设备 | 分钟 | 窗口数 | 温度保持 | 起点功耗预测 | 给定功耗回放 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    forward = metrics[metrics["analysis"] == "forward"]
    for (device, horizon), group in forward.groupby(["device", "horizon_min"]):
        errors = group.set_index(["method", "mode"])["mae_c"]
        lines.append(f"| {device} | {horizon} | {group.windows.iloc[0]} | "
                     f"{errors['persistence', 'telemetry_forecast']:.2f} | "
                     f"{errors['thermal', 'telemetry_forecast']:.2f} | "
                     f"{errors['thermal', 'conditioned_replay']:.2f} |")
    lines.extend(["", "## 过温判定（跨实验留出）", ""])
    for device, spec in config["devices"].items():
        threshold = spec["chip_threshold_c"]
        if threshold is None:
            lines.append(f"- **{device}** 尚无与公开芯片遥测测点匹配的阈值。过温判定和误报、漏报指标留空，"
                         "温度误差照常报告。论文中的 30 °C 对应外壳测点。"
                         "[论文过温实验](https://arxiv.org/html/2401.03435#S3.SS2)")
            continue
        lines.append(f"- **{device}** 使用 {threshold:g} °C 芯片阈值。[阈值来源]({spec['chip_threshold_source']})")
        mask = main["device"].eq(device) & main["method"].eq("thermal")
        for row in main.loc[mask].itertuples():
            recall_error = ("无法估计" if pd.isna(row.false_negative_rate)
                            else f"{row.false_negative_rate:.1%}")
            lines.append(f"  - {names[row.mode]} {row.horizon_min} 分钟。{int(row.overheat_positive)} 个终点正例，"
                         f"误报 {int(row.false_positive)} 次，漏报 {int(row.false_negative)} 次，"
                         f"漏报率 {recall_error}，过温时长平均误差 {row.hot_duration_mae_min:.2f} 分钟。")
    lines.extend(["", "## 任务特征对照", "",
                  "Atlas-B 使用四个有任务日志的单线程实验逐个留出。Pi-A 只在一组带日志的推理实验内"
                  "按时间块前推验证。条件回放使用已知的任务活动比例。", "",
                  "| 设备 | 时长（分钟） | 每种方法窗口数 | 仅功耗 MAE（°C） | 加任务特征 MAE（°C） |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    task = metrics.loc[metrics["analysis"].eq("task_ablation")]
    for (device, horizon), group in task.groupby(["device", "horizon_min"]):
        errors = group.set_index("method")["mae_c"]
        lines.append(f"| {device} | {horizon} | {group.windows.iloc[0]} | {errors['thermal']:.2f} | {errors['thermal_with_tasks']:.2f} |")
    lines.extend(["", "Pi-A 任务对照仅覆盖一次推理实验。窗口可能重叠，样本数不能视作独立实验数。"
                  "各折活动占比见 coverage.csv，任务特征的增益仍需更多独立实验验证。"])
    lines.extend(["", "## 数据与负载覆盖", ""])
    for device, model in models.items():
        records = [record for record in audit if record["device"] == device]
        matches = sum(record.get("timestamped_task_index_matches", 0) for record in records)
        timed = sum(record.get("timestamped_task_records", 0) for record in records)
        lines.append(f"- **{device}** 清洗 {len(records)} 段数据。有时间戳的任务记录对齐 {matches:,}/{timed:,}。"
                     f"主模型训练负载包括 {', '.join(model['training_workloads'])}，一分钟估算功耗"
                     f"覆盖 {model['training_power_min_w']:.2f}–{model['training_power_max_w']:.2f} W"
                     f"（5%–95% 分位 {model['training_power_p05_w']:.2f}–{model['training_power_p95_w']:.2f} W）。")
    lines.extend(["", "逐折训练与测试范围以及超出训练功耗范围的分钟数见 [coverage.csv](coverage.csv)。"
                  "各折结果见 [fold_metrics.csv](fold_metrics.csv)。汇总、逐预测误差和质量记录分别见 "
                  "[metrics.csv](metrics.csv)、[predictions.csv.gz](predictions.csv.gz) 和 [data_audit.json](data_audit.json)。",
                  "", "功耗由原始设备电流和固定电压换算。覆盖范围来自本次公开的在轨实验。", ""])
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
