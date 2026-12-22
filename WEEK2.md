# A1 第二周 · Atlas-B 未来 5 分钟预测

使用 Python 3.12 和 uv。在解压目录执行 `uv sync --locked`，然后执行 `uv run --locked python week2.py`。输入随包提供。固定配置见 data/week2.json，电压与字段映射见 data/experiment_config.json。原始 CSV、JSON 的路径及 SHA-256 由 data/model_sources.json 指定，只读取第一周 FULL/1T 实验。代码摘要、原仓库版本、质检计数和模型参数见 outputs/week2/model.json。实验无随机步骤。

## 五分钟现场演示

1. 第一分钟打开 outputs/week2/telemetry.csv，展示同一秒的温度、功耗、日志编号和外壳缺失标记。
2. 第二分钟运行上述命令，展示 week2.py 中的时间切分和 compare 函数。
3. 第三分钟看 comparison.png。深蓝是实测，橙色虚线为温度保持，绿色为一阶预测。横轴是目标 UTC，下图是预测减实测。
4. 第四分钟读 errors.csv。125 个配对窗口中，保持法 MAE 为 0.37 °C，一阶模型为 1.28 °C。本段短时温度变化小，保持法更准。最后一分钟只有 33 秒，目标温度缺失，双方均跳过该窗口。
5. 第五分钟展示 a4_sample.csv 和 model.json。下一轮优先验证在训练段加入负载停止后的降温样本，能否降低后续低功耗段的系统偏差。

## 时间与评价

实验为 2023-06-29 02:58:23 至 07:40:32 UTC。按自然分钟取均值，用右端点标记，字段每分钟至少需要 54 个有效秒。训练仅用标签截至 05:30 的分钟，留出从 05:31 开始。每 60 秒发起一次预测，目标在 300 秒后。保持法直接沿用起点温度，一阶模型保持起点功耗并连续推算五步。窗口有重叠。此单段实验的结果只代表本次切分。

predictions.csv 的 origin_utc、target_utc 是预测起点和目标时刻。initial_c、power_w 为起点观测，actual_c 是目标实测，hold_c、thermal_c 为两种预测。*_error_c 为带符号误差。status=ok 进入配对统计，missing_initial、missing_power、missing_target 分别表示缺起点温度、功耗、目标温度。errors.csv 的 scored、skipped 为计分和跳过数，mae_c、rmse_c 为平均绝对误差和均方根误差，单位 °C。

## A4 交接

a4_sample.csv 取前 60 条任务编号一致且有任务、有效芯片温度和功耗的秒记录，沿用 telemetry.csv 列名。按 timestamp_utc 读取，勿假定相邻行必隔一秒。完整表按秒排序，缺测留空。

|字段|含义|
|---|---|
|device、experiment_id、workload、series、source|设备 ATLAS_B、实验编号、全功率单线程、来源图组、原始 CSV 文件名|
|timestamp_utc、sample_period_s、telemetry_missing|原 TIME 为 Unix 秒，转 UTC，原始周期 1 秒，缺行标记|
|chip_temp_c、surface_temp_c|TEMP 芯片温度与 ATLAS_B_TEMP 外壳温度，单位 °C。外壳零值按原图规则留空。各自的 *_missing 标明缺失|
|input_current_ma、input_current_missing、estimated_power_w、power_source|同秒 I_Atlas200DK-B 电流及缺失标记。固定 12.1 V × mA / 1000 估算设备输入瓦数，保留原始零电流|
|telemetry_task_index、task_log_index、task_active|遥测 INDEX 保留 -1。日志按毫秒起止区间左闭右开匹配秒采样点。无匹配时日志编号空。4,098 条记录的区间内首个遥测索引匹配|

芯片、外壳、电流与任务活动可在各自有效的同秒联合使用。外壳缺 8,465 个读数，芯片和电流完整。秒采样只能关联采样点的任务，设备总功耗含空闲开销，无法给出逐次推理独占功耗。模型仅适用此 Atlas-B 样例，步长 60 秒，输入分钟平均功耗 W。每步按 T_next = retention × T + power_coeff × P + intercept 计算，输出 °C。
