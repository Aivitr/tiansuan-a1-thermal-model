# A1 · BUPT-1 遥测清洗与热模型

[第二周五分钟预测对照与 A4 接口说明](WEEK2.md) · [预测曲线](outputs/week2/comparison.png)

本项目用公开的 BUPT-1 遥测分别拟合 Atlas-B 和 Pi-A 的芯片热模型。固定数据集包含 13 段在轨实验。最终结果见 [双设备验收报告](outputs/model/report.md)。

## 跑完整实验

在项目目录运行。使用 Python 3.12，依赖版本由 [uv.lock](uv.lock) 固定。原始记录随 [data/raw](data/raw) 提供，每份输入在读取前按 [数据清单](data/model_sources.json) 核验 SHA-256。恢复缺失输入时用 `a1 run --fetch`。

```bash
uv sync --locked
uv run --locked a1 run
uv run --locked python -m unittest discover -s tests
```

也可依次运行 `uv run --locked a1 clean`、`uv run --locked a1 fit` 和 `uv run --locked a1 evaluate`。用 `--output-dir` 指定实验输出目录，用 `--config` 传入实验配置。默认的 [配置](data/experiment_config.json) 记录固定电压、最小有效样本数、预测时长、取样间隔和过温阈值。

| 交付 | 内容 |
| --- | --- |
| [双设备秒级时序表](outputs/model/telemetry_seconds.csv.gz) · [分钟建模表](outputs/model/telemetry_minutes.csv) | 原始字段转换、缺失标记、任务状态和建模覆盖。 |
| [清洗质检记录](outputs/model/data_audit.json) · [运行版本与配置](outputs/model/run_manifest.json) | 逐段采样间隔、缺失和日志匹配数量，输入清单及代码的摘要。 |
| [热模型参数](outputs/model/models.json) · [模型代码](a1/model.py) | 分设备参数、训练负载、功耗范围和回放接口。 |
| [验收报告](outputs/model/report.md) · [逐折指标](outputs/model/fold_metrics.csv) · [逐预测结果](outputs/model/predictions.csv.gz) | 温度误差、过温判定、任务特征对照和留出实验记录。 |

### 双设备字段来源

| 字段或口径 | Atlas-B | Pi-A |
| --- | --- | --- |
| 设备、实验和负载 | 清单中的 `ATLAS_B`，在轨推理的四档功率和 1/4 线程 | 清单中的 `PI_A`，在轨压力测试 1–4 核，另有一段图像推理 |
| 时间和温度 | 在轨 CSV 的 Unix 秒 `TIME`、芯片 `TEMP`、外壳 `ATLAS_B_TEMP` | 在轨 CSV 的 Unix 秒 `TIME`、芯片 `TEMP`、外壳 `PI_A_TEMP` |
| 估算功耗 | `I_Atlas200DK-B`（mA）× 12.1 V ÷ 1,000 | `I_Pi-A`（mA）× 5.1 V ÷ 1,000 |
| 任务活动 | 四组单线程实验按 JSON 毫秒级 `[start_time, end_time)` 对齐，每条日志用区间内首个秒样本核对 `INDEX` | 推理实验的 CSV `TASK_INDEX >= 1` 表示任务活动，独立 JSON 中带秒级起始时间的记录用于核对。压力测试仅有文件级负载标识 |

每段独立检查整秒与重复时间戳、排序并补齐秒级网格。网格缺席、芯片或外壳温度缺失、电流缺失分别标记。外壳零值按上游绘图规则视为缺失，电流零值保留并单独计数。任务日志未覆盖的实验保留未知状态。每分钟取有效秒样本的平均值，有效计数达到 54 才输出对应温度、功耗或任务活动比例；分钟标签使用该时段右端点（UTC）。

### 拟合、评估和复用

用相邻分钟拟合 `T_next = retention × T + power_coeff × P + intercept`，约束温度保留系数在 0 和 1 之间、功耗系数非负。功耗 `P` 对应下一步区间，两台设备分别拟合。测试时取同一留出窗口比较一阶热模型和温度保持基线。

- **主评估**按完整实验留出。在起始时刻读取一次温度，分别做 5、15、30、60 分钟推演。遥测预测保持起点已知功耗，条件回放提供留出时段的实际功耗，分别报告终点和整条轨迹的误差。
- **时间前推验证**（`forward`）只用测试实验开始前已结束的实验拟合。主评估（`main`）允许使用较晚的其他实验。两组指标分别汇总。
- 分步执行时会校验代码、配置和清洗产物摘要。重新清洗后需先拟合，再评估。完整重建使用 `uv run --locked a1 run`。
- **任务特征对照**使用相同的训练分钟和预测窗口，比较有无任务活动比例的条件回放。Atlas-B 逐个留出有日志的实验，Pi-A 只在一段图像推理实验内用更早的时间块训练。默认按 40%、70%、100% 设置边界。最后一折测试段任务活动比例为零，60 分钟每种方法共 10 个重叠窗口。
- **过温口径**按分钟平均芯片温度达到阈值计数，输出误报、漏报和过温时长误差。Atlas-B 的芯片测点阈值仍缺来源，相关指标留空。Pi-A 使用论文报告的 80 °C 芯片降频阈值。 [论文过温实验](https://arxiv.org/html/2401.03435#S3.SS2)

回放器可直接使用 `ThermalModel.step`，输入当前温度（°C）、区间估算功耗（W）和持续时长（分钟）。下面用 Atlas-B 参数推演 15 分钟，已验证的输入范围和负载档位见参数文件。

```python
import json
from pathlib import Path
from a1.model import ThermalModel

params = json.loads(Path("outputs/model/models.json").read_text())["ATLAS_B"]
model = ThermalModel(params["retention"], params["power_coeff"], params["intercept"])
next_temp_c = model.step(temp_c=25.0, power_w=8.0, minutes=15)
```

## 第一周演示

固定样例选用 Atlas-B 在轨全功率单线程推理实验 `EX2_200B_Sun_FULL_1T_180`。交付包括在轨清洗时序表，以及论文 Figure 3(h) 温度与功耗曲线的独立面板，后者包含原图的地面对照。

在 Python 3.12.3 环境中验证。演示用的三个输入及 SHA-256 见 [sources.json](data/sources.json)。

```bash
uv run --locked a1 week1
```

现场运行最后一条命令，然后检查以下输出。

| 文件 | 演示内容 |
| --- | --- |
| [telemetry_clean.csv](outputs/telemetry_clean.csv) | 从 2023-06-29 02:58:23 UTC 到 07:40:32 UTC，共 16,930 行。展示温度、估算功耗、缺失标记和逐秒任务状态。 |
| [figure3h.png](outputs/figure3h.png) | 在轨和地面温度与估算功耗。灰色区间沿用原脚本按四路太阳能输入遥测判定阴影的规则。 |
| [figure3h_orbit.csv](outputs/figure3h_orbit.csv) · [figure3h_ground.csv](outputs/figure3h_ground.csv) | 供复查的图表数值。各列沿用上游命名，`TIME` 为相对于该次实验首个任务样本的分钟数，`POWER` 为估算瓦数。 |
| [summary.json](outputs/summary.json) | 输入版本、运行环境、采样间隔分布、各字段缺失数量和任务对齐结果。 |

### 第一周样例字段

| 输出字段 | 原始来源与规则 |
| --- | --- |
| `timestamp_utc`, `telemetry_missing` | 在轨 CSV 的 `TIME` 是 Unix 秒。检查整数时间戳和重复记录，排序后补齐 1 秒时间网格。原始记录缺席时标记为缺失。此样例的 16,929 个相邻时间差均为 1 秒。 |
| `experiment_id`, `device_id` | 由固定实验的文件名和上游数据目录确定。设备编号为 `ATLAS_B`。 |
| `chip_temp_c`, `chip_temp_missing` | 在轨 CSV 的 `TEMP`，单位 °C。本次运行的芯片温度均有效。 |
| `surface_temp_c`, `surface_temp_missing` | 在轨 CSV 的 `ATLAS_B_TEMP`，单位 °C。按原图脚本将 0 视作缺失。共有 8,465 行标记为缺失，CSV 中保留空值。 |
| `input_current_ma`, `input_current_missing`, `estimated_input_power_w` | 在轨 CSV 的 `I_Atlas200DK-B`，单位 mA。按原图脚本用电流乘固定电压 12.1 V 换算成 W。保留 59 个原始电流零值。 |
| `telemetry_task_index` | 在轨 CSV 的 `INDEX`，保留原值及其 `-1` 哨兵值。 |
| `task_active`, `task_log_index` | 同一在轨实验的 JSON。用 Unix 毫秒的 `start_time`（含）和 `end_time`（不含）判断秒级采样点是否落在任务时段内。区间内附上 JSON 的 `index`。区间外任务索引为空。4,098 条日志的首个区间内遥测样本都匹配原始 `INDEX`。 |

清洗时序表保留全时段和缺失标记。图表复现采用上游脚本的独立处理流程，包括首个任务样本起算、前 270 分钟、100 行滚动平均，以及在轨外壳温度为零的行过滤。地面对照使用 `Main(mA)` 和 12 V 估算功耗。复现结果和上游已发布曲线表逐行比对通过，在轨 8,001 行，地面 16,101 行。

本周覆盖单个 Atlas-B 实验。功耗采用固定电压估算，实际输入电压的变化未纳入。Figure 3(h) 重现原图曲线、双轴和阴影区间，采用独立面板布局。

[上游 Figure 3 脚本](https://github.com/OPEN-TianSuan/MobiCom24-SatelliteCOTS/blob/951b41521351d535b7c2354916d9c4991602e8c7/Temperature-Power-Variations/plot-section3-figure3.py) · [上游处理结果](https://github.com/OPEN-TianSuan/MobiCom24-SatelliteCOTS/tree/951b41521351d535b7c2354916d9c4991602e8c7/Temperature-Power-Variations/Processed-Data)
