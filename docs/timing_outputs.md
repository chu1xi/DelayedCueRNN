# 新增时长实验的结果字段

本页的时长模拟以配对训练种子为统计单位。所有 NPZ 使用 NumPy 数值数组，读取时可设 `allow_pickle=False`。公开人类行为另以参与者为统计单位，原始来源、筛选及与模型的比较见[人类数据说明](../data/zhou2023/README.md)。

## 输出目录

- `results/timing/` 保存固定 8 步与可变时长两组。配置写明时长顺序、校准与测试样本量、种子、扰动幅度。每个种子的 `test.npz` 是两组和所有条件共享的前后段脉冲、初始情境及目标。
- `results/frozen_timing/` 使用 `results/formal/runs/<seed>/weights.npz` 的全输入权重和同目录归档的原测试刺激，只取空白 1 和 16 步。外部读出、自然输入扰动和提示时刻编辑均为本次补算。
- `results/specialists/` 中训练间隔 1、5、11、15 的四台独立专门网络，各自在对应间隔 2、4、12、14 上测试。其测试输入共享 `results/timing/runs/<seed>/test.npz`。每个专门网络的训练日志、权重及单一时长原始输出均独立保存。
- 每次正式运行复制相应方案、保存开始时间、耗时和 SHA-256。时长主实验额外保存 NumPy 构建信息和实际使用的逐批次时长向量。本地 SHA-256 可用于核对归档文件的一致性。

## 数组

设 G 为配置中的测试时长数，N 为测试试次数，K 为随机方向数。情境顺序为保持、切换，规则顺序为前瞻、回溯，证据轴顺序为旧相关、旧无关。

| 文件／数组 | 维度 | 含义 |
| --- | --- | --- |
| `test.npz: prefix, suffix` | 时间 × N × 2 | 原始标准正态脉冲，标准化前段量为六个脉冲之和除以 √6 |
| `test.npz: first_context, target` | N；2 × 2 × N | 第一情境与每个后段情境、规则对应的真实最终决定量 |
| `*_trials.npz: prediction, input_slope` | G × 2 × 2 × N | 原生输出；对早段旧无关原始输入进行配对扰动的最终斜率 |
| `*_trials.npz: state_slope` | G × 2 × 2 × 2 × N | 提示前状态编辑的斜率，第四维选择目标证据轴 |
| `*_trials.npz: decoded` | G × N × 2 | 延迟和初始情境特异的两条旧证据估计值，来自独立校准 |
| `*_trials.npz: sham_d` | G × K × N | 切换时旧无关轴的等范数、探针共同零空间随机编辑，保留有符号的回溯减前瞻斜率差 |

`*_weights.npz` 为模型输入权重、循环权重、循环偏置、读出权重和截距。按各配置及种子流可重建校准样本和干预方向。训练日志的损失是对应更新批次而非整个测试集的损失。

## 从试次到报告

`by_seed_gap.csv` 中，`input_d` 和 `state_d` 是切换时旧无关证据的回溯减前瞻斜率。`state_d_relevant` 改用旧相关轴，`state_d_stay` 改为保持情境。`sham_abs_d` 在单试次、单随机方向上先取绝对值再平均。`old_irrelevant_r2` 先按初始情境计算留出 R²，再对两情境等权平均。`retro_acc` 为原生回溯选择准确率（0 至 1）；`assisted_retro_acc` 用解出的旧量加真实后段累计量构建决定。二者都取切换条件。

`by_gap.csv` 按时长、训练制度汇总种子。主分析的 `paired_by_seed.csv` 保留每个种子的 E、回溯准确率和效应。`primary.json` 汇总固定减可变，专门网络的 `contrast.json` 汇总专门减可变。正值表示可变训练的 E 更小。预定义主检验和后加的相邻对照分别解释，各时长的次要结果用于描述边界。

## 等距中点与状态交换

`results/followup/` 保存冻结权重的新试次评估。`config.json` 给出时点与随机流，`training_config.json` 给出来源训练种子、架构和扰动幅度。`layout.json` 指明数组维度的标签顺序。`checkpoint_sha256.json` 给出每个种子使用的 6 份源权重的校验值。`protocol.md` 与 `sensitivity.md` 分别记录本轮评估前的方案和随后追加的反向限幅检查。

| 每个种子的文件 | 数组形状和含义 |
| --- | --- |
| `stimuli.npz` | `prefix, suffix` 各为 6 × N × 2，`first_context` 为 N，`switch_target` 为两条规则 × N。 |
| `midpoint.npz` | `prediction, input_slope` 均为 3 个中点 × 3 组 × 2 条规则 × N。三组依次为只练左侧、只练右侧、可变时长。两条规则依次为前瞻、回溯。 |
| `state_fixed.npz, state_variable.npz` | 两数组均为 5 个时点 × 7 个状态条件 × 2 条规则 × N。另有 `means`（时点 × 2 个初始通道 × 40 个单元）和 `outside_fraction`（时点 × 条件，未扰动刺激的状态分量越界比例）。 |

两个实验均用原生输出按正负取选择。`input_slope` 是分别从正负扰动的前段脉冲开始、经历相应时长与状态处理后，两次连续输出之差除以 0.70。校准均值全程固定。统计按试次求出每条规则的平均斜率，回溯减前瞻得到 D，再求 |D − 1/√2|。单时长组先对每台网络独立求误差，再对两侧与三个时点等权平均。各主要差值以完整网络种子为单位计算区间。

例如，在仓库根目录运行以下 Python 片段，可从原始输出得到种子 307 的平均平移增益 **15.0024 个百分点**。

```python
import json
from pathlib import Path
import numpy as np

r = Path("results/followup")
cfg = json.loads((r / "config.json").read_text(encoding="utf8"))
layout = json.loads((r / "layout.json").read_text(encoding="utf8"))
ix = [cfg["state_gaps"].index(gap) for gap in cfg["score_state_gaps"]]
with np.load(r / "runs/307/stimuli.npz", allow_pickle=False) as z:
    truth = z["switch_target"][1] >= 0
with np.load(r / "runs/307/state_fixed.npz", allow_pickle=False) as z:
    output = z["prediction"]
acc = {}
for method in ("native", "mean"):
    m = layout["state_methods"].index(method)
    acc[method] = ((output[ix, m, 1] >= 0) == truth).mean()
print(f"{100 * (acc['mean'] - acc['native']):.4f}")
```

`midpoint_by_seed_gap.csv`、`state_by_seed_gap.csv` 保留逐时点指标。去掉 `_gap` 的文件把指定时点汇总到每个种子。`paired_by_seed.csv` 是对照差，`summary.json` 中各单位注明为百分点或输出／输入标准差。状态条件的 `anchor` 对应同一试次的 8 步状态，在每个测试时点重复作为参照。模型内没有观察到后续规则时，`mean` 已能计算。
