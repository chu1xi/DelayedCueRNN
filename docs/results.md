# 结果字段

## 逐次运行与汇总

- `performance_by_seed.csv` 中 `accuracy` 为比例，`rmse` 为标准化决定量的误差。`switch=0/1` 表示保持／切换。`gap` 为模型步数。第一判断行以 `gap=-1, switch=-1, rule=initial` 标识。
- `intervention_by_seed.csv` 中 `slope` 为相反编辑的最终决定量差除以两倍编辑幅度。`sham_abs_slope` 在每个随机方向及试次上取绝对值再平均。
- `contrasts_by_seed.csv` 中 `d_irrelevant` 与 `d_relevant` 为定向编辑的回溯斜率减前瞻斜率。`sham_abs_d_irrelevant` 为等范数随机编辑的绝对配对规则差均值。`accuracy_gain_pp` 为回溯时全输入减遮蔽的准确率百分点。
- `decoders_by_seed.csv` 含每个初始情境、每个方向的提示前留出 R²、编辑范数和首个决定量沿该方向的即时斜率。`perturb_norm_ratio` 为一次编辑的 L2 范数除以该情境下平均状态范数。
- 每个 `*_summary.csv` 先在种子内汇总，再给独立种子之间的均值、样本标准差和最小／最大值。一个种子的预实验或快速运行用空字段表示跨种子标准差。
- `exploratory/delay_probe_by_seed.csv` 在每个延迟用独立校准样本重新拟合 Ridge，在原留出试次测 R²。表内先平均两个初始情境的 R²，随后汇总种子。

## `trials.npz` 的数组和索引

索引从 0 开始。使用 `numpy.load(path, allow_pickle=False)`。数组都来自对应种子的留出试次或独立校准。

| 数组 | 维度顺序 |
| --- | --- |
| `prefix`、`suffix` | 时间、试次、感官通道。 |
| `first_context`、`initial_target` | 试次。 |
| `initial_prediction` | 模型（全输入、遮蔽）、试次。 |
| `target` | 保持或切换、规则、试次。各空白长度采用同一目标。 |
| `prediction` | 模型（全输入、遮蔽、完整解析、遮蔽解析）、空白、保持或切换、规则、试次。 |
| `targeted_slope` | 空白、保持或切换、规则、轴、试次。 |
| `sham_slope` | 空白、保持或切换、规则、轴、随机方向、试次。 |
| `probe_weights`、`probe_state_means`、`probe_intercepts` | 首个情境分别配一个「单元 × 轴」矩阵、一个单元向量和一个轴向量。 |
| `edit_vectors`、`sham_vectors` | 初始情境、轴、单元。随机向量在轴和单元之间多一个随机方向维度。 |
| `initial_targeted_slope` | 初始情境、轴。正式与快速配置增加了该字段。 |

规则按前瞻、回溯排列，轴按旧相关、旧无关排列，空白按 `config.json` 的 `test_gaps` 排列。第一阶段结束后，两种后段规则的展开共享相同状态和相同感官测试样本。
