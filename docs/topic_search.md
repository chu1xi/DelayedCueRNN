# 选题与文献检索记录

检索日期为 **2026-11-28（北京时间）**。采用公开网页学术检索，打开期刊、PMC、作者托管全文、预印本和 GitHub。优先阅读决定任务条件、对照和统计解释的正文图及方法。下表为预实验前的短名单。

## 五个候选问题

| 候选与神经现象 | 文献依据、可证伪假设与模型 | 区分解释的实验 | 单人成本与风险 |
| --- | --- | --- | --- |
| A · 情境依赖证据积累。第一次判断用 A 通道，随后提示能否让之前无关的 B 改写最终选择？ | 猕猴 PFC 可编码当前无关的瞬时输入。训练率循环神经网络（RNN）做同一试次的两次决定。假设第一阶段结束时，无关通道的**累计量**在群体状态中有可干预成分。 | 同一刺激、同一阶段边界状态和同一后续通道，比较晚到的“按当时规则累积”与“按新规则重新选择”。比较定向编辑与等范数随机编辑，再用相同参数量的早期遮蔽模型检验行为上限。 [Mante 等，2013](https://doi.org/10.1038/nature12742) · [Pagan 等，2025](https://doi.org/10.1038/s41586-024-08433-6) | 低到中。模拟和校准可用 CPU。风险是模型只记住第一选择，或探针虽能解码但编辑改变两种规则的输出。 |
| B · 听觉序列违例。单音和一阶转移都均衡时，还能形成违例惊讶吗？ | 听觉系统对音符转移概率敏感。令下一个符号以 0.9 概率等于前两符号之积，训练小 RNN 预测下一个符号。假设模型学到二阶条件概率。 | 同一个待预测符号与最后一个输入下只换倒数第二音。比较同时看到两音的网络和屏蔽较早音的同宽网络。若概率不随较早音改变，则削弱假设。 [Maheu 等，2019](https://doi.org/10.7554/eLife.41541) · [Wacongne 等，2012](https://doi.org/10.1523/JNEUROSCI.5003-11.2012) · [Daikoku 等，2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10011828/) | 低。训练样本可在线合成。主要风险是二阶新意弱，预测概率与真实错配负波的关系难以建立。 |
| C · 工作记忆保持。突发干扰后，短时突触可塑性（STSP）能否支持活动恢复？ | 率 RNN 的突触可塑性与持续活动可分别承担短延迟保持。比较有可塑突触状态的网络和同宽固定突触网络。假设短延迟干扰后，恢复依赖残留突触状态，且随间隔增长减弱。 | 同时保留扰动前快照，交叉重置活动／突触变量，用轻度等强扰动和不同等待时间对照。若保留突触状态无益，则削弱假设。 [Masse 等，2019](https://doi.org/10.1038/s41593-019-0414-3) · [公开代码](https://github.com/nmasse/Short-term-plasticity-RNN) | 中高。训练需额外突触状态和时长。Masse 已实施活动和突触状态干预，差异主要在短暂干扰与延迟交互。 |
| D · 头方向路径积分。短暂错误地标对环形状态的拉动能否随本体感觉可靠性改变？ | 学习角速度积分的 RNN 可形成头方向环形表征。训练输入角速度、地标及可靠性提示的率 RNN。假设速度噪声较高时，同一错误地标引起更大的短时角度偏差。 | 匹配真轨迹、地标偏角与地标脉冲，交叉设置速度噪声与训练匹配的可靠性提示。比较没有可靠性信息的同宽网络和圆形融合的规范预测。 [Cueva 等预印本](https://arxiv.org/abs/1912.10189) · [环导航公开代码](https://github.com/p0mik13/PopulCoding_RingNavigationTask_F) | 中高。角度周期性、长程漂移及环几何诊断增加调试成本。统计融合本身已有直接先例。 |
| E · 区间再现的时间缩放。训练范围外的节奏改变来自群体速度，还是只来自读出阈值？ | 猴背内侧额叶和 RNN 的群体动力学速度受情境输入与初始条件调节。训练小 RNN 产生 cue 指定时长。假设新 cue 下的定时差异随群体速度被干预而消失。 | 对同一条轨迹交换情境驱动或只交换模型读出阈值，分别测阈值交叉时间与匹配位置处的轨迹速度。 [Remington 等，2018](https://doi.org/10.1016/j.neuron.2018.05.020) · [预印本](https://doi.org/10.1101/261214) | 中。短序列可用 CPU。范围外失败也可能来自 cue 编码饱和，需额外的任务和模型对照。 |

## 检索词与最近工作

| 对象与检索词 | 阅读范围、已有实验、拟增加的检验 |
| --- | --- |
| A · 'Mante context dependent recurrent dynamics evidence integration'、'within trial switch retrospective context cue'、'post-cue motion color double decision time multiplexed' | Mante 等，图 1、3、5 与讨论，预先给定颜色或运动规则，测选择行为、PFC 群体轨迹及 RNN 的选择向量。当前无关的瞬时信号仍可能出现在 PFC。测到瞬时反应不能说明旧证据的累计量可被新规则调用。A 将两个最终规则延后揭示，固定第一阶段状态并直接编辑旧累计量。 [全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC4121670/) · [NeuroGym 任务源码](https://github.com/neurogym/neurogym/blob/v2.1.0/neurogym/envs/native/contextdecisionmaking.py) |
| A · 'Pagan individual variability flexible decisions pulse context'、'early selection population gating Barbosa' | Pagan 等，图 1–3、扩展数据图 1、方法和代码说明，用大鼠的声音位置／频率脉冲测选择核与群体响应，建立直接输入调制、间接输入调制、选择向量调制的连续组合。扩展数据的语境切换发生在跨试次的区块。A 操作同一试次里已结束的前段证据，其余刺激保持相同。该操作区分“过去证据只保留当时的选择”与“保留可依据新规则读取的累计量”。 [全文 PDF](https://www.marinopagan.com/pagan_lab/assets/Pagan_et_al_2025.pdf) · [RNN 代码](https://github.com/Brody-Lab/flexible_decision_making_rnn) |
| A · 'multiple decisions color motion sensory acquisition post stimulus buffer'、'attention invalid pre-cue feature stimulus competition post-cue' | Kang 等，实验 1、2 及图 3，测颜色／运动双判断的反应时和心理物理核。短刺激下的平行获取与较慢的判断与顺序纳入证据及缓存相符。该范式不含在共享的前段状态上随机决定“保留旧判断”或“回溯换通道”的规则，也未做匹配的状态编辑。A 利用这对条件检验缓存内容是否对特定后续规则有因果效力。另读了 White 等的有效／无效预提示与后提示设计作为近邻范式。 [Kang 等全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC8112870/) · [公开代码](https://github.com/yulkang/2D_Decision) · [White 等全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5077277/) |
| A · 'low-rank RNN context-dependent computation selection mechanisms Zhang' | Zhang 等使用低秩模型分析固定情境下的选择机制。另读 Barbosa 等的听觉选择和跨群体读出几何，提示早期抑制也可能在特定任务中发生。A 的遮蔽对照代表极端的早期信息丢失，而非对这两篇具体生理机制的实现。 [Zhang 等全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12226023/) · [Barbosa 等全文](https://www.nature.com/articles/s41467-023-42519-5.pdf) |
| B · 'auditory mismatch negativity first second order Markov sequence probabilities adaptation'、'minimal transition probs model GitHub' | Maheu 等，图 1、2、方法，将单音频率、交替频率和一阶转移概率的理想观察者惊讶量与 MEG 时程比较。Wacongne 等，模型方法与图 2 后各测试，用带延迟线的预测编码网络模拟稀有音、异常重复与省略。Daikoku 等已测到二至四阶概率条件相关的 MEG 反应。因此 B 的增量限于严格相同的一阶分布、同容量遮蔽和固定末音的反事实比较；二阶预测本身已有证据。 [Maheu 全文 PDF](https://www.unicog.org/publications/Maheu%20Dehaene%20Meyniel%20MEG%20Multiscale%20process%20of%20sequence%20learning%20Elife%202019.pdf) · [作者给出的观察者代码镜像](https://github.com/elifesciences-publications/MinimalTransitionProbsModel) · [Wacongne 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC6703454/) · [Daikoku 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10011828/) |
| C–E · 'working memory short term synaptic plasticity shuffle RNN Masse'、'head direction recurrent ring attractor path integration github'、'Remington flexible sensorimotor timing rapid reconfiguration preprint' | 检查了 C 的突触和活动状态操控、D 的角速度积分训练及 E 的情境驱动和初值操控；初筛链接见候选表。 |

Pagan 的期刊网页直达遇到访问限制，使用作者托管的终版。Maheu 的作者托管正文可读，正文所列 GitHub 镜像直达未能打开，未运行其代码。公开代码用于核对任务范式。本项目独立实现，未下载外部实验数据。检索未覆盖所有付费全文、未发表工作或全部数据库，不作首创判断。

## 预评分

每项 1–5，分数越高越好。新颖性分数反映本次检索后能否指出清晰的增量；实现与算力均以单人、CPU 为准。

| 候选 | 科学意义 | 新颖性证据 | 可检验性 | 实现把握 | 低算力成本 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 5 | 4 | 5 | 4 | 5 | 23 |
| B | 4 | 2 | 5 | 5 | 5 | 21 |
| C | 5 | 2 | 4 | 3 | 3 | 17 |
| D | 4 | 3 | 4 | 3 | 3 | 17 |
| E | 4 | 3 | 3 | 3 | 4 | 17 |

A 和 B 进入预实验。A 的判断依据是同宽遮蔽模型能否提供有信息量的行为对照，以及旧无关轴是否有可重复检查的方向性效果。B 检查负对数似然和固定末音的条件概率，比较不同历史可用性。正式实验将用新的种子，预实验不进入正式汇总。

## 预实验结果与选择

| 候选 | 实际运行 | 关键对照 | 选择依据 |
| --- | --- | --- | --- |
| A | 种子 17，28 单元、每模型 850 步更新，768 个留出基准试次，CPU 1.25 秒。 | 切换后的回溯准确率全输入为 97.14%，遮蔽为 72.66%。前瞻为 95.83% 与 95.96%。旧无关定向编辑的规则差为 0.542，等范数随机方向的绝对规则差为 0.146。不切换时定向差为 −0.155，正式实验保留该对照。 | 行为与状态编辑均有可检验的对照。正式实验提高宽度和训练预算，保留两条编辑轴，并检查更长空白。 |
| B | 种子 39，24 单元、每模型 600 步更新，4,096 个留出试次，CPU 0.36 秒。 | 全历史的负对数似然为 0.344 nat，只给末音为 0.693 nat。全历史预测正符号的概率在正／负奇偶条件下为 0.896／0.095。只给末音时两者同为 0.505。 | 成功显示二阶依赖。已有二阶和更高阶听觉研究使其科学增量以任务控制为主，预测误差与实测脑信号之间还需额外建模。 |

选择 **A**。本次检索能具体定位的增量，是把前瞻与回溯规则放入同一试次，并对同一个决策边界状态做匹配的定向干预。文献范围外的优先性仍待核实。配置、训练日志、留出输出见 `results/pilot_context/` 和 `results/pilot_auditory/`。正式方案在 [protocol.md](protocol.md) 固定。
