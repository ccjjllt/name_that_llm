# Name That LLM 研究概况

任务是从回答正文识别 18 个候选模型。官方训练集有 2,699 篇、150 题。按题分折，以 balanced accuracy（BA）为主，同时记录每类召回、短文和逐条改判。短文指不足 100 词的正文。

## 公开榜与本队成绩

12 月 15 日公开代码最高报告分为 **0.743**（`lightningv08` v65：Qwen3.8-27B + Kimi INT3 + Paired ATLAS）与 **0.741**（`kozykappa` v55，`scriptVersionId=382764728`：在 0.738 精确同题匹配与 GLM／Kimi／GPT／ATLAS 底座上增加 Matched Family Calibration）。12 月 15 日公开榜首为 **0.842**，前十门槛 **0.813**。 [公开代码排序](https://www.kaggle.com/competitions/name-that-llm/code?sortBy=scoreDescending) · [榜单](https://www.kaggle.com/competitions/name-that-llm/leaderboard) · [kozykappa v55](https://www.kaggle.com/code/kozykappa/ntl-lb-0-741-dual-family-prompt-matching?scriptVersionId=382764728)

| 本队提交 | 本地存档的官方结果 |
| --- | --- |
| zayd Sibling Odds v1，58816493 | **0.721**。 [回执](../runs/current_frontier_20261124/official_comparison.json) |
| RanJeet v1（58768811）与 Gemini 破折号修复（58813845） | 均为 **0.720**。 [回执](../runs/current_frontier_20261124/official_comparison.json) |
| Dennis Guarded Fable v1（58754662）与 ATLAS（58768879） | 均为 **0.718**。 [回执](../runs/atlas_0719_20261123/official_comparison.json) |
| LumiBee Kiro v66，58865511 | **0.721**，已完成。 [回执](../runs/kiro_0722_20261125/official_comparison.json) |
| Rohan v12，58919923 | **0.725**，已完成。 [回执](../runs/rohan_0725_20261126/submission.json) |
| flexonafft v49，59640028 | **0.702**，已完成（实际解析至 `scriptVersionId=371027580`，未复现 0.730）。 [回执](../runs/flexonafft_0730_20261210/submission.json) |
| kozykappa v55，59898788 | **0.738**，当前本队已评分最高；同代码固定版本较社区报告 0.741 波动 `-0.003`，反映硬阈值与规则后处理对公榜 40% 切分的敏感性。 [回执](../runs/kozykappa_0741_20261215/submission.json) |

## 12 月防过拟合架构与 OOF 实测

由于公开榜仅占测试集约 40%，私榜 60% 存在类别先验偏移风险，本阶段起全面禁用标点硬禁令、均匀 Sinkhorn、硬 Hungarian 分配与手工魔数倍率，统一采用按 `prompt_id` 分组 5 折交叉拟合与低自由度正则融合：

- **零泄漏 12 月总语料 v2**：融合 Open Pool v21 及多项 12 月专项语料，经精确/归一化去重、与官方训练集 TF-IDF 余弦 `< 0.35` 过滤、剔除高泄漏源与路由风险样本，最终保留 **477,965** 条纯净回答，并构建精确 18 类均衡子集（144,000 条，8,000/类）、多模型同题面板（≥4 模型，407,566 条）及 Claude/GPT/Gemini 三大家族子集（含 11,604 条核验 `gemini-3.7-flash`、30,030 条 `claude-fable-5`、22,368 条 `kimi-k3`、8,981 条 `qwen3.8-max`）。
- **GLM 逐 Token 轨迹 1D-CNN 分层 `(G, B, W)` 融合（按题 20,000 次配对自助法审计）**：
  - 6 个公开阅读器单温度单纯形基线（`T=0.919`）：5 折 OOF **BA = 0.6857，NLL = 0.8457**；
  - 叠加 PB115 INT4（仅改 2 列 GLM 偏移）：**BA = 0.7306，NLL = 0.7525**（净改判 `+128/-7`）；
  - 叠加 3 类 GLM 轨迹 1D-CNN 的 1 参数 `G` 通道（`beta=[0.280, 0, 0]`）：**BA = 0.7350**（`dBA = +0.0044 ± 0.0020`，95% CI `[+0.0007, +0.0085]`，`P>0 = 0.987`，NLL `0.7406`，短文 `+0.86 pp`）；
  - 叠加 18 类轨迹 CNN 的 2 参数 `G+B` 通道（`beta=[0.362, 0.372, 0]`）：**NLL 进一步降至 0.7339**（`-0.0187`），`BA = 0.7343`（`P>0 = 0.947`）；放开族内 `W` 通道后正则自动将 `beta_W` 收缩为 `0.000`（证实 2,399 条非 GLM 样本上族间 `B` 增益 `+0.2689 nats/row` 显著为正，而族内 `W` 过自信应置零）。
  - 为确保训练/推理 100% 通道一致，已单独训练二值 `top1` 对齐的 `cols4` 12 通道版本（`cnn3` OOF AUC `0.8865`, NLL `0.2831`; `cnn18` AUC `0.7187`）。
- **部分同题组注入式 DP 理论修正**：严格证明在无放回多作者同题组下，作者倾向 $\theta$ 与行级先验 $\pi_c$ 不相等（$\pi_c = \sum_m B_m a_{mc} / \sum_m m B_m$），BA 最优解码必须按行级先验逆加权 $\arg\max_c (q_{ic}/\pi_c)$；默认先以 `rho_d=0` 保守部署，待 40/60 先验偏移仿真验证后再决定是否开启。

## 同底座证据

C2 有 300 篇，其中短文 153 篇，缺两种 GLM 和 Fable 真值。独立评估使用 GEN003 的 191 篇 Claude、三源 Kimi／Flash 的 191 篇短文，以及 Prvsiyan 895 篇全类留源和其中 316 篇严格留题。已排查可见训练正文重合，公开底座各检查点的完整训练经历未知。

| 改动 | C2 与独立对照 |
| --- | --- |
| 成对候选排序 | 在已评分的 Gemini 补丁之上，Prvsiyan 895 篇改对 5、改错 0，BA +0.63 个百分点。C2 短文改对 0、改错 2，严格留题短文零改判。 [逐条对照](https://www.kaggle.com/code/zhuating/ntl-official-choice-transfer/versions/1) |
| GLM 扩覆盖 | 同样的 87,409 个估计位置只能打分 587 篇，行上限从 30% 放宽至 40% 无变化。预算增约一半后的折外边际为 +0.15 个百分点，区间跨零。 [覆盖消融](https://www.kaggle.com/code/zhuating/ntl-lumibee-pb115-coverage/versions/1) |

三阶段候选并集对 C2 的 101 个原判错误覆盖 82 个，加入共同成员后覆盖 93 个，计入全部成员和新增读出后覆盖 95 个。Prvsiyan 对 168 个原判错误覆盖 164 个。候选可见性还需经过实际改判与留源检验。两份成员分数归档同目录存有阶段分数、覆盖和原判。 [候选审计](https://www.kaggle.com/code/zhuating/ntl-member-candidate-frontier/versions/1) · [历史 NPZ](../runs/claude_group_20261125/colab_input/ntl-sibling-odds-member-trace/atlas_baseline/member_scores.npz) · [留源 NPZ](../runs/claude_group_20261125/colab_input/ntl-prvsiyan-member-trace/atlas_baseline/member_scores.npz)

同一候选和 160-token 窗口的历史折外对照中，GLM 的 Low 档加段落请求比旧空用户前缀高 0.48 个百分点，推理档位和前缀一并改变。冻结 Native 的 GPT‑5.6 轨迹在三型号上净改对 9 篇，其独立线上增量待验证。 [GLM 对照](../runs/glm_user_prefix_20261121/glm_user_prefix_metrics.json) · [轨迹对照](../runs/native_frozen_siblings_20261121/output/native_frozen_siblings.json)

## 保留参照与暂停的 GPU 方向

- 保留官方原始数据、现训练输入 `data/q8_protocol`、自训 Q8 五折 OOF 和一份全量适配器。Native 的 GPT‑5.6 冻结轨迹及通用 Qwen3.5 读出可作对照。Comp 权重路径已核实，修复后的推理耗时和净收益仍待实测。 [Q8 五折](../runs/q8_official_20261113/five_fold_oof.json) · [训练入口](../src/ntllm/train_lora.py)
- **Claude 同请求组训练**。已固定 44,522 篇共同输入，其中 308 个三路组、77 个二路组。比较组分配损失与普通分类，训练及同底座评估待完成。 [输入审计](https://www.kaggle.com/code/zhuating/ntl-claude-group-input/versions/1) · [冻结输入](../runs/claude_group_20261125/colab_input/)
- **GLM 双前缀似然**。固定权重、低推理档和正文，对比任务前缀与空用户消息。校准 576 篇、严格留源 316 篇，配对评分待完成。 [冻结面板](https://www.kaggle.com/code/zhuating/ntl-glm-prefix-response-panel/versions/1)
- **DRJ 独立留源复验**。已筛出 163 篇、99 题，涵盖 Fable、GLM Full、Flash 和 Kimi。型号由发布者标注。两种冻结选择策略的真实底座逐条轨迹待评分。 [来源审计](https://www.kaggle.com/code/zhuating/ntl-focal-source-audit/versions/2)

已结题方案和停止依据见 [结题与停止原因](retired.md)。
