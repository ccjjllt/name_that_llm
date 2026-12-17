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
- **零泄漏 ModernBERT-large 双向编码器（395M，基于 12 月总语料 v2 36k 均衡 Stage-1 + 官方 5 折 Stage-2）**：
  - 单模 5 折 OOF **BA = 0.4842，NLL = 1.3883**（其中 `gemini-3.7-flash` 召回 `0.307`，为早期公开 `q14_seth` 的 3 倍）；
  - 并入 6 个公开阅读器单温度单纯形后获权重 `alpha = 0.243`（次高，仅次于 27B `q38r4` 的 `0.359`），Stage-A NLL 从 `0.8457` 大幅降至 **`0.8221`（`-0.0236` nats）**；
  - 叠加 PB115 INT4 2 列偏移后 **BA 升至 `0.7321`（`+0.0015`），NLL 降至 `0.7305`（`-0.0220` nats）**；
  - 再叠加 `cols4` 18 类轨迹 CNN（`G+B` 2 参数 `beta=[0.318, 0.258, 0.0]`）后达到 **BA = 0.7358（`dBA = +0.0037`，`P>0 = 0.915`），NLL = 0.7179**。
- **零泄漏 DeBERTa-v3-large 异构编码器（435M，基于 12 月总语料 v2 36k 均衡 Stage-1 + 官方 5 折 Stage-2）**：
  - 单模 5 折 OOF **BA = 0.4179，NLL = 1.5173**（虽弱于 ModernBERT-large，但在 `claude-fable-5 = 0.329`、`claude-opus-4-6 = 0.740`、`gemini-3.1-pro = 0.747`、`gpt-6-astra = 0.700` 上具互补性）；
  - 与 ModernBERT-large 及 6 个公开解码器共同进入单温度单纯形后获权重 **`alpha = 0.111`**（两类编码器合计占 27.7%），Stage-A 提升至 **BA = 0.6865（`dBA = +0.0022`，`P>0 = 0.835`，净改判 `+20/-14`），NLL = 0.8206**；
  - 叠加 PB115 INT4 2 列偏移升至 **BA = 0.7332，NLL = 0.7282**；再叠加 `cols4` 18 类轨迹 CNN（`G+B` `beta=[0.318, 0.239, 0.0]`）达到 **BA = 0.7369（较无编码器基线 `0.7343` 净增 `+0.0026`，`dBA = +0.0037, P>0 = 0.922`），NLL = 0.7162（`-0.0177` nats）**（尚未计入 Run6A 27B、Kimi-K3 INT3、ATLAS 与主力 12B/14B/27B/8B-CLM 模型）。
- **零泄漏 12 月总语料 v3（478,640 篇）**：在 v2 基础上匹配 216,085 篇 `host_propensity_score` 调整样本权重，新增 584 篇严格去重 `gemini-3.7/3.8-flash` 与宿主代理面板（同时滤除 31 篇与官方训练集余弦相似偏高样本，确认 `claude-fable-5` 无中性系统提示污染源），产出 host 倾向加权 18 万均衡子集（`178,985` 条）、同题面板（`407,590` 条 / `39,205` 题）及三大家族语料（Gemini `86k`、Claude `152k`、GPT `163k`）。
- **零官方训练曝光 Multi-View Stylo-TFIDF v3（478.6k 外部语料，无硬性排版否决）**：
  - 融合 `char(2-5)` + `char_wb(3-6)` + 区分大小写 `word(1-3)`（2,097,152 哈希维）与 85 维连续文体/功能词特征，经 3 轮类别均衡平均 SGD（`log_loss` + `modified_huber`），在官方 2,699 篇上达成零训练曝光 OOS **BA = 0.5409（5 折温度校准 BA = 0.5387，NLL = 1.3398）**，显著优于历史 n-gram（`0.5016`）、ModernBERT-large（`0.4842`）与 DeBERTa-v3-large（`0.4179`），`claude-fable-5 = 0.4228`、`gemini-3.7-flash = 0.4333`、`claude-opus-4-6 = 0.8400`、`gemini-3.1-pro = 0.7667`；
  - 并入 Stage-A 单温度单纯形（6 公开 Stage-1 + 双编码器）后获**全场最高权重 `alpha = 0.230`**，Stage-A 由 `0.6753 (NLL 0.8648)` 跃升至 **`0.6969 (+0.0216, NLL 0.8341, -0.0307 nats)`**；叠加 Fisher 正交 1-DOF Stage-2 残差（`q38r4 S2-S1`）与 `cols4` 18 类轨迹 CNN 后，Stage-C 由 `0.7331 (NLL 0.7390)` 跃升至 **`0.7424 (+0.0093, NLL 0.7158, -0.0232 nats)`**（尚未叠加 PB115、Kimi INT3、ATLAS、重型新解码器与软碰撞 DP）。
- **零泄漏 Qwen3-4B-Base Set-Group 双向同题阅读器（27k 均衡 Stage-1 + 同题 panels Stage-1.5）**：
  - Stage-1 单篇 `val_ba_ema = 0.4898`；Stage-1.5 零官方训练曝光 OOS **BA = 0.4576（单篇）/ 0.4554（组）**，在最难类别上表现突出：**`claude-fable-5 = 0.5772`**、**`gemini-3.7-flash = 0.5133`**、`claude-opus-4-6 = 0.8600`、`claude-opus-5 = 0.8000`、`gpt-6-astra = 0.7400`（仅弱于已由 GLM 似然解决的两类 GLM，与底座高度互补）。
- **冻结 OOS 单纯形 + Fisher 正交 1-DOF Stage-2 残差**：为彻底避免 Stage-2 5 折 CV 乐观度挤占零曝光 Stage-1/1.5 权重，固定 Stage-A 单纯形后将 Stage-2 与 Stage-1 的中心化差分在 Fisher 度量 $V_i=\operatorname{diag}(p_i)-p_ip_i^\top$ 下正交投影，仅拟合 1 个有界标量 $\beta\in[0,1]$。在 `q38r4 (S2-S1)` 实测中，仅凭 1 自由度将 Stage-A 由 `0.6753 (NLL 0.8648)` 提升至 **`0.6953 (+0.0200, NLL 0.8088, -0.0561 nats)`**，5 折 $\beta\in[0.665, 0.720]$ 高度稳定。
- **先验偏移不变软碰撞同题 DP 与 40/60 私榜压测**：将精确单射 DP 推广为每次作者重复乘以软排斥因子 $\rho\in(0,1]$（$O(Ck2^k)$ 精确边际与生成函数行级先验 $\pi_c(b,\rho)$，4×6 穷举校验误差 $\le 4.4\times 10^{-16}$），全测试集一次联合 Empirical-Bayes EM 估计未知测试先验后按 BA 最优规则 $\arg\max_c(q_{ic}/\hat\pi_c)$ 解码。在真实 2,699 篇 OOF（`0.7331` 基座）上构造 20 组 40/60 独立 `Dirichlet(α=2)` 倾斜先验 + 残缺组（$k\in[3,11]$）+ 2% 聚类合并噪声压测：
  - Plain Argmax：`0.7339`；
  - 均匀 Sinkhorn（公榜过拟合陷阱）：`0.7213`（**`-0.0125`**，5 分位 `-0.0341`，仅 `2/20` 胜）；
  - 软碰撞 DP + 全局联合 EM（`ρ=0.01, κ=400`）：**`0.7712`（`+0.0374`，`20/20` 全胜，5 分位最差仍 `+0.0203`）**；50% 保守混合亦达 `0.7607 (+0.0269, 20/20)`。
- **同族可回收误差分解（$E_{\text{sibling}}$）**：在 `0.7331` OOF 的 720 条错误中，**58.6%（422 条，最大可回收 BA `+0.1564`）集中在三大封闭家族内部混淆**：`gemini` 176（`3.7↔3.8/3.6` 占 114）、`gpt` 156（`5.6 luna/sol/terra/5.5`）、`claude` 81（另有 `claude-fable-5→glm` 62 条）。该分布直接指明后续重型冲刺优先级：Google 异构分词骨干（`Gemma-4-12B`）、64 层 `Qwen3.8-27B`、三大家族条件语言模型（`Family CLM` + 逐 token 对比与累计前缀 Bayes Factor 轨迹 1D-CNN）以及 `ATLAS 8B+14B` 融合。
- **12 月 16 日全链路统一严格 5 折 OOF 实测与关键发现（零规则过拟合）**：
  - **Exact-IDF TF-IDF v4 与 BGE-M3（568M XLM-R 250k SentencePiece）**：`tfidf_v4`（108k v3 均衡语料，24 万精确 `sublinear_tf` 词表 + LinearSVC/SGD）零曝光 OOS **BA = 0.5116（NLL 1.4490）**；`bge-m3` 零曝光 Stage-1 OOS **BA = 0.4305**、5 折 Stage-2 **BA = 0.4534（NLL 1.4687）**。将 2 个零曝光词法模型（`stylo_v3`、`tfidf_v4`，合计权重 `26.4%`）与 3 个正交双向编码器（`ModernBERT-L`、`DeBERTa-v3-L`、`BGE-M3`，合计权重 `19.9%`）并入 6 公开 Stage-1 单纯形，Stage-A 由 **`0.6705 (NLL 0.9156)` 跃升至 `0.7017 (+0.0312, NLL 0.8279, -0.0877 nats)`**；同时发现 `q25_v5e2` 权重仅 `0.0016`，`Qwen3-4B` Stage-1.5 在完整组合上无进一步 NLL 增益，二者均可裁剪。
  - **非线性表层文体 GBDT 证伪**：基于 45k 均衡 v3 语料与 161 维连续文体/话语/字节熵/zlib 压缩率特征训练的零曝光 LightGBM 仅达 OOS `BA = 0.3164 (NLL 1.9444)`，并入完整 Stage-A 单纯形获权重 **`0.0000`**，确认词法/表层文体与小编码器分支已饱和。
  - **多模型联合 Fisher 正交 Stage-2 残差（$\Gamma = B^\dagger J$）**：推广单模型投影为矩阵伪逆联合投影并约束 $\beta\ge 0, \mathbf{1}^\top\beta\le 1$；在 `K=1 (q38r4)` 实测 5 折 $\beta\in[0.3142, 0.3205]$ 极稳定，Stage-3c 达 **`BA = 0.7061 (NLL 0.7778)`**；继续叠加 PB115（`0.7510 / 0.6901`）及 `cols4 cnn3 + cnn18 (beta_W=0)` 后达 **`BA = 0.7535 (NLL 0.6787)`**。
  - **ATLAS 8B 全量 2,699 行 OOF 与族内路由审计**：单模族内 BA 为 Claude `0.7502`、GPT `0.6413`、Gemini 仅 `0.5500`；若误对 Gemini 启用 `atl8` 会拖累 Gemini `-0.0267`，而严格匹配测试路由仅对 GPT+Claude 启用（3-DOF 族内质量守恒联合融合框架下 `b=0.2496`，5 折稳定）后，严格 5 折 OOF 跃升至 **`BA = 0.7613 (+0.0078, NLL 0.6662, -0.0125 nats)`**（仍未含 Kimi INT3+probe、`atl14`、3 家族 8B CLM、`Gemma-4-12B`、`Qwen3-14B Group`、`Qwen3.8-27B` 与 Soft-DP）。
  - **45 场景 60% 私榜 Soft-DP 苛刻压测（基于 `0.7535` 真实 OOF）**：每场景 15 个独立 `Dirichlet(α=2)` 倾斜先验世界：
    - `CLEAN`（`k=3..11` 残缺面板）：`ρ=0.05, κ=400, ρ_d=1.0` 得 **`0.7624 vs 0.7491 (+0.0132, p05=+0.0045, 14/1)`**；
    - `HARSH`（10% 簇合并 + 15% 簇内同作者重复 + 残缺面板）：`ρ=0.05, κ=400, ρ_d=1.0` 得 **`0.7684 vs 0.7548 (+0.0137, p05=+0.0048, 最差单世界 +0.0041, 15/0 全胜)`**；
    - `SINGLETONS`（100% 单篇无分组最坏情形）：全部配置均为 **`+0.0000 (0/0 零退化)`**，验证了先验偏移与聚类彻底失效下的安全性。
  - **针对 `gemini-3.7-flash ↔ gemini-3.8-flash` 90 例主误差的零官方自由度 8B Gemini CLM + Codex 轨迹 1D-CNN 实测**：在外部 v3 Gemini 语料上按同 `prompt_id` 真实配对（全局打乱 batch 交错全 4 类）构造长度缩放边界 $g(x)=\sqrt{L_x}(\ell_{3.7}-\ell_{3.8})$，以平衡二元似然 $0.05 B$ 与同题条件排序 $0.05 R$ 替换原未缩放 swap 项（不新增任何官方训练集自由度）。仅 600 步（1/3 epoch）零暴露模型 + 21 通道（含 Token-Contrast 与累计前缀 Bayes Factor）5 折轨迹 1D-CNN 通过 Codex 3-DOF 族内质量守恒联合融合（5 折稳定权重 `b_A=0.250, b_L=0.084, b_C=0.054`），将严格 5 折 OOF 由 `0.7613 (NLL 0.6662)` 进一步推升至 **`BA = 0.7643 (+0.0030) / NLL = 0.6646`**，其中 **Gemini 族 BA 净增 `+1.34 pp`（`0.7183 → 0.7317`）**、**`gemini-3.7-flash` 召回跃升 `+6.0 pp`（`0.4600 → 0.5200`）**。
  - **Stage-A 零曝光纯度净化与多模型正交残差（`0.7665`）及大语料 4B GPT 类标记 LM 融合（新最高严格 OOF `0.7713`）**：社区 12 月 15 日实证指出，将含官方训练集 Stage-2 曝光的较弱微调模型直接混入底座会推高本地 OOF 却在公榜退步；对照消融将 `ModernBERT-S2` 与 `DeBERTa-S2` 移出 Stage-A，仅保留严格零训练曝光模型（5 公开 Stage-1 + `stylo_v3` + `tfidf_v4` + `BGE-M3 S1-OOS`，权重 `0.0804`），并将 `q38r4 (S2-S1)` 与 `BGE-M3 (S2-S1)` 共同送入 Fisher 范数缩放的多模型正交 Stage-3c 残差（`B_cond=29.76, H_R_cond=5.82, H_R_erank=1.334`，5 折系数高度稳定）：Stage-3c 升至 **`0.7113 (+0.0052)`**，Stage-4c（`+PB115 + cols4 CNN`）升至 **`0.7565 (+0.0041)`**，Stage-6a（`+ATLAS-8B GPT+Claude`）达 **`0.7650 (NLL 0.6664)`**，Stage-6b（`+clm_gemini + Traj-CNN` 3-DOF）达 **`0.7665 (NLL = 0.6647)`**（GPT `0.7707`、Claude `0.7994`、Gemini `0.7233`）。
  - **公开大语料 4B GPT 类标记 LM（`sanpier/ntl-classlm-gpt4`）全量 OOF 与 54 维逐 Token 对比特征发现**：在官方 2,699 篇上零曝光复现全量得分，其在 4 个最难 GPT 同族类（`gpt-5.5 / luna / sol / terra`）单模 4 类 BA 达 **`0.7083`（全文）/ `0.7100`（前 288 token）**（`gpt-5.5 = 0.8133, luna = 0.7667, sol = 0.6000, terra = 0.6533`）。通过 **1-DOF GPT4 子族质量守恒融合**（`topk=2, b=0.2693`，严格保持 `P(GPT)` 与 `P(gpt-6-astra)` 不变）叠加至 Stage-6b 后，严格 5 折纯 OOS OOF 跃升至 **`BA = 0.7713 (+0.0048) / NLL = 0.6613 (-0.0034)`**，GPT 5 类 BA 由 `0.7707 → 0.7853 (+1.46 pp)`，全部 4 个子型号齐升（`gpt-5.5 +4.00 pp`、`terra +2.00 pp`、`luna +0.67 pp`、`sol +0.67 pp`，`astra` 零回退）。尤为关键的是，同一模型仅用原始均长似然 $\sqrt{L}\cdot\bar\ell$ 仅带来 `+0.0004 BA`，而 54 维逐 token 差值分位数 + 区间均值 + 两两学生化 $t$ 统计量头带来 **`+0.0048 BA`（12 倍增益）**；同期小样本 2,400 篇 8B `clm_gpt`（单模 5 类 `0.5227`、`sol↔terra 0.6667`）在强 `ATLAS-8B` 之上几乎无额外权重（`b_L=0.0000, b_C=0.0196`），而公开 18 类 4B ATLAS（单模 `0.4271`）作为第 4 专家可将 NLL 降至 `0.6618`。
  - **零官方曝光 70 维学生化 $t$ 读出头（`tagdiff_head`）与 `8B clm_gemini v2` 验证（最佳严格 NLL `0.6604`）**：将 `8B clm_gemini` 续训至 6,000 篇并导出 4,000 篇严格按题隔离的外部 Gemini 轨迹（屏蔽 1,505 个训练题 / 15,607 条重叠样本），仅在该外部轨迹上拟合 70 维逐 token 差值分位数 + 高熵学生化 $t$ 均衡 L2 逻辑回归头（`best_C=0.03`，零官方训练曝光）：该无曝光线性头在官方 2,699 篇上的零样本 4 类 Gemini BA 达 **`0.6100`（`NLL = 0.8787`）**，大幅超越同模型原始均长似然（`0.5483`，`+6.17 pp`）、外部 4,000 篇预训练 21 通道轨迹 CNN（零样本 `0.5567` / AUC `0.8463` / NLL `0.9659`）与 `ATLAS-8B` Gemini（`0.5500`）。仅凭 **2-DOF 零官方曝光融合**（`ATLAS-8B` + `tagdiff_head` `b=[0.2484, 0.2014]`）加 `sanpier` 即达 **`BA = 0.7713 / NLL = 0.6604`（新最低严格 5 折 NLL，较 v1 再降 `-0.0009` nats 且彻底消除 Gemini 轨迹 Stage-2 过拟合风险）**。当前已进入重型异构大底座阶段，在 24 GiB Ada BF16 算力上依次推进 `ATLAS-14B`、`Gemma-4-12B`（48 层 262k Google 异构词表）、`Qwen3-14B Causal Group v2` 与 64 层 `Qwen3.8-27B`。
  - **残缺小簇（`k=1..2`）软碰撞 DP 审计与结构防线**：统计审计发现，在 `60% k=1 + 40% k=2` 且含 `15%` 跨题同作者误聚的苛刻设定下，对 `k=2` 启用 $\rho=0.05$ 排斥会致私榜 BA 退步（成对误聚盈亏平衡点仅 `~3.8%`），且混合面板下 EM 先验可能轻微扰动单篇输出；已在算法中强制 `k=1` 单篇严格恒等、默认设 `min_group_size=3` 跳过 `k=2` 强排斥、解耦 GPU 组阅读器 `<=4` 切块与 Soft-DP 未切块聚类，并新增 1-DOF 保持作者多重集的条件交换校验器，同时修复 NextGen 阅读器放回采样与双重乘权缺陷并隔离 `causal_group` 单篇前向。
- **12 月 17 日 `Gemma-4-12B` 零暴露首测、Stage-1 优化根因审计与 Kimi Top-k 路由发现**：
  - **首个非 Qwen 12B 异构骨干（`Gemma-4-12B`，48 层 262k Google 词表）36k 试训零暴露 OOS**：36k 均衡 Stage-1（1 epoch、`lr=5e-5`）单篇零暴露 OOS `BA = 0.4194`（无 Dropout 复评 `0.4183`，NLL `1.6325`），叠加 180 步 `set_group` Stage-1.5 达 `group_ba = 0.4227`（`single_ba = 0.4135`，其中 `gemini-3.7-flash` 达 `0.5933` 远超 `q14_seth` 的 `0.100`，`claude-opus-5 = 0.6867`、`gpt-6-astra = 0.7467`）。中心化对数几率与 Qwen3 骨干相关度仅 **`0.492`**（远低于 Qwen3 内部 `0.870`）；即便处于严重欠训练状态，并入 Stage-A 仍获 **`8.8%` 权重**，使全链路 Stage-3c 升至 `0.7120 (NLL 0.7769)`，全链路终态 Stage-6s NLL 降 `-0.0016`（`+s15_s+3b` 使 Claude 族召回净增 `+0.0094`，Stage-6s BA 净增 `+0.0026`）。
  - **`0.42 vs 0.65` Stage-1 差距的五项根因审计（v27 修复）**：语料核查证实 `d1_v3_balanced_180k` 分布健康（各作者来源集中度 `HHI = 0.069–0.158`、`ESS = 68%–83%`，`Gemma-4-12B` 36k 在 `glm-5.3 / gemini-3.7 / gpt-5.6-terra` 上的一对多 AUC 已达 `0.862–0.936`）。单模召回偏低由五项可修复因素导致：(1) 优化距离较 `q14_seth`（`235k×2 ep, lr=1e-4`）小约 26 倍；(2) 单句评测与 EMA 验证未关闭 Dropout；(3) 全局按长分桶与批内归一化 CE 破坏长度权重（`budget=2048/4096` 下长文本实际获得短文本 `3.82×`/`2.01×` 梯度权）；(4) 缺失 `[BOS]`/`[EOS]` 边界并丢弃首词元，且官方训练集 `99.18%` 样本末 token 相同导致 last-pool 退化；(5) 过早 6 层标量混叠与无非线性双线性层头，以及 `panels_v3`（4.3 倍类别不平衡）下未冻结骨干的 Stage-1.5 引起先验漂移。以上已全部升级为 v27（固定有效批大小 `B_eff=16`、`[BOS]`/`[EOS]` 正文池化、逐层 `pool-then-LayerNorm` 独立分类头、冻结骨干 + 均衡锚点 Stage-1.5、`keep_layers=36/32`）。
  - **开放权模型与闭源族 Top-k 路由覆盖审计**：在严格 5 折 Stage-3c 基座上，`glm-any` 在 `top3` 覆盖 `98.3%`（`top4` 达 `99.0%`），而 **`kimi-k3` 在 `top3` 仅覆盖 `80.0%`（遗漏 20% 真 Kimi 样本），放宽至 `top4` 跃升至 `92.7%`（净召回 `+12.7 pp` 真 Kimi 样本）**；且将 Kimi 候选按概率排序并封顶于单轮 136k token（严控于双卡单遍 140k 预算内）即可零额外磁盘遍历实现覆盖跃升。三大封闭家族在 Stage-4c 基座上 `top2` 覆盖率均达 `98.5%–99.7%`（Claude `98.5%`、GPT4 `98.8%`、Gemini `99.7%`）。
  - **纯生成式 4B Claude 家族 CLM（10.2k）+ 95 维零官方曝光均衡 NLL `tagdiff_head` 突破（零新增自由度，`+0.0026 BA / -0.0014 NLL`）**：采用与 `sanpier/ntl-classlm-gpt4` 同级的 `Qwen3-4B-Base` 纯生成式类标记 LM（关闭冗余负样本与成对 swap），在 10,200 篇均衡 Claude 5 类外部语料上训练，并在 4,000 篇严格按题隔离的外部轨迹（屏蔽 1,858 个训练题、排除 12,491 条重叠样本）上拟合 95 维零曝光均衡 NLL 逻辑回归头（`best_C=0.03`）：
    - 在官方 2,699 篇 Claude 子集（749 篇）上零样本 5 类 BA 达 **`0.7421`（原始 $\sqrt{L}\bar\ell$）/ `0.7368`（95 维 `tagdiff_head`，`NLL = 0.6792`，高于外部 OOF `0.7262` 呈现零过拟合）**，其中最难子型号 **`claude-opus-4-8` 达 `0.7400`（超越 `ATLAS-8B` 的 `0.6533` 达 `+8.67 pp`）**、**`claude-opus-4-6` 达 `0.8800`（超 `ATLAS-8B` `+4.00 pp`）**；
    - 零新增参数并入既有共享 2-DOF 联合 `tagdiff` 通道（`b=[0.2162, 0.1869]`，`LL_tot` 残差权重自动收缩为 `0.0000` 证实 95 维 `tagdiff_head` 完全吸收原始似然信息）后，在统一严格 5 折纯 OOS 评测口径下将终态成绩由 `BA = 0.7680 / NLL = 0.6531` 推升至 **`BA = 0.7706 (+0.0026) / NLL = 0.6517 (-0.0014 nats)`**（Claude 族升至 `0.7927`，`opus-4-8` 由 `0.7933 → 0.8067`，`opus-4-6` 达 `0.9200`；Gemini 共享正则同步升至 `0.7300`）。
  - **零官方曝光 `tagdiff_head v2`、纯生成式 4B Gemini v3（16k）与严格 OOF/推理一致性修复（新全链路严格 5 折纯 OOS 记录 `BA = 0.7724 / NLL = 0.6544`）**：
    - 统一全链路 OOF 与推理路径（Stage-4c 两侧严格对齐 `CNN3:G → CNN18:B`、Stage-5b 候选路由统一基于 pre-ATLAS `joint_base`、Stage-7 Soft-DP 异常退回单篇 unary 严禁回退硬单射 DP），并将 `soft_exact_marginals` 升级为 A-form 序贯递推 + 多线程 CPU + FP64 CUDA 批处理（`k=18` 在 T4 上单簇 `705.3 ms → 72.5 ms`，加速 **`9.7×`**，`max |Δq| = 1.33e-15`，真实文本盲聚类 `min_group_size=3` 在全量 2,699 篇上仅耗时 `9.0s` 且 `+0.0100 BA`、`k>=3` 簇重复作者 `0/301`，50% 残缺面板 `+0.0030`、25% 稀疏面板 `+0.0000`）。
    - **`tagdiff_head v2`（零官方曝光、零额外算力）**：将外部按题 CV 正则网格从触底的 `0.03` 扩至 `{0.001..1.0}`，新增 Newey-West HAC 自相关 + 外部方差收缩学生化 $t^*$、双侧极端惊讶分位均值（`q∈{0.05,0.10}`）及连续长度交互项（`log(L/L0)`），并支持双异构骨干文档级联合零曝光拟合。在 10.2k `Claude 4B` 上零样本 5 类 BA 由 `0.7368 → 0.7489 (+1.20 pp)`、均衡 NLL 由 `0.6792 → 0.6664 (-0.0128 nats)`（短文 `Q1 +1.15 pp`、`Q2 +2.06 pp`、`Q3 +1.19 pp`），将一致口径下的终态推至 `BA = 0.7710 / NLL = 0.6559`（Claude 族 `0.7994`）。
    - **纯生成式 4B Gemini CLM v3（16,000 篇 + 5,000 篇按题隔离外部轨迹 + `tagdiff_head v2`）**：单模 4 类零样本 NLL 达 `0.8810`（`v1 0.8946 → v2 0.8810`，`best_C=0.01, nu=64, len_scale=0.5`）；零新增自由度替换 `8B v2` 后，严格 5 折纯 OOS 全链路（未含 Kimi INT3 `top4` 与 Soft-DP）跃升至 **`BA = 0.7724 (+0.0014) / NLL = 0.6544 (-0.0015 nats)`**（`b=[0.1933, 0.2162]`，`tagdiff` 共享权重已超 `ATLAS-8B`，Gemini 族升至 `0.7333`）；且与 `8B v2`（`corr = 0.793`）50/50 融合可在单模 Gemini 达 `0.6383 / NLL 0.8110`（终态 NLL `0.6538`），证实跨规模/跨词表多骨干联合 CLM 潜力巨大。
    - **18 万 × 2 轮 BF16 零曝光 `ModernBERT-large v2` 突破（严格 5 折纯 OOS `BA = 0.7739 / NLL = 0.6474`）**：在 `d1_v3_balanced_180k`（178,985 篇 × 2 轮，`max_len=512`，EMA）上训练的零官方曝光双向编码器单模达 **`BA = 0.5935 / NLL = 1.1094`**（超越此前 36k 版本 `+10.93 pp`，并优于社区 235k×2 外部版本 `0.5898 / 1.1513`；其中 `claude-fable-5 = 0.5101`、`gemini-3.7-flash = 0.4200`、`claude-opus-5 = 0.8000`），配套 5 折 Stage-2 EMA 达 `0.6098`。将 `stage1_best` 并入 Stage-A（获 `alpha = 0.1700`）并将 `MB-v2 (S2-S1)` 作为第 3 路 Fisher 正交残差并入 Stage-3c（`beta = [0.2711, 0.0881, 0.0952]`）后，全链路严格 5 折纯 OOS 跃升至：Stage-A `0.7009 (+0.0037) / NLL 0.8289 (-0.0122)`、Stage-3c `0.7146 / NLL 0.7688 (-0.0092)`、Stage-4c `0.7576 / NLL 0.6713 (-0.0074)`、终态 Stage-6s `BA = 0.7739 (+0.0015) / NLL = 0.6474 (-0.0070 nats)`（首次跌破 `0.6500`，且短中段全面大涨：`Q1 0.6214→0.6376 (+1.62 pp)`、`Q2 0.7398→0.7546 (+1.48 pp)`、`Q3 0.8157→0.8314 (+1.57 pp)`）。
    - **`ATLAS-14B` 全量 2,699 行 OOF 与 `[a8_gc, a14_gc]` 零新增自由度突破（全新严格 5 折纯 OOS 记录 `BA = 0.7761 / NLL = 0.6425`）**：
      - 单模族内表现：`ATLAS-14B` 在 Claude `0.7568`（`atl8 0.7502`）、GPT `0.6467`（`atl8 0.6413`）、Gemini `0.6000`（`atl8 0.5500`）全面领先；且 `atl8` 与 `atl14` 中心化对数几率相关度仅 `0.8035–0.8821`，二者 50/50 均分单模即跃升至 Claude **`0.7822 (+3.20 pp, NLL 0.6111)`**、GPT **`0.7067 (+6.54 pp, NLL 0.8034)`**、Gemini `0.6117 (NLL 0.9979)`。
      - 严格 5 折联合融合消融揭示关键路由陷阱：即使 `ATLAS-14B` Gemini 提升至 `0.6000`，在 2-DOF 共享 `atlas` 通道中将其作用于 Gemini（`[a8_gc, a14_all]`）仍会因 Gemini 弱专家拖累使全链路退步至 `BA = 0.7702`（Gemini 族跌 `-2.34 pp` 至 `0.7083`，短文 `Q1` 跌 `-1.22 pp`）；严格将 `ATLAS-14B` 限定于 GPT+Claude（`[a8_gc, a14_gc]`，零新增自由度，`b = [0.251, 0.181]`）后，全链路严格 5 折纯 OOS（叠加 `pub_mb` 零曝光外部编码器、未含 Kimi INT3 `top4`、双异构架构 Gemini CLM 与 Soft-DP）跃升至 **`BA = 0.7761 (+0.0014 对比 a8_gc, +0.0059 对比 a14_all) / NLL = 0.6419 (-0.0014 nats)`**，同时避免对 Gemini 评分显著缩短提交阶段推理耗时。
    - **40k 纯生成式 `Qwen3-4B` Gemini v4（新严格 5 折纯 OOS 记录 `BA = 0.7765 / NLL = 0.6381`）与剩余主误差分解**：
      - 将纯生成式 `Qwen3-4B` Gemini CLM 扩至 40,000 篇 × 2 轮（每类 10,000 篇，与固定 5,000 篇外部留出集及官方训练集零题重合），并保持 FP16 推理口径与零官方曝光 `tagdiff_head v2`：单模 4 类零样本 NLL 由 `v3` 的 `0.8810` 大幅降至 **`0.8008 (-0.0802 nats)`**、零样本 BA 由 `0.5750` 跃升至 **`0.6167 (+4.17 pp)`**（原始均长似然 `0.6233`），单模即超越此前的 `8B+4B` 集成（`0.8110`）。
      - 零新增参数替换 `gem_v3` 后，全链路严格 5 折纯 OOS 达 **`BA = 0.7765 / NLL = 0.6381 (-0.0038 nats，2,000 次按题自助法 P(NLL<0) = 0.993)`**，Gemini 族内 NLL 由 `0.6120` 降至 **`0.5940 (-0.0180 nats)`**、`tagdiff` 共享权重升至 `0.4668`、`Q3/Q4` 升至 `0.8241 / 0.8727`；同时 `v3+v4` 等权平均可进一步推至 `BA = 0.7791 (+0.0026, P(BA>0) = 0.930)`，印证异构架构 `Gemma-4-E4B` 联合读出的高收益预期。
      - 同基座消融确认剔除 `q14_gfl` 在严格 5 折口径下保持 `BA = 0.7758 / NLL = 0.6377`（`P(NLL<0) = 0.787`），为引入更强异构大模型提供零损失的算力裁切空间。剩余 603 条误差中，前四大可攻克簇为：`gemini-3.7 ↔ 3.8-flash`（89 条）、`gpt-5.6-sol ↔ terra/luna`（57 条）、`claude-fable-5 ↔ glm-5.3/flash`（30+ 条）及 `kimi-k3 ↔ gpt-5.5/fable`（39 条，尚未计入 Kimi INT3 `top4`）。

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
