# 01. 技术架构与核心设计决策

本文档明确 Tumbleweed-X 的底层架构选型，重点说明如何在 **Qwen4-35B-A3B** 上规避架构深坑，以个人可承受的显存与算力实现 **DNA + AA（蛋白）+ 小分子** 原生多模态感知与深度生物推理。

---

## 1. 底座与三大参考基准对标

| 维度 | HuggingFace Carbon-X | Alibaba Qwen4-35B-A3B（本项目底座） | NVIDIA BioReason / BioReason-Pro 2 |
| :--- | :--- | :--- | :--- |
| **模型规格** | Qwen3-14B（14.8B Dense，40 层） | ~35B Core MoE（**~3B 激活**）+ **20.5B Engram** + 2B MTP + 0.45B 视觉塔（总计 ~57B，BF16 ~114GB，FP8 ~60GB） | BioReason（Evo 2/NT + Qwen）；Pro 2（ESM3 + GO-GPT + Qwen3.5-9B） |
| **注意力与上下文** | 标准 Attention，40,960 tokens（~245 kb DNA） | 40 层 = 10 × [3×Gated DeltaNet + 1×Qwen Sparse Attention]，原生 **1M tokens（~6 Mb DNA）** | 继承 Qwen 主干 + 外部生物编码器 |
| **生物模态方案** | 词表扩充（+5,515 DNA token：4,096 6-mer + 1,364 1~5-mer 尾词 + 边界符） | 248,320 `tiktoken` 连续词表；Layer 2 含 N-gram 哈希条件记忆表 | 冻结生物编码器 + 可学习 Projector 感知头 |
| **推理与后训练** | 10B Warmup → 302B Mid-Training → 200k SFT → Async-GRPO（禁用 Thinking） | 官方开源为后训练版 `Qwen/Qwen4-35B-A3B` 及 `-FP8`（无独立纯净 `-Base`） | 272k 机理 CoT 蒸馏 SFT + SkyRL GRPO（可验证指标 + LLM-Judge 机理打分） |

### 为什么选 Qwen4-35B-A3B 做底座？
1. **1M 混合线性上下文**：30 层 Gated DeltaNet 线性状态 + 10 层稀疏注意力的原生 1M 上下文，使长基因组区域（TAD、远程增强子-启动子互作、完整原核基因组）和长多组学上下文的推理显存近似线性增长。
2. **极低推理/采样成本**：每次前向仅激活 ~3B 参数，在 GRPO 大批量 Rollout 采样和最终本地部署时吞吐远超 14B Dense。
3. **原生视觉塔免费复用**：自带 0.45B Qwen-VL 视觉编码器，保留少量图文回放即可原生读懂生物文献图表、电泳图与结构示意图。

---

## 2. Qwen4 改造的五大必避“深坑”

| 风险点 | 根因说明 | 本项目架构对策 |
| :--- | :--- | :--- |
| **深坑 1：20.5B 文本 Engram 与词表扩充越界冲突** | Layer 2 的 Engram 依赖 `engram_compressed_vocab_size` 与多头乘-异或哈希；直接扩充 `vocab_size > 248320` 会导致训练与 vLLM/SGLang 推理索引越界（OOB）崩溃。 | **100% 冻结文本 Engram 并 CPU Offload**；对 `token_id >= 248320` 施加 **Bypass Mask** 跳过文本查表，彻底无损保护原文本记忆。 |
| **深坑 2：无纯净 `-Base` 权重，易引发对齐坍塌** | 开源权重已历经重度后训练/RL，若直接灌入纯生物预训练语料，极易破坏指令遵循与通用思维链能力。 | **冻结全部 256 个路由专家**，仅训练轻量化增量模块 + Attention/Shared-Expert LoRA，并在对齐和 SFT 中维持 ≥ 25% 通用/思维链回放。 |
| **深坑 3：6-mer 固定切分的 Indel 移码盲区** | 单碱基插入/缺失（1 bp Indel）会导致后续全部 6-mer 边界错位，纯词表方案在非 SNV 变异上表现弱。 | 采用**双通道架构**：训练期对 6-mer 引入 0–5 bp 随机相位偏移增强；同时通过**单碱基精度 DNA 编码器感知头（NT-v2 / Evo 2）**提供抗移码连续表征。 |
| **深坑 4：57B 权重显存墙与 256 专家路由坍塌** | 全参 35B 训练静态显存需 ~600 GB（单机 8×80GB OOM），且生物语料易导致 MoE 路由挤爆少数专家。 | 文本 Engram 放主机 RAM（0 GPU 显存）+ 256 路由专家冻结（FP8/BF16 加载），全部可训参数压缩至 **~0.8B–1.2B**，**单张 80GB/141GB 卡即可跑通原型**。 |
| **深坑 5：`tiktoken` 连续 ID 约束与 2B MTP 维护** | `tokenization_qwen4.py` 在推理引擎与 XGrammar 中强校验 `token_ids == list(range(n_words))`；2B MTP 在训练阶段占显存。 | 扩展词表严格连续追加并 pad 到 128 倍数（如 `253,952` 或 `254,976`）；训练期暂剥离 MTP 头，待全部阶段完成后可选轻量蒸馏恢复。 |

---

## 3. 核心创新设计：独立轻量级 Canonical Bio-Engram

### 3.1 为什么单独新开，绝不混接原文本 Engram？
1. **零哈希污染**：避免生物序列梯度覆写原 1.6 亿行文本短语哈希桶；
2. **显存与算力解耦**：原 20.5B 文本表零显存驻留（CPU RAM 41 GB），新 Bio-Engram 仅 **256M–512M 参数（0.5–1.0 GB BF16）**，可常驻 GPU HBM 并使用更高学习率快速收敛；
3. **领域专属规范化压缩**：支持 DNA 反向互补归一化与多模态隔离；
4. **Zero-Init 门控冷启动**：通过零初始化门控（$\alpha_{\text{init}} = 0$）并联注入 Layer 2 残差流，第 0 步与原版 Qwen4 数学等价，后续可热插拔扩展新生物模态。

### 3.2 容量与哈希设计（适配个人 5B–20B token 预算）
- **切忌做大表**：在 5B–20B tokens 下，超过 2B 参数的稀疏哈希表会严重欠拟合。本项目严格控制在 **2M 桶 × 128 维（~256M 参数）** 或 **4M 桶 × 128 维（~512M 参数）**，保证每个哈希桶在训练期平均被命中数千次以上。
- **按模态加盐隔离（Modality-Salted Multi-Head Hashing）**：
  - **DNA 模态（Canonical 反向互补哈希）**：对连续 2-gram（12 bp）与 3-gram（18 bp）的 6-mer 窗口，先取其与反向互补序列的字典序较小者作为 Canonical Key，再经多头乘-异或哈希查表。**有效空间直接压缩 2×，采样效率翻倍**，瞬间在 Layer 2 捕获 TFBS、剪接位点、Kozak、Poly-A 与双密码子偏好。
  - **AA（蛋白）模态**：双头混合哈希——精确 2/3-mer 氨基酸哈希 + 约化字母表（疏水/极性/正电/负电/芳香族）哈希，兼顾保守序列基序与远源进化相似性。
  - **小分子（SMILES）模态**：2/3/4-gram SMILES 子串哈希，快速激活苯环、杂环、酰胺、羧基等高频官能团表征。
- **局部融合层**：复用 Qwen4 风格 **Signed-Root Gate + 轻量化 1D Dilated Conv（$k=4, d=3$）+ Zero-Init 标量门控**，桥接跨 token 边界的局部 Motif。

---

## 4. 三模态统一机制（打破“模态孤岛”）

仅仅把三个现成编码器接上 Projector 就做单模态 SFT，会导致 DNA、AA、小分子在 LLM 隐空间中互不认识。本项目采用**三层阶梯式统一方案**：

### 第一层：架构与几何接口统一
- **选用的冻结轻量化开源编码器**：
  - **DNA**：`Nucleotide Transformer v2 (500M multi-species)`（首选，极快）或 `Evo 2 (1B-base)`（核心变异子集可用 `Evo 2 7B`）；
  - **AA（蛋白）**：`ESM-C (600M)`（快且强于 ESM-2 3B）或 `ESM3-open (1.4B)`；
  - **小分子**：`Uni-Mol (v1/v2, ~50M–160M)`（天然编码 2D 图拓扑 + 3D 构象）。
- **统一压缩与范数校准**：
  - 各模态编码器后接轻量 **Perceiver Resampler / MLP Projector（每模态 ~20M–35M 参数）**，将变长特征压缩为固定预算软 token（DNA 64–256、AA 64–128、小分子 16–32）并映射至 `hidden_size = 2048`；
  - 出口强制接入 **独立 RMSNorm + 可学习缩放系数**，将各模态特征方差与 L2 范数对齐到 Qwen4 文本 Embedding 分布；
  - 统一文本封装格式（双通道并存，感知头负责深层进化/3D 表征，原生序列走 Bio-Vocab + Bio-Engram 负责精确读写与编辑）：
    ```text
    <bio type="dna"><feat_slot/>...<seq>ATGCG...</seq></bio>
    <bio type="protein"><feat_slot/>...<seq>MKTLL...</seq></bio>
    <bio type="mol"><feat_slot/>...<smiles>COc1cc2...</smiles></bio>
    ```

### 第二层：对齐阶段的“生物学跨模态桥接”（Phase 2 核心）
除单模态到文本的对齐外，利用生物学免费公开数据库构造 **30%–40% 的跨模态桥接数据**，把三个隐空间直接锚定在一起：
1. **中心法则桥（DNA ↔ AA）**：CDS/外显子 DNA + 变异 ↔ 翻译蛋白 AA 序列与结构域；
2. **靶点-配体桥（AA ↔ 小分子）**：蛋白序列/口袋 ↔ 配体 SMILES + 结合亲和力/交互残基；
3. **药理与耐药三模态桥（DNA ↔ AA ↔ 小分子）**：基因点突变 → 蛋白催化口袋改变 → 小分子抑制剂耐药/增敏或代谢差异。

### 第三层：后训练任务与推理范式统一（Phase 3–4）
完成前两层对齐后，**无需给下游任务外挂多个分类头/回归头**，所有单模态与跨模态任务全部统一为 BioReason 生成式接口：
- 输出结构：`<think> 逐步分子机理推理（显式引用碱基位置、密码子/残基、结构域、官能团与通路） </think>` + `<answer> 结论 / 校准数值 / 生成序列或 SMILES </answer>`；
- 连续数值回归（如 $pK_i, \Delta\Delta G$）通过 SFT 分桶+精确值输出 + GRPO 连续误差奖励实现端到端校准。

---

## 5. 可训练参数预算汇总

| 模块 | 参数量 | 状态与存放位置 |
| :--- | :---: | :--- |
| Qwen4 20.5B 文本 Engram | ~20.5B | **冻结**，Host CPU RAM Offload（~41 GB 内存，0 VRAM） |
| Qwen4 35B Core MoE（256 路由专家） | ~34B | **冻结**，BF16（多卡）或 FP8/4-bit（单卡 Colab） |
| Qwen4 Vision Tower | ~0.45B | **冻结**，原生复用 |
| 冻结生物编码器（NT-v2 / ESM-C / Uni-Mol） | ~1.2B 合计 | **冻结**，Phase 1 离线提特征，训练期 0 显存开销 |
| 增量 Bio-Vocab Embedding & LM Head | ~30M | **可训（全精 BF16）** |
| 独立 Multi-Modal Bio-Engram（Layer 2） | ~256M–512M | **可训（全精 BF16）** |
| 3 × 模态 Projector（Perceiver / MLP + RMSNorm） | ~90M | **可训（全精 BF16）** |
| Attention + Shared-Expert LoRA / DoRA（r=32~64） | ~350M–500M | **可训（全精 BF16）** |
| **总可训练参数（含增量 Checkpoint 体积）** | **~0.75B – 1.1B** | **单个 Checkpoint 仅 ~1.5–2.2 GB（极速上传 HF/Volume）** |
