# 02. 分阶段实施路线图（Phase 0 → Phase 4）

本项目采用 **“Colab Compute Credit 完成低成本验证与特征抽取 → Modal H200/B200 爆发完成多卡对齐、SFT 与 GRPO”** 的混合推进策略。每个阶段均设有明确的**退出门禁（Exit Gate）**，确保前一步验证有效后再投入下一阶段算力。

---

## Phase 0：底座改造、单卡闭环与 Bio-Engram A/B 消融验证

> **目标**：用最低成本验证“独立 Canonical Bio-Engram + CPU Offload 文本 Engram”在 Qwen4-35B-A3B 上的工程可行性与真实 PPL 收益。
> **推荐周期**：第 1–2 周 ｜ **主力平台**：Google Colab（消耗 Compute Credit）

### 1. 需要完成的任务
- [ ] **扩展 Tokenizer (`tokenization_qwen4.py`)**：在 `248,320` 后严格连续追加轻量多模态生物词表（DNA 4,096 6-mer + 1,364 1~5-mer 尾词 + `N` 单碱基 + 20 常见氨基酸/特殊符 + 高频 SMILES 子串 + `<bio>`/`</bio>`/`<feat_slot/>`/`<think>`/`</think>`），总量约 +6,656 token，padding 至 **254,976**（128 整数倍），通过 `tiktoken` 连续性单元测试。
- [ ] **实现文本 Engram 冻结卸载与 Bypass 补丁**：将原 20.5B 文本 Engram 表权重剥离并加载到主机内存（CPU RAM），前向对 `token_id >= 248320` 置零跳过；验证纯文本 Prompt 输出与原版 `Qwen4-35B-A3B` 数值一致性（误差 < $10^{-3}$）。
- [ ] **实现独立 Bio-Engram 模块（Layer 2）**：实现 2M 桶 × 128 维（~256M 参数）查表 + DNA Canonical 反向互补哈希 + Signed-Root Gate + Dilated Conv ($k=4, d=3$) + Zero-Init 残差门控。
- [ ] **跑通三组对照 A/B 消融实验（单模态 DNA，每组 0.5B tokens）**：
  - Group A（基线）：仅扩展 DNA 词表 + Attention/Shared-Expert LoRA（无 Bio-Engram）；
  - Group B：Group A + 256M 独立 Bio-Engram（普通 N-gram 哈希）；
  - Group C：Group A + 256M 独立 Bio-Engram（**Canonical 反向互补哈希**）。
- [ ] **学习率快速扫描**：验证 Bio-Engram 高学习率（$5\times10^{-4}\text{–}1\times10^{-3}$）与 LoRA 保守学习率（$5\times10^{-5}\text{–}1\times10^{-4}$）的分层优化器配比。

### 2. 需要的数据
- 约 **1B–2B tokens 精选 DNA 序列子集**（从 `HuggingFaceBio/FineDNA` / OpenGenome2 流式抽样，含人类编码区、调控区与模式生物），其中预留 50M tokens 作为独立验证集（DNA Val PPL + 反向互补一致性测试）；
- 约 **200M tokens 英文/代码回放验证集**（监控通用文本 PPL 漂移）。

### 3. 预期使用算力
- **推荐硬件**：Colab **A100 80GB (High-RAM ~167 GB)** 或 **H100 80GB (High-RAM ~167 GB)**；
- **预计耗时与消耗**：
  - 单组 0.5B tokens（FP8/4-bit 冻结底座 + 仅训 ~0.6B 可训参数）在 Colab H100 上约 12–16 小时（~220–290 CU），在 Colab A100 80GB 上约 22–30 小时（~230–320 CU）；
  - 含调试与 3 组对照实验，累计消耗约 **600 – 1,400 Colab Compute Units**（约 \$60–\$140 等值信用点，**Modal 现金支出 \$0**）。

### 4. 需要注意的点（避坑清单）
- **Colab 本地盘只有 ~200 GB**：原版 `Qwen4-35B-A3B` BF16 权重达 114 GB，直接下载+解压容易爆盘！**Phase 0 强烈建议直接使用 `Qwen/Qwen4-35B-A3B-FP8`（~60 GB）**，并在首次启动时将文本 Engram 权重切片转存至独立分片文件，加载时直接 `mmap` 进 167 GB 主机 RAM。
- **严防会话断连丢进度**：Colab 单会话上限 12–24 小时且可能回收，务必开启每 **20 分钟**将增量权重（仅 ~1.5 GB）自动推送到私有 Hugging Face Hub 仓库或挂载的 Google Drive。
- **Gate 0 退出门禁**：① 纯文本基准无明显退化（PPL 漂移 < 2%）；② Group C（Canonical Bio-Engram）相对 Group A 在 DNA Val PPL 与反向互补一致性上取得可复现正向收益。若无收益，则在 Phase 2 直接砍掉 Bio-Engram，节省显存与开发复杂度。

---

## Phase 1：三模态数据工程、跨模态桥构建与离线特征预提取

> **目标**：建成 DNA / AA / 小分子三模态统一数据仓，并离线提取冻结编码器特征，让后续训练彻底摆脱编码器前向显存与计算开销。
> **推荐周期**：第 2–3 周 ｜ **主力平台**：Colab Credit（主力）+ Modal A100 `.map()`（大批量加速可选）

### 1. 需要完成的任务
- [ ] **清洗与格式化三模态单模态语料**（详见 [docs/03-data-and-evaluation.md](docs/03-data-and-evaluation.md)）：统一封装为 `<bio type="...">` 标准 Schema，DNA 序列加入随机相位偏移（0–5 bp）与反向互补增强。
- [ ] **构建三大免费跨模态桥接数据集**（核心破局步骤，防止模态孤岛）：
  - **中心法则桥（DNA ↔ AA）**：基于 Ensembl/RefSeq/UniProt 构造 50万–100万对 CDS/变异 ↔ 蛋白序列/结构域样本；
  - **靶点-配体桥（AA ↔ 小分子）**：基于 BindingDB / ChEMBL / PDBbind 构造 50万–100万条蛋白 + SMILES + 亲和力/交互位点样本；
  - **药理耐药三模态桥（DNA ↔ AA ↔ 小分子）**：整合 PharmGKB / OncoKB / COSMIC + DrugBank 构造 15k–30k 条三模态因果样本。
- [ ] **三模态离线特征预提取与压缩存储**：
  - DNA：`Nucleotide Transformer v2 (500M)`（可选对核心 VEP 子集追加 `Evo 2 1B/7B`）→ 池化/分块压缩为 FP16/BF16 Tensor；
  - AA：`ESM-C (600M)`（或 `ESM3-open 1.4B`）→ 残基特征均值/窗口池化为定长序列；
  - 小分子：`Uni-Mol`（先用 RDKit ETKDGv3 生成快速 3D 构象）→ 提取原子级 + 分子级 3D 表征；
  - 存储格式：打包为 **WebDataset / Safetensors / Parquet 分片**，直接上传至 HF Private Repo 或同步至 `modal.Volume`。

### 2. 需要的数据
- 单模态：FineDNA 精选子集、UniProt/Swiss-Prot + BioReason-Pro 2 蛋白集、PubChem/ChEMBL/ZINC 精选分子；
- 跨模态：Ensembl/RefSeq CDS 映射、BindingDB、ChEMBL、PDBbind、PharmGKB、OncoKB、COSMIC；
- 通用回放：FineWeb-Edu / 生物医学 PMC OA / 开源数学代码思维链 + 少量图文样本。

### 3. 预期使用算力
- **离线提特征总量**：100万–300万条序列/分子（均在轻量化 50M–600M 编码器上纯前向无梯度）；
- **平台组合**：
  - **方案 A（纯 Colab Credit）**：用 Colab A100 80GB (~10.6 CU/hr) 或 L4 (~2.5 CU/hr) 分批提取并推送至 HF Hub，预计 **300 – 600 CU**（Modal 现金 \$0）；
  - **方案 B（Modal 极速并发）**：用 Modal `.map()` 同时拉起 10–20 张 A100 80GB（\$2.69/hr）在 2–4 小时内一次性抽完并直写 `modal.Volume`，累计约 **40 – 75 A100 GPU-hours ≈ \$110 – \$200**。

### 4. 需要注意的点（避坑清单）
- **特征存储体积爆炸陷阱**：千万不要把 10,000 bp DNA 的每个 token 原始特征（10,000 × 1024 × 2B = 20 MB/条）全存下来！在特征提取端必须先做 **步长平均池化/窗口降采样（如每 16–64 bp 压缩为 1 向量，每条样本保留 ≤ 256–512 个特征向量）**，把单条样本压到 ~0.5–1 MB 以内，整库控制在 **200–500 GB**（落入 Modal Volume 1 TiB 免费额度内）。
- **RDKit 3D 构象清洗**：Uni-Mol 需要 3D 坐标，约 1%–3% 复杂大环/金属配合物分子在 ETKDGv3 会超时或失败，需设置单分子超时（如 2 秒）和 2D 回退过滤，并做严格 **Canonical SMILES 去重与防数据泄漏划分（按蛋白聚类 / 分子骨架 Scaffold Split 隔离测试集）**。

---

## Phase 2：三模态跨模态对齐与 Bio-Engram 充分预热

> **目标**：把 DNA / AA / 小分子三个感知头 Projector、新增生物词表以及独立 Bio-Engram 真正对齐到 Qwen4-35B-A3B 隐空间，并通过跨模态桥打破模态孤岛。
> **推荐周期**：第 4–5 周 ｜ **主力平台**：Modal（2×~4×B200 或 4×H200）

### 1. 需要完成的任务
- [ ] **Stage 2A：Projector & Bio-Vocab 冷启动（前 1B–2B tokens）**
  - 冻结 Qwen4 全部主干（含 LoRA 暂不开），**仅训练 3 个 Projector（含 RMSNorm+Scale）+ 新增生物词表 Embedding/LM Head + 独立 Bio-Engram**；防止随机初始化的投影层梯度污染主干注意力。
- [ ] **Stage 2B：联合跨模态对齐与 Bio-Engram 充分预热（核心 4B–13B tokens）**
  - 解冻 Attention + Shared-Expert LoRA（$r=32\text{–}64$，仍保持 256 路由专家和 20.5B 文本 Engram 100% 冻结）；
  - 按比例混合单模态（DNA + AA + 小分子）、跨模态桥接（DNA↔AA、AA↔Mol、三模态药理）与通用回放；
  - 末尾 1B–2B tokens 提升上下文长度（4k → 32k/64k），激发 Qwen4 Gated DeltaNet 在长基因组序列上的外推能力。

### 2. 需要的数据（总计 5B 精简版 / 10B–15B 精品版）
- **30% 单模态序列与描述对齐**（DNA 15% + AA 10% + 小分子 5%，配合离线编码器特征）；
- **35% 跨模态桥接数据**（DNA↔AA 中心法则 15% + AA↔小分子靶点结合 15% + 三模态耐药/代谢 5%）；
- **15% 生物医学文献与多组学综述**（PubMed/PMC OA，强化科学术语连接）；
- **20% 通用高质量文本/代码/图文回放**（保护原生推理、生信写代码与视觉识图能力）。

### 3. 预期使用算力（Modal 实价测算）
- **精简版（5B tokens）**：2×B200（\$16.5/hr 含 CPU/RAM，吞吐 ~180M–220M tok/hr）跑 ~24–28 小时（拆为 2 个 14h Modal 任务）→ **\$400 – \$460**（或 4×H200 约 **\$540 – \$650**）；
- **精品版（10B–15B tokens，推荐）**：4×B200（\$32/hr，吞吐 ~350M–420M tok/hr）跑 ~28–42 小时（拆为 2–3 个 16h Modal 任务）→ **\$900 – \$1,350**。

### 4. 需要注意的点（避坑清单）
- **Modal 24 小时硬超时必须切分任务**：单次 Function `timeout=20*3600`，训练脚本设置按步数自动退出并 `.spawn()` 下一轮或手动触发续训，每 30 分钟写入增量 Checkpoint（~2 GB）并调用 `volume.commit()`。
- **严控三模态梯度不均衡**：不同编码器（NT-v2 vs ESM-C vs Uni-Mol）特征幅度差异极大，务必在 TensorBoard/W&B 分模态监控 **每个 Projector 出口的激活范数、梯度范数与 Bio-Engram 门控值 $\alpha$**，确保三模态同步收敛而非某一个模态被静音。
- **Gate 2 退出门禁**：① 跨模态 Probe 任务达标（给 DNA 编码器特征能准确说出对应蛋白结构域/突变替换；给 AA+Mol 特征能区分强弱结合配体）；② 通用基准 MMLU-Pro 退化 < 2%。

---

## Phase 3：BioReason 范式统一多模态机理推理 SFT

> **目标**：把多模态感知能力转化为透明、可审计、逐步演绎的分子生物学推理能力（显式 `<think>`），并统一全部单模态与跨模态下游输出接口。
> **推荐周期**：第 6–7 周 ｜ **主力平台**：Modal（4×H200）

### 1. 需要完成的任务
- [ ] **整合开源高质量推理轨迹（省去大额蒸馏费）**：清洗对齐 `FineDNA` SFT、`BioReason` KEGG/VEP、`BioReason-Pro 2`（272k 蛋白推理链）与小分子指令数据，全部统一转换为 `<bio>` + `<think>...</think><answer>...</answer>` 格式。
- [ ] **低成本补采高价值跨模态 CoT 轨迹（15k–25k 条）**：用前沿大模型 API，在**强事实约束（给定真实 ClinVar/COSMIC 突变、真实 KEGG 通路、真实 ChEMBL IC50 / PharmGKB 证据）**下生成“DNA → AA → 小分子”联动推理链，并用规则脚本过滤幻觉样本（凡思维链捏造位点或结论与 Ground Truth 冲突直接剔除）。
- [ ] **执行双模式混合 SFT（2–3 epochs，约 1.0B–1.5B tokens）**：同时保留约 75% 显式深度推理模式（`thinking=True`，BioReason 风格）与 25% 快速直答模式（`thinking=False`，Carbon-X 风格），防止简单任务过度啰嗦。

### 2. 需要的数据（合计 150k–250k 精选高质量样本）
- DNA 变异与基因组任务（~60k）：FineDNA SFT + BioReason KEGG/VEP-Coding/Non-SNV；
- 蛋白功能与突变任务（~60k）：BioReason-Pro 2 精选子集 + 突变稳定性 $\Delta\Delta G$；
- 小分子性质与药物设计任务（~40k）：ChEMBL/ADMET/Mol-Instructions + 构效关系推理；
- 跨模态联动推理任务（~25k）：DNA→AA→Mol 耐药/靶向设计/药理代谢；
- 通用推理与图文防遗忘回放（~55k）：数学/代码/通用多轮对话 + 5% 生物图表视觉问答。

### 3. 预期使用算力
- **Modal SFT 训练**：4×H200（\$21.5/hr 含 CPU/RAM）跑 **8–12 小时** → **\$170 – \$260**；
- **跨模态 CoT 补采 API 费用**：15k–25k 条 × ~2,500 output tokens ≈ 40M–60M tokens → **\$100 – \$200**；
- **阶段合计**：**\$270 – \$460**。

### 4. 需要注意的点（避坑清单）
- **严防“伪推理（Post-hoc Rationalization）”**：蒸馏跨模态思维链时，不要把最终答案直接漏进 Prompt 让教师倒推废话；要强制教师按“定位突变/残基 → 物理化学性质改变 → 结构域/结合口袋影响 → 通路或药效结论”的步骤推演，并抽样人工审计 100 条。
- **打包（Packing）时切勿跨样本串染 Bio-Engram 卷积与 Attention**：实现 Sequence Packing 时，务必对 Attention、Gated DeltaNet 状态以及 **Bio-Engram 的 N-gram 哈希与 1D 膨胀卷积**同步施加文档边界掩码（`cu_seqlens` / `reset_mask`），防止上一条样本尾部 token 和下一条样本头部 token 拼出假 N-gram。

---

## Phase 4：三模态确定性可验证 Async-GRPO、全基准评测与开源发布

> **目标**：借鉴 Carbon-X Async-GRPO 与 NVIDIA BioReason-Pro 2，通过低成本可验证奖励大幅拔高推理准确率、数值校准度与反幻觉能力，完成全面评测与权重发布。
> **推荐周期**：第 8–9 周 ｜ **主力平台**：Modal（4×H200）

### 1. 需要完成的任务
- [ ] **搭建个人版轻量 Async-GRPO 管线（veRL / SkyRL / OpenRLHF 改写）**：在 4×H200 上切分 **2×H200 跑 vLLM/SGLang 异步采样 + 2×H200 跑策略与参考模型更新**，采用非对称裁剪 $\epsilon = 0.2/0.28$、每 Prompt 8 条 Rollout、max completion 4,096 tokens、LR = $1\times10^{-6}$。
- [ ] **实现四类“零 LLM-Judge 成本”确定性复合奖励**：
  1. **DNA 奖励**：VEP-Coding / VEP-Non-SNV(Indel) 准确率、KEGG 通路集合 F1、序列编辑/引物 GC 含量/限制酶切/ORF 代码校验；
  2. **AA 奖励**：BioReason-Pro 2 风格 GO 术语层级 F1（对错误深层分支扣分）、突变稳定性方向与连续误差校准奖励；
  3. **小分子奖励**：**RDKit 零成本确定性校验**（SMILES 语法合法性、QED/LogP/TPSA/分子量/PAINS 约束满足度、与目标分子 Tanimoto 相似度、ADMET 分类/亲和力连续误差奖励）；
  4. **接地防幻觉与格式奖励**：正则/脚本核对 `<think>` 中引用的碱基坐标、氨基酸突变编号或分子官能团是否真实存在于输入中，凡捏造直接施加负奖励。
- [ ] **全维度评测闭环与开源交付**：跑完 [docs/03-data-and-evaluation.md](docs/03-data-and-evaluation.md) 中的全部单模态、跨模态与通用防遗忘基准；合并 LoRA 权重、打包干净的 `modeling_tumbleweed_x.py`（支持 `trust_remote_code=True` 与文本 Engram CPU Offload），发布权重、推理脚本与技术报告。

### 2. 需要的数据
- 精选 **5,000 – 10,000 条高区分度可验证 RL Prompt**（提前剔除 SFT 模型 8/8 全对和 0/8 全错的无效题，聚焦 20%–70% 通过率的黄金提分区间），按难度分两轮课程（先单模态验证，后跨模态综合推理）。

### 3. 预期使用算力
- 生成规模：8,000 Prompt × 8 Rollouts × ~3,000 均值 tokens × 2 轮 ≈ **0.38B 生成 tokens**；
- 4×H200（\$21.5/hr，充分利用 Qwen4 3B 激活 + 线性 KV 缓存高速采样）跑 **18–30 小时** → **\$390 – \$650**；
- 最终全基准推理评测（含 LAB-Bench / MMLU-Pro / 生物专项）：1×H200 跑 ~10–15 小时 → **\$60 – \$90**。

### 4. 需要注意的点（避坑清单）
- **省钱关键：先不做常驻 70B LLM-Judge**：个人预算下在 GRPO 循环里常驻一个 70B 裁判会把耗时和显存翻倍。90% 以上的生物推理题完全可以用 **RDKit + Biopython + 数据库真值集合 F1 + 规则防幻觉检查**实现毫秒级确定性打分；仅在最后 500 步若预算充裕，可对少量开放式机理题用离线批打分或轻量 9B 裁判微调。
- **监控 Reward Hacking 与长度坍塌**：GRPO 中容易出现模型输出超长模板化废话骗取格式分，或放弃思维链直接猜标签；需设置 KL 散度软约束（$\beta \approx 0.01\text{–}0.04$）以及“答错不给格式分”的乘法门控奖励。
- **验证集零泄漏**：Phase 4 所有 RL Prompt 必须与最终评测基准（Carbon-X 测试集、BioReason 测试集、BindingDB/ChEMBL Scaffold 测试集）做严格序列相似性（MMseqs2 < 30%–40% identity）与分子骨架去重。
