# 03. 数据清单与全维度评测体系

本文档列出 Tumbleweed-X 覆盖 **DNA / AA（蛋白）/ 小分子 / 跨模态桥梁 / 通用防遗忘** 五大板块的开源数据源、配比建议，以及各阶段评测指标与防退化红线。

---

## 1. 数据集全景清单（最大化复用免费高质量开源资产）

### 1.1 DNA / 基因组模态
| 数据源 | 覆盖内容与用途 | 使用阶段 | 获取方式 |
| :--- | :--- | :--- | :--- |
| **`HuggingFaceBio/FineDNA`** | Carbon-X 官方开源数据集（含 Mid-Training 514B 池、~200k SFT 序列操作/调控/变异问答、RL Prompts） | Phase 0 / 2 / 3 / 4 | Hugging Face Hub |
| **OpenGenome2 / GENERator** | 多物种真核/原核/病毒基因组与转录组原始 DNA | Phase 0 / 2 | Hugging Face Hub |
| **`bowang-lab/BioReason`** | 1,449 条 KEGG 疾病通路机理推理 + VEP-Coding（ClinVar/gnomAD）+ VEP-Non-SNV（Indel） | Phase 3 / 4 | GitHub / HF Hub |
| **ClinVar + gnomAD + OMIM + dbSNP** | 人类临床变异致病性、等位基因频率与疾病表型关联 | Phase 2 / 3 / 4 | NCBI / Broad 公开库 |
| **ENCODE cCREs / SpliceAI 数据** | 增强子、启动子、CTCF 绝缘子、剪接位点与调控元件注释 | Phase 2 / 3 | ENCODE Portal |

### 1.2 氨基酸（AA / 蛋白）模态
| 数据源 | 覆盖内容与用途 | 使用阶段 | 获取方式 |
| :--- | :--- | :--- | :--- |
| **`wanglab/bioreason-pro-sft-reasoning-data` & `bioreason-pro-v2`** | NVIDIA / Bowang Lab 开源的 **117k–272k 条高质量蛋白机理 CoT 轨迹**（整合 UniProt GO + InterPro + STRING 语境） | Phase 3 / 4 | Hugging Face Hub |
| **`wanglab/bioreason-pro-rl-reasoning-data`** | ~9,200+ 条经实验验证的 UniProt GO 注释蛋白 RL Prompt | Phase 4 | Hugging Face Hub |
| **UniProtKB / Swiss-Prot + InterPro** | 人工审校蛋白序列、催化位点、亚细胞定位与功能结构域 | Phase 1 / 2 | EBI / UniProt FTP |
| **ProteinGym / MegaScale ($\Delta\Delta G$)** | 深度突变扫描（DMS）与热稳定性变化实验数据 | Phase 3 / 4 | 开源基准库 |

### 1.3 小分子（Small Molecule）模态
| 数据源 | 覆盖内容与用途 | 使用阶段 | 获取方式 |
| :--- | :--- | :--- | :--- |
| **ChEMBL + PubChem** | 生物活性小分子 SMILES、理化属性、靶点活性（$\text{IC}_{50}/K_i$） | Phase 1 / 2 / 3 / 4 | EBI / NCBI 公开库 |
| **TDC (Therapeutics Data Commons)** | 标准化 ADMET 毒理、吸收、代谢、血脑屏障（BBB）、hERG 心脏毒性等可验证数据集 | Phase 3 / 4 | PyTDC |
| **Mol-Instructions / ChemBench / L+M-24** | 分子结构描述、反应预测、属性问答与分子编辑指令集 | Phase 2 / 3 | Hugging Face Hub |

### 1.4 跨模态桥接核心数据（打破模态孤岛的关键资产）
| 跨模态桥梁 | 免费开源数据构建来源 | 构造任务示例 | 建议规模 |
| :--- | :--- | :--- | :---: |
| **桥 1：DNA ↔ AA（中心法则）** | Ensembl / RefSeq GTF+FASTA ↔ UniProt 蛋白与 InterPro 结构域映射 | 给 DNA CDS/外显子变异感知头嵌入 → 预测编码氨基酸变化（错义/无义/移码）、结构域破坏与功能丧失 | 50万–100万对（Phase 2）+ 10k CoT（Phase 3） |
| **桥 2：AA ↔ 小分子（靶点-配体）** | **BindingDB + ChEMBL + PDBbind + BioLiP** | 同时输入蛋白 AA + 配体 SMILES 感知头嵌入 → 预测亲和力等级、关键结合口袋残基与构效关系（SAR）对比 | 50万–100万对（Phase 2）+ 10k CoT（Phase 3） |
| **桥 3：DNA ↔ AA ↔ 小分子（药理与耐药）** | **PharmGKB + OncoKB + COSMIC + DrugBank** | 输入致癌/代谢酶基因 DNA 突变 + 靶点蛋白 + 药物 SMILES → 推演耐药/增敏机制或药物代谢表型，并给出分子优化约束 | 15k–30k 条（Phase 2–4 核心精华） |

### 1.5 防灾难性遗忘回放数据（固定占比 20%–30%）
- **通用文本与生信代码**：FineWeb-Edu 精选、PubMed/PMC OA 文献、Python/R/Biopython/RDKit 代码数据；
- **通用深度推理**：开源数学/科学/代码思维链指令集（保护 Qwen4 原生 Reasoning 与 Agent 能力）；
- **生物视觉图文（~5%）**：保留少量论文图表/科学图像问答样本，确保 Qwen4 冻结视觉塔与主干 LoRA 的对齐接口不漂移。

---

## 2. 防数据泄漏划分规范（硬性纪律）

为了确保评测分数真实可信（可用于开源发布或学术报告），在 Phase 1 预处理时必须执行严格隔离：
1. **DNA 序列**：按基因组染色体/基因座（如留出特定染色体或基因家族）隔离，对测试集相关基因做序列同源过滤；
2. **蛋白序列**：使用 `MMseqs2` 按 **30%–40% 序列一致性**聚类划分 Train / Val / Test，杜绝近源同源蛋白泄漏；
3. **小分子**：使用 RDKit **Bemis-Murcko Scaffold Split（分子骨架划分）**，杜绝同一母核仅换取代基的测试泄漏。

---

## 3. 全维度评测矩阵与退出红线

| 评测维度 | 核心基准数据集 | 关键指标 | 目标 / 红线标准 |
| :--- | :--- | :--- | :--- |
| **DNA 专项** | Carbon-X 五大核心基准（VEP-Coding, VEP-Non-SNV, GenomeQA, Next-Base, 调控/物种分类）、BioReason KEGG 通路、DART-Eval | Balanced Acc / AUROC / Macro-F1 | 显著超越原版 Qwen4-35B-A3B；VEP-Non-SNV(Indel) 补齐 Carbon-X 短板，KEGG 逼近 BioReason 水平 |
| **AA（蛋白）专项** | BioReason-Pro 2 GO 预测测试集（CAFA 风格）、ProteinGym 零样本/少样本突变效应 | GO $F_{\max}$ / Smin / Spearman $\rho$ | 接近或持平同量级专用蛋白推理模型，且输出可审计机理推理链 |
| **小分子专项** | TDC ADMET 核心子集、ChEMBL 分子性质优化、Mol-Instructions | AUROC / RMSE / RDKit 合法率与约束满足率 | RDKit SMILES 语法合法率 ≥ 98%，ADMET 与性质优化显著高于原版 Qwen4 |
| **跨模态综合（亮点）** | 自建留出集：DNA→AA 变异翻译影响、BindingDB 跨骨架结合预测、OncoKB/PharmGKB 耐药机制推理 | 准确率 / $pK_i$ Spearman / 专家 Rubric 机理得分 | **验证“三模态联立输入”显著优于“单模态输入”与“纯文本输入”**（证明打破模态孤岛） |
| **通用生物科学推理** | LAB-Bench（SeqQA, LitQA2, CloningScenarios, ProtocolQA）、GPQA-Bio | Accuracy | 较原版 Qwen4-35B-A3B 实现正向提升 |
| **通用防遗忘红线** | MMLU-Pro、MATH-500 / AIME、LiveCodeBench、IFEval、MMMU（科学图表） | Accuracy / Pass@1 | **相对原始 `Qwen4-35B-A3B` 退化严格控制在 ≤ 2%–3% 以内** |
