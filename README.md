# Tumbleweed-X

> 基于 **Qwen4-35B-A3B** 构建的个人级**原生多生物模态（DNA / 氨基酸 AA / 小分子）条件记忆与机理推理大模型**工程计划。

Tumbleweed-X 融合了三个前沿技术方向，并针对**个人开发者预算（Colab Compute Credit + Modal 按秒弹性算力）**进行了彻底的架构降本与工程重构：

1. **Carbon-X 风格统一序列读写**：扩展抗移码轻量生物词表（DNA 6-mer/尾词 + 氨基酸 + SMILES 子结构），让模型原生具备序列读取、编辑与生成能力；
2. **独立轻量级 Canonical Bio-Engram**：在 Qwen4 Layer 2 并联一个 256M–512M 参数的生物专属条件记忆模块（含 DNA 反向互补归一化与模态加盐隔离），以 $O(1)$ 查表捕获局部生物 Motif，同时 **100% 冻结并 CPU 卸载原有 20.5B 文本 Engram**；
3. **BioReason 风格感知头与机理推理**：并联冻结的轻量化开源生物编码器（DNA / AA / 小分子）+ Perceiver/MLP Projector 感知头，通过**中心法则与药理学跨模态桥接预对齐**打破模态孤岛，最终以 **SFT + 确定性可验证 Async-GRPO** 统一所有下游推理任务。

---

## 核心架构总览

```mermaid
flowchart LR
    subgraph Inputs["多生物模态统一输入"]
        T["文本 / 生物医学文献"]
        IMG["生物图像 (电镜/图表/结构)"]
        SEQ["DNA / AA (蛋白) / 小分子 SMILES"]
    end

    subgraph FastPath["通道 1: 原生读写与局部 Motif 记忆 (~0.3B 可训)"]
        VOCAB["扩展轻量 Bio-Vocab (DNA + AA + SMILES)"]
        BIOENG["独立 Bio-Engram (Layer 2, 256M-512M, Canonical Hash, Zero-Gate)"]
    end

    subgraph DeepPath["通道 2: 进化与 3D 结构感知头 (编码器冻结, Projector ~90M 可训)"]
        DNAE["NT-v2 500M / Evo 2 1B -> Perceiver Projector"]
        PROE["ESM-C 600M / ESM3 -> Perceiver Projector"]
        MOLE["Uni-Mol (2D+3D) -> MLP/Perceiver Projector"]
    end

    subgraph Backbone["Qwen4-35B-A3B 主干 (1M 上下文, 3B 激活)"]
        TENG["20.5B 文本 Engram (100% 冻结, CPU RAM Offload)"]
        VT["0.45B 原生视觉塔 (100% 冻结, 零成本复用)"]
        CORE["35B Core MoE (冻结 256 路由专家 + 仅训 Attention/SharedExpert LoRA ~0.4B)"]
    end

    T --> TENG --> CORE
    IMG --> VT --> CORE
    SEQ --> VOCAB --> BIOENG --> CORE
    SEQ --> DeepPath --> CORE
    CORE --> OUT["BioReason 显式思维链推理 + 原生序列/分子生成"]
```

---

## 文档导航

| 文档 | 核心内容 |
| :--- | :--- |
| [docs/01-architecture.md](docs/01-architecture.md) | Qwen4-35B-A3B 底座特性、五大架构避坑指南、独立 Bio-Engram 设计、三层模态统一机制 |
| [docs/02-roadmap-and-phases.md](docs/02-roadmap-and-phases.md) | **Phase 0 → Phase 4 全流程执行计划**：每阶段任务清单、验收门禁、所需数据、预期算力与关键注意事项 |
| [docs/03-data-and-evaluation.md](docs/03-data-and-evaluation.md) | DNA / AA / 小分子单模态数据集、跨模态中心法则与药理学桥接数据集、全维度评测基准与防遗忘红线 |
| [docs/04-compute-budget-and-ops.md](docs/04-compute-budget-and-ops.md) | Colab Compute Credit（Phase 0–1）与 Modal H200/B200（Phase 1–4）精准成本模型、三档总预算与容灾运维规范 |
| [docs/05-assets-manifest.md](docs/05-assets-manifest.md) | 经过核验的 Phase 0 / Phase 1 模型与数据集精确 HF ID 清单、分片防爆盘策略与 `tmux` 自动下载脚本说明 |
| [docs/adr/README.md](docs/adr/README.md) | **Architecture Decision Records (ADR-001 ~ ADR-005)**：给协作者与 AI Agent 的实测排雷经验库（PLE 隔离、AdamW 冻结行防衰减、H100 SM≥8.9 约束、FineDNA 切分与下载、Colab CLI 无头运行规范） |

---

## 核心代码模块（Phase 0 基础设施与消融管线已落地并通过 25 项测试）

| 模块 | 说明 |
| :--- | :--- |
| [src/tumbleweed/vocab_spec.py](src/tumbleweed/vocab_spec.py) | 精确词表分区规范（`248,320 → 254,080`，+32 Bio Special Tokens + 4,096 DNA 6-mer + 1,364 尾词 + 16 IUPAC + 32 单残基 AA + 160 无损原子级 SMILES + 60 对齐位） |
| [src/tumbleweed/tokenizer_bio.py](src/tumbleweed/tokenizer_bio.py) | 基于 Qwen4 `tiktoken.model` 与 `Qwen4ChatEncoder` 的模态定界混合分词器（自然语言零污染、DNA 抗移码随机相位增强、无损 SMILES 括号拆解） |
| [src/tumbleweed/bio_engram.py](src/tumbleweed/bio_engram.py) | 独立 Layer-2 **Canonical Bio-Engram**（DNA GPU $O(1)$ 反向互补归一化、AA 精确+约化双头哈希、Qwen4 四流 Hyper-Connection 门控、防打包串染膨胀卷积、Zero-Init 残差门控） |
| [src/tumbleweed/projectors.py](src/tumbleweed/projectors.py) | 三模态统一 Perceiver Resampler Projector + 独立 RMSNorm/Scale 校准 + `<|dna_pad|>`/`<|aa_pad|>`/`<|mol_pad|>` 占位符注入 |
| [src/tumbleweed/qwen4_patch.py](src/tumbleweed/qwen4_patch.py) | `embed_tokens`/`lm_head` 子词均值初始化与原词表位级锁、`layers.1.ple` 双向防泄漏 Bypass、A/B/C 消融一键注入、128 分片 FP8 Host RAM Offload、轻量增量 Checkpoint 读写 |
| [src/tumbleweed/data_phase0.py](src/tumbleweed/data_phase0.py) | FineDNA 标签标准化、9 个基因组域分层零泄漏切分、`doc_ids` 打包隔离与 Gate 0 固定评估集（含精确 6-mer 反向互补配对） |
| [src/tumbleweed/phase0_trainer.py](src/tumbleweed/phase0_trainer.py) / [scripts/train_phase0_ablation.py](scripts/train_phase0_ablation.py) | Phase 0 A/B/C 消融训练核心与 CLI（分块 FP32 Cross-Entropy、SwanLab 跟踪、20 分钟定时增量保存、Drive/HF 同步与断点续训） |
| [notebooks/phase0_colab_ablation.ipynb](notebooks/phase0_colab_ablation.ipynb) | Colab H100 80GB High-RAM 消融 Notebook（同时兼容网页版与 `colab` CLI 无头运行） |
| [src/tumbleweed/tracking.py](src/tumbleweed/tracking.py) | **SwanLab** 默认训练追踪封装（支持 `SWANLAB_API_KEY` / `swanlab login`，自动上报 Bio-Engram 门控与三模态 Projector 缩放监控） |

```bash
# 运行全部本地单元测试与 RTX 5090 端到端烟雾测试（25 passed）
.venv/bin/pytest -v
```

---

## 五阶段路线与算力总览

| 阶段 | 核心目标 | 主力算力平台 | 预期算力消耗 | 预估现金/点数 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0** | 底座改造、文本 Engram 旁路、Bio-Engram A/B 最小消融（0.5B–1B tok） | **Google Colab**（A100/H100 80GB High-RAM） | ~600–1,400 CU（约 35–80h） | 消耗 Colab Credit（等值约 \$60–\$140） |
| **Phase 1** | 三模态数据清洗、跨模态桥构建、编码器离线特征预提取（100万–300万条） | **Google Colab**（A100/L4）+ **Modal**（A100 `.map()`） | Colab ~300–600 CU 或 Modal ~40–75 A100-hr | 优先用 Colab Credit（Modal 补齐约 \$0–\$180） |
| **Phase 2** | 三模态跨模态桥接对齐 + Bio-Engram 预热（精简 5B / 精品 10B–15B tok） | **Modal**（2×~4×B200 或 4×H200） | ~45–160 B200-hr（按档位） | **\$350 – \$1,400** |
| **Phase 3** | BioReason 范式统一多模态机理推理 SFT（150k–250k 条，~1.2B tok） | **Modal**（4×H200） | ~32–48 H200-hr + 少量 API 补采 | **\$270 – \$460** |
| **Phase 4** | 确定性可验证 Async-GRPO（三模态统一奖励）+ 全基准评测与发布 | **Modal**（4×H200） | ~72–120 H200-hr + 缓冲 | **\$450 – \$900** |

> **总现金投入预估（Colab Credit 覆盖 Phase 0–1 后，详见 [成本与运维文档](docs/04-compute-budget-and-ops.md)）**：
> - **极简闭环版（5B 对齐）**：Modal 约 **\$1,200 – \$1,670** + Colab ~1,000–1,400 CU
> - **推荐个人精品版（10B–15B 对齐 + 完整 Bio-Engram & 跨模态推理）**：Modal 约 **\$2,140 – \$3,150** + Colab ~1,300–2,000 CU
> - *(若 Phase 2 长程对齐临时切裸金属 \$2/hr 卡，Modal 现金可再降约 35%–45%。)*
