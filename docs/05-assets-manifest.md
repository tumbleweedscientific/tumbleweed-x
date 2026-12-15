# 05. 模型与数据集资产下载清单（Assets Manifest）

本文档列出 Tumbleweed-X **Phase 0（Colab）** 与 **Phase 1（特征提取与后训练数据准备）** 全部经过核验的 Hugging Face Repo ID、直链地址、目录结构与自动化断点续传脚本用法。

> **防爆盘红线**：`HuggingFaceBio/FineDNA` 整库约 **955 GB**、`HuggingFaceFW/fineweb-edu` 与 `arcinstitute/opengenome2` 为 **TB 级**。下载脚本对上述预训练大库严格使用 `streaming=True` 按 token 上限抽样保存为分片 Parquet，**严禁整库克隆或全量拉取**。

---

## 1. 目录结构（均已加入 `.gitignore`，不入库）

```text
data/
├── .state/                       # 每个任务的完成标记 (*.done) 与流式进度
├── download_report.json          # 最近一次执行的汇总状态表
├── models/
│   ├── base/
│   │   └── Qwen4-35B-A3B-FP8/    # Phase 0 主干 (~60 GB)
│   └── encoders/
│       ├── nucleotide-transformer-v2-500m-multi-species/  # DNA (~1.0 GB)
│       ├── ESMC-600M/                                     # AA  (~1.2 GB)
│       └── Uni-Mol-Models/                                # Mol (~200 MB)
└── datasets/
    ├── phase0/
    │   ├── finedna_mid_1.5b/     # FineDNA mid_* 流式抽样 ~1.5B DNA tokens (~2 GB)
    │   └── fineweb_edu_200m/     # FineWeb-Edu 流式抽样 ~200M 英文 tokens (~300 MB)
    ├── phase1/
    │   ├── finedna_sft_mix/      # FineDNA sft_mix (~204k 条)
    │   ├── finedna_rl_mix/       # FineDNA rl_mix (~98k 条，含校验元数据)
    │   ├── wanglab_kegg/         # BioReason KEGG 疾病通路 (1,449 条)
    │   ├── wanglab_vep_coding/   # BioReason 编码变异
    │   ├── wanglab_vep_non_snv/  # BioReason 非 SNV / Indel 变异
    │   ├── bioreason_pro_sft/    # BioReason-Pro 蛋白机理 CoT (~124k 条)
    │   ├── bioreason_pro_rl/     # BioReason-Pro 蛋白 GO RL (~9.2k 条)
    │   ├── bioreason_pro_test/   # BioReason-Pro 测试集 (8,630 条，严格隔离)
    │   ├── mol_instructions/     # Mol-Instructions 分子/蛋白/生物文本指令
    │   ├── binding_affinity/     # BindingDB HF 整理版 (jglaser/binding_affinity)
    │   ├── tdc/                  # PyTDC: BindingDB_Kd/Ki/IC50 + 核心 ADMET
    │   ├── uniprot/              # uniprot_sprot.fasta.gz (~95 MB)
    │   ├── clinvar/              # variant_summary.txt.gz (~300 MB)
    │   └── pharmgkb/             # clinicalAnnotations.zip (~20 MB)
    └── eval/
        ├── lab_bench/            # futurehouse/lab-bench
        └── mmlu_pro/             # TIGER-Lab/MMLU-Pro
```

---

## 2. 精确资产对照表

### Phase 0（~62 GB）
| Task ID | 资产标识 | 体积 | 拉取策略 |
| :--- | :--- | :---: | :--- |
| `fineweb_edu_200m` | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | ~300 MB | `streaming=True`，截断至 ~200M 英文 tokens |
| `finedna_mid_1_5b` | `HuggingFaceBio/FineDNA` (`mid_*` DNA 子集) | ~2.0 GB | 自动发现 DNA `mid_*` 配置，`streaming=True` 截断至 ~1.5B DNA tokens（6-mer 折算约 9B bp） |
| `qwen4_35b_a3b_fp8` | `Qwen/Qwen4-35B-A3B-FP8`（55 文件） | **56.07 GB** | 优先走 **ModelScope**（国内阿里云 OSS 直连，省代理流量、支持 Range 断点续传与精确字节校验），失败自动无缝回退 Hugging Face `snapshot_download`（可用 `QWEN_SOURCE=hf` 强制走 HF） |

### Phase 1（~12 GB）
| Task ID | 资产标识 / 地址 | 体积 | 说明 |
| :--- | :--- | :---: | :--- |
| `encoder_nt_v2_500m` | `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species` | ~1.0 GB | DNA 冻结编码器（全卡兼容） |
| `encoder_esmc_600m` | `biohub/ESMC-600M` | ~1.2 GB | AA 蛋白冻结编码器（Transformers 原生） |
| `encoder_unimol` | `dptech/Uni-Mol-Models` (`mol_pre_no_h*`, `pocket_pre*`, `*.dict.txt`) | ~200 MB | 小分子 2D+3D / 口袋冻结编码器 |
| `finedna_sft_mix` | `HuggingFaceBio/FineDNA` (`sft_mix`) | ~400 MB | Carbon-X SFT 混合对话集（~204k） |
| `finedna_rl_mix` | `HuggingFaceBio/FineDNA` (`rl_mix`) | ~150 MB | Carbon-X RL 可验证 Prompt（~98k） |
| `wanglab_kegg` | `wanglab/kegg` | < 10 MB | BioReason KEGG 疾病通路机理集 |
| `wanglab_vep_coding` | `wanglab/variant_effect_coding` | ~50 MB | BioReason 编码变异数据集 |
| `wanglab_vep_non_snv` | `wanglab/variant_effect_non_snv` | ~50 MB | BioReason 非 SNV / Indel 数据集 |
| `bioreason_pro_sft` | `wanglab/bioreason-pro-sft-reasoning-data` | ~400 MB | BioReason-Pro 蛋白机理 CoT 轨迹 |
| `bioreason_pro_rl` | `wanglab/bioreason-pro-rl-reasoning-data` | ~17 MB | BioReason-Pro 蛋白 GO RL 集 |
| `bioreason_pro_test` | `wanglab/bioreason-pro-test-data` | ~16 MB | BioReason-Pro 评测集（严禁用于训练） |
| `mol_instructions` | `zjunlp/Mol-Instructions` | ~1.5 GB | 分子/蛋白/生物文本多任务指令集 |
| `binding_affinity` | `jglaser/binding_affinity` | ~1 GB | BindingDB 整理版蛋白-配体结合亲和力 |
| `tdc_datasets` | `PyTDC` (`BindingDB_Kd/Ki/IC50` + 11 个 ADMET 子集) | ~300 MB | 小分子 ADMET & 靶点结合可验证基准 |
| `uniprot_sprot` | `https://ftp.uniprot.org/.../uniprot_sprot.fasta.gz` | ~95 MB | Swiss-Prot 人工审校蛋白 FASTA |
| `clinvar_summary` | `https://ftp.ncbi.nlm.nih.gov/.../variant_summary.txt.gz` | ~300 MB | ClinVar 临床变异注释汇总 |
| `pharmgkb_clinical` | `https://api.clinpgx.org/v1/download/file/data/clinicalAnnotations.zip` | ~20 MB | PharmGKB / ClinPGx 药物基因组学注释 |
| `eval_lab_bench` | `futurehouse/lab-bench` | ~10 MB | 生物科学综合推理评测集 |
| `eval_mmlu_pro` | `TIGER-Lab/MMLU-Pro` | ~15 MB | 通用能力防遗忘红线评测集 |

---

## 3. 使用方法

### 一键在 `tmux` 后台启动（推荐）
```bash
# 完整拉取 Phase 0 + Phase 1（默认 tmux 会话名：tumbleweed-dl）
bash scripts/run_download_tmux.sh

# 仅拉取 Phase 0 或 Phase 1
bash scripts/run_download_tmux.sh --phase phase0
bash scripts/run_download_tmux.sh --phase phase1

# 查看实时下载进度
tmux attach -t tumbleweed-dl
# 退出查看（保持后台下载）：按 Ctrl+b 然后按 d
```

### 手动断点重试单个失败任务
```bash
.venv/bin/python scripts/download_assets.py --only qwen4_35b_a3b_fp8
```
