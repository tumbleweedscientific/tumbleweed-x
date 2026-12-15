# 04. 算力预算（Colab Credit + Modal）与运维指南

本文档汇总 **Google Colab（Phase 0–1 主力）** 与 **Modal（Phase 1–4 主力）** 的真实计费参数、卡型选型结论、三档个人项目总预算以及防断连/防超支运维规范。

---

## 1. 平台单价与卡型选型结论（2026 基准）

### 1.1 Google Colab（Compute Credit 消耗参考）
Colab Compute Units（CU）市场折合约 **\$0.10 / CU**（100 CU ≈ \$9.99），实际消耗随区域与是否开启 High-RAM 略有浮动：

| Colab GPU | 显存 / 推荐内存 | 约消耗速率（CU/hr） | 折合等值成本 | 本项目最佳用途 |
| :--- | :---: | :---: | :---: | :--- |
| **L4** | 24 GB / High-RAM | ~1.5 – 3.0 CU/hr | ~\$0.15–\$0.30/hr | 小分子 Uni-Mol / 轻量 ESM-C 离线抽特征 |
| **A100 80GB** | 80 GB / ~167 GB RAM | ~10.6 CU/hr | ~\$1.06/hr | **Phase 0 调试 + Phase 1 离线抽特征性价比王者**（比 Modal A100 便宜 2.5×） |
| **H100 80GB** | 80 GB / ~167 GB RAM | ~18.0 CU/hr | ~\$1.80/hr | **Phase 0 Bio-Engram 0.5B–1B token A/B 消融主力**（比 Modal H100 便宜 2.4×） |

### 1.2 Modal（官方秒级费率，含附加项）
Modal 按秒计费（无闲置浪费），支持单容器最多 8 卡（NVLink 互联）：

| Modal 资源项 | 官方秒级费率 | 折合单价 | 选型建议 |
| :--- | :---: | :---: | :--- |
| **A100 80GB** | \$0.000747 / s | **\$2.69 / hr** | 仅用于 `.map()` 短时爆发并发提特征 |
| **H100 SXM5 (80GB)** | \$0.001192 / s | **\$4.29 / hr** | ❌ **避免选 H100**（性价比被 H200 / B200 全面碾压） |
| **H200 SXM (141GB)** | \$0.001386 / s | **\$4.99 / hr** | ✅ **SFT & GRPO 首选**：比 H100 仅贵 16%，显存 +76%、带宽 +43%，4 卡即可舒适运行 BF16 |
| **B200 (180GB)** | \$0.002081 / s | **\$7.49 / hr** | ✅ **Phase 2 连续对齐首选**：有效吞吐约 H100 的 2.2×–2.5×，单位 token 成本最低 |
| **CPU 物理核 / RAM** | \$0.0000131 / 核·s<br>\$0.00000222 / GiB·s | \$0.0472 / 核·hr<br>\$0.0080 / GiB·hr | 16 核 + 128 GiB RAM（放 41GB 冻结文本 Engram）仅增加 **~\$1.8/hr** |
| **Modal Volume** | 按日快照计费 | 前 1 TiB 免费，超出 \$0.09/GiB·月 | 特征压缩控制在 500 GB 内基本零存储费 |

---

## 2. 端到端三档预算对照表（Colab Credit + Modal 现金分离核算）

> **说明**：下表优先用你的 **Colab Compute Credit 吃掉 Phase 0 与 Phase 1**，仅把必须多卡高吞吐的 Phase 2–4 放在 Modal，最大化降低个人现金支出。

| 阶段 | 档位 A：极简闭环版（5B 对齐） | 档位 B：个人精品版（推荐，10B–15B 对齐） | 档位 C：发论文满配版（20B 对齐 + 满血 RL） |
| :--- | :--- | :--- | :--- |
| **Phase 0（Colab）**<br>改造 + Bio-Engram 消融 | ~600–900 CU<br>（Modal \$0） | ~900–1,400 CU<br>（Modal \$0） | ~1,200–1,800 CU<br>（Modal \$0） |
| **Phase 1（Colab / Modal）**<br>三模态离线提特征 | ~300–500 CU<br>（Modal \$0–\$50） | ~400–600 CU + Modal \$0–\$120<br>（或全 Modal ~\$150） | 全 Modal A100 `.map()`<br>**\$180 – \$240** |
| **Phase 2（Modal）**<br>跨模态对齐 + Bio-Engram | 5B tok，2×B200 × 24h<br>**\$400 – \$480** | 10B–15B tok，4×B200 × 30–42h<br>**\$960 – \$1,350** | 20B tok，4×B200 × 56h<br>**\$1,750 – \$2,000** |
| **Phase 3（Modal + API）**<br>BioReason 统一 SFT | 150k 样本，4×H200 × 8h + 少量补采<br>**\$230 – \$320** | 220k 样本，4×H200 × 11h + API 补采<br>**\$330 – \$460** | 300k 样本，4×H200 × 15h + API 补采<br>**\$500 – \$700** |
| **Phase 4（Modal）**<br>可验证 Async-GRPO + 评测 | 5k 题 × 8 rollout，4×H200 × 18h<br>**\$420 – \$520** | 8k 题 × 8 rollout，4×H200 × 25h<br>**\$550 – \$720** | 12k 题 × 16 rollout，8×H200 × 25h<br>**\$1,050 – \$1,300** |
| **工程缓冲（~20–25%）** | **\$150 – \$300** | **\$300 – \$500** | **\$600 – \$900** |
| **总计（Colab CU + Modal 现金）** | **~1,000–1,400 CU**<br>+ **Modal \$1,200 – \$1,670** | **~1,300–2,000 CU**<br>+ **Modal \$2,140 – \$3,150** | **~1,200–1,800 CU**<br>+ **Modal \$4,080 – \$5,140** |

### 进一步降本 35%–45% 的可选混合技巧
- 若采用**档位 B / C**，在 Phase 2（纯连续计算密集的 10B–20B tokens 对齐）阶段，如果愿意临时租用按小时 **\$2.0–\$2.4/hr** 的普通 H100/H200 裸金属节点跑 2–3 天，再将约 **2 GB 的增量 Checkpoint** 上传回 Modal Volume 跑 Phase 3 SFT、Phase 4 GRPO 与在线 Serverless 推理，档位 B 的总现金支出可进一步压缩至 **\$1,500 – \$2,200**。

---

## 3. Colab & Modal 生产级防踩坑运维清单

### 3.1 Colab 运维红线（Phase 0–1）
1. **必开 High-RAM 实例**：Qwen4 冻结文本 Engram（41 GB）需常驻主机内存，普通 50 GB RAM 实例会直接 OOM 崩溃；务必选择 **A100/H100 80GB High-RAM（~167 GB RAM）**。
2. **磁盘空间管理**：Colab 容器本地盘约 200 GB，**严禁同时在本地盘存放完整 114 GB BF16 权重 + 原始数据集**。Phase 0 优先加载 `Qwen4-35B-A3B-FP8`（~60 GB），训练数据一律采用 `datasets(..., streaming=True)` 流式读取。
3. **自动同步防断连**：每 20 分钟（或每 200 steps）仅保存增量可训权重（Bio-Engram + Projector + Bio-Vocab Delta + LoRA ≈ 1.5–2 GB）并异步上传至 Hugging Face Hub Private Repo / Google Drive，切勿保存完整 57B 模型副本。

### 3.2 Modal 运维红线（Phase 1–4）
1. **严格遵守 24 小时超时分段续训**：
   - 所有训练函数显式设置 `timeout=20 * 3600`（预留 4 小时安全边界用于收尾保存），禁用默认 5 分钟超时；
   - 启动时自动扫描 `/vol/checkpoints/latest`，存在则自动恢复 `step`、优化器状态与数据采样器偏移（`dataloader_state`）；
   - 每次写完 Checkpoint 必须显式执行 `volume.commit()`，防止容器被抢占时缓存未落盘。
2. **数据先落 `modal.Volume` 再启动 GPU 容器**：
   - **千万不要在 4×B200（\$32/hr）容器里从 Hugging Face 慢速下载 500 GB 数据**！数据下载、解压与格式转换一律放在廉价的**纯 CPU Modal Function**（\$0.10/hr 级别）里写入 `modal.Volume`，GPU 容器启动后直接从本地挂载卷满速读取。
3. **只保存增量权重，拒绝 114 GB Checkpoint 爆炸**：
   - 全流程除最终发布合并外，中间 Checkpoint 只持久化 `trainable_state_dict`（约 1.5–2.2 GB），单个 Volume 可轻松保留 20+ 历史检查点且完全不超出 1 TiB 免费额度。
4. **费用熔断保护**：在 Modal Dashboard 提前配置硬性月度/项目 Spend Limit 与告警阈值（例如每到 \$500 触发通知），避免死循环脚本或忘记关闭的测试容器产生意外账单。
