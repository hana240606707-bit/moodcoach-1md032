# A 组「做到最佳」改进实现计划 (post v1.2-realfaces)

**状态起点**：v1.2 — P1–P4、E1 v1.1（§4 amended）、P5/P6/P8、E3（感知阶段）、P7 退化代理、**FER-2013 zero-shot + severity 网格** 已做完。tag: `v1.0-results` / `v1.1-a2` / `v1.2-realfaces`。
**已经做掉、不在计划内**：跨数据集真实人脸 zero-shot（FER-2013）、severity 网格（6 corruption × 5 级）、域内退化代理、平滑单测、协议修订 changelog。
**一条硬规则**：`test` 已用过一次（v1.0-results）→ **任何新模型比较只用 5-fold CV（train+val，n=732）**，test 上的旧数字只作记录，不再用于选型。

---

## Sprint 1 — 统计不确定度 & 小收尾（≈6.5 h，先做，零风险）

| # | 任务 | 产出 | 依赖 | est |
|---|---|---|---|---|
| S1.1 | **per-image 预测落盘 + bootstrap CI + McNemar**：用冻结模型重新推理 test（确定性，不改选型）→ `results/test_predictions.csv`（y_true, main_pred, base_pred, probs）；10,000 次 bootstrap → accuracy / macro-F1 / per-class recall 的 95% CI；主模型 vs 基线 McNemar 精确检验（discordant pairs）；同法给 FER-2013 zero-shot 加 CI | `tools/stats_ci.py`, `results/ci_mcnemar.json`, Table 1 带 CI 版 | — | 3 h |
| S1.2 | **延迟统计补 p99 + 排除首帧预热**：`latency_summary.py` 加 p99、加 `--warmup 5`（丢前 5 帧）；重跑 CSV | `results/latency_perception_stage.csv`（含 p99） | — | 1 h |
| S1.3 | **可复现打包**：`requirements.txt`（从 venv freeze 精拣）、`tools/make_all.py`（一条命令重跑所有 results）、README 的 Reproduce 段 | 文件 3 个 | — | 1.5 h |
| S1.4 | **dHash 近重复查重**（866 张 + 跨 split）：64-bit dHash，汉明距离 ≤ 6 记为近重；报告对数、是否跨 split | `tools/near_dups.py`, `results/near_dups.json` | — | 1 h |

**验收**：Table 1 每格有 [CI]；文档里能写 "Δ=0.017, 95% CI [a,b], McNemar p=…"；`make_all.py` 空目录可重跑；近重数量写进 dataset card。

## Sprint 2 — 评估严谨性（≈15 h）

| # | 任务 | 产出 | 依赖 | est |
|---|---|---|---|---|
| S2.1 | **5-fold 分层 CV**（train+val 的 861 张；折内类权重/标准化全在折内 fit）：主模型（每折微调一次 ResNet-18）+ 基线（DINO 特征已全局用完，折内 fit LogReg C=0.01）→ 每折 acc/macro-F1/每类 recall → **mean ± sd**；再补 3 个 seed 在固定 split 上的 val 波动 | `perception/cv_eval.py`, `results/cv_results.json` | S1.1 | 4 h |
| S2.2 | **校准 + 选择性预测**：val 上做 temperature scaling（主模型）→ test 上 reliability 图 + ECE + Brier；risk–coverage 曲线（置信度阈值扫 → coverage vs accuracy）；把平滑的 `min_conf=0.6` 与"校准后等价阈值"对上 | `perception/calibration.py`, `results/calibration.json`, 2 图 | S1.1 | 3 h |
| S2.3 | **不平衡处理消融**：class-weight（现状）vs balanced sampler vs focal loss（同一 split，只看 val / CV）| `results/imbalance_ablation.json` | S2.1 | 3 h |
| S2.4 | **错误分析 + Grad-CAM**：列出 test 错分样例（置信度、真实/预测）；ResNet-18 最后一层卷积 Grad-CAM（h-flip 对齐）取 6 例拼图；按类总结错误族 | `perception/error_analysis.py`, `results/error_analysis.json`, `results/gradcam_examples.png` | S1.1 | 3 h |
| S2.5 | **GT 可靠性审计**：随机分层抽 200 张（happy/neutral/angry ~67 各）+ 5 张已排除非人脸；生成双评员表格（每张：符合 / 不符合 / 不确定）；2 人独立打分 → Cohen's κ、分歧清单分类（模糊/遮挡/非人脸/标签可疑）；脚本算 κ | `tools/gt_audit.py`, `docs/gt_audit_protocol.md`, `results/gt_audit_kappa.json` | 人评 2×45 min | 2 h 脚本 + 人评 |

**验收**：CV 表 mean±sd 进附录；校准曲线 + ECE 进 §7；"0.6 阈值 → 校准后 τ"写清；GT 审计有 κ 与分歧类别。

## Sprint 3 — 模型升级：基础模型 / 集成 / TTA / 对齐（≈20–25 h）

| # | 任务 | 产出 | 依赖 | est |
|---|---|---|---|---|
| S3.1 | **TTA**：主模型 h-flip 平均概率（test 及 CV）；DINO 特征同样 h-flip 再做探针 | `results/tta_results.json` | S1.1 | 1.5 h |
| S3.2 | **集成**：主模型 + DINO 探针 概率平均（简单/加权），test + CV 上报 CI；看是否超过两者 | `results/ensemble_results.json` | S3.1 | 1.5 h |
| S3.3 | **DINOv3 ViT-S/16+ 微调**：线性 probe→全参/LoRA（peft 或手写 adapter）在 224 px 上微调；**只用 CV 选型**（不动 test）| `perception/finetune_dinov3.py`, `results/dinov3_finetune_cv.json` | S2.1 | 6–8 h |
| S3.4 | **人脸对齐**：用 Lab 1 的 `LandmarkDetector`（98 点）做相似变换对齐（两眼+鼻尖模板）；对 DiffusionFER 重新对齐 866 张 → 重新抽 DINO 特征 + 重训主模型 → CV 比较；同时看 FER-2013（48 px 灰度上检测器可能失败 → 记录成功率） | `perception/align.py`, `results/alignment_cv.json` | S2.1 | 5–6 h |
| S3.5 | **prompt 元数据查证**：HF DiffusionFER 卡是否提供 prompt/生成参数 → 若有，按 prompt 分组划分重做 split 并 CV 对照（检查随机划分的泄漏风险） | `docs/dataset_card.md` 更新 | — | 1–3 h |

**验收**：CV 上有一个"最强模型"（大概率 DINOv3 微调/集成）→ 写进报告的 model comparison；对齐实验要么证明有效、要么写成负结果；prompt 分组要么证实泄漏风险、要么写"无元数据"。

## Sprint 4 — 管线 / 工程（≈10 h）

| # | 任务 | 产出 | est |
|---|---|---|---|
| S4.1 | **ZMQ PUB/SUB 发布**（live.py 加 `--pub tcp://127.0.0.1:5555`；契约里已写）| `perception/live.py`（+15 行） | 1 h |
| S4.2 | **测试**：`tests/test_live_replay.py`（replay 流 → 断言状态序列）、`tests/test_evaluate_consistency.py`（val 干跑 = offline_val）、`tests/test_inventory.py`（splits 计数不变式） | `tests/` +3 文件 | 2.5 h |
| S4.3 | **CI**：GitHub Actions 跑 `python -m unittest discover tests`（+ 一个 lint） | `.github/workflows/tests.yml` | 0.5 h |
| S4.4 | **多脸选择/跟踪**：live.py 加 IoU 最近邻跟踪 / 最大-居中框选择；simulated multi-face 测试 | `perception/live.py`, test | 2 h |
| S4.5 | **检测器对比**：OpenCV YuNet（`cv2.FaceDetectorYN`） vs 现 RetinaFace（速度-召回，在 test 图与 webcam 帧上） | `tools/detector_compare.py`, `results/detector_compare.json` | 3 h |
| S4.6 | **延迟/资源**：CPU 后备基准；p99（已在 S1.2）；不同帧率 CPU 占用 | `results/latency_perception_stage.json` 扩展 | 1 h |

**验收**：`python -m unittest discover tests` 全绿（本地+CI）；ZMQ 通路在 README 有例子；检测器对比表进附录。

## Sprint 5 — 报告 / 呈现（≈7 h）

| # | 任务 | 产出 | est |
|---|---|---|---|
| S5.1 | Table 1 换 CI 版；加图：severity 曲线（已有 `realfaces_severity.png`）、校准曲线、Grad-CAM 拼图、混淆矩阵 | 报告 §4/§7 + 附录 | 2 h |
| S5.2 | 附录：CV mean±sd 表、per-seed、错误样例、被排除的 5 张、协议全文、代码哈希、审计 κ | appendix.tex | 3 h |
| S5.3 | 一句话统计表述 + 把"val/test 翻转"写成带 CI/McNemar 的结论；slides & 视频那一屏 | 全文 / slides | 2 h |

---

## 顺序与依赖（为什么这么排）

```
S1 统计基础 (S1.1 CI/McNemar) ─┬─► S2.1 CV ─┬─► S2.3 不平衡消融
                                │            ├─► S3.3 DINOv3 微调
                                │            └─► S3.4 对齐
                                ├─► S2.2 校准 ──► (阈值 0.6 ↔ 校准 τ)
                                ├─► S2.4 错误分析/Grad-CAM
                                └─► S3.1 TTA ─► S3.2 集成
S1.2/S1.3/S1.4 ──► S4（工程）──► S5（报告）
```

**如果只能再加 48 小时**：S1 全做 → S2.1 → S2.2 → S3.1+S3.2 → S5.1。这套的"性价比/学分"最高（CI + CV ± sd + 校准 + TTA/集成 + 带 CI 的表）。

**总估时**：S1 6.5 h · S2 15 h（另加 2×45 min 人评）· S3 20–25 h · S4 10 h · S5 7 h ≈ **58–63 h**（A1↔A2 可拆：统计/CV/校准/报告偏 A1；管线/工程/对齐/检测器偏 A2）。

**对应的 git 标签（每 sprint 一个）**：`v1.3-stats` → `v1.4-cv-calibration` → `v1.5-foundation-model` → `v1.6-engineering` → `v1.7-report`。
