# Sprint 2026-12-01 候选证据包

本目录是 2026-12-01 "V1 vs 候选" 配对验证的摘要证据（原始 bench 产物在实验机 /tmp，摘要与配置已拷入本仓库）。

## 内容

- `opencv_final_ab/`：opencv 线四项 ×2 轮 ×2 attempts best-of-2 的 run_summary（V1 vs 候选）。
- `mesh_ab/`：网格精修迭代 20 vs 10 的四项 A/B run_summary。
- `rotation_flags_ab/`：旋转控制长尾三项（ROI_LOST / VEL_BYPASS / DEPTH_REACQ）A/B run_summary。
- `hybrid_ab/`：hybrid 线旋转/平移/四项的 V1 vs 候选 run_summary。
- `configs/`：V1 与候选 tracking yaml 快照。
- `SHA256SUMS`：候选二进制、V1 二进制、配置的 SHA-256。

## 关键结论

- opencv 原始加权：V1 86.29 / 候选 **88.59**（2 轮 best-of-2）；mean 83.10→**87.04**。
- hybrid 原始加权：V1 83.93 / 候选 **88.90**；rotation mean 70.92→**82.24**。
- 四项均无结构性下降；唯一单项 best 差（opencv 平移 −0.43）在 σ 内且 mean +4.38。

详细报告：[docs/sprint_20261201_improvement_report.md](../../docs/sprint_20261201_improvement_report.md)

## 回退

- 候选：`build/training` = b1190de2… + `configs/lesson05_tracking.yaml`（mesh10，三项修复默认开）。
- V1：`round24-frozen-v1` 标签 + 原 tracking yaml（无 mesh10），或环境变量 `RM_ROI_LOST=0 RM_ROT_VEL_BYPASS=0 RM_ROT_DEPTH_REACQ=0` + 原配置。
