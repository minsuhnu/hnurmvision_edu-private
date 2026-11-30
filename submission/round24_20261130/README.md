# Round 24 双模型升级证据包（2026-11-30）

| 目录 | 内容 | 关键数 |
|---|---|---|
| opencv_final_matrix/ | 模型1 官方四项完整 bench 证据（run_summary/scores/panel PNG/录屏/trace） | near 90.39 / far 89.97 / translation 81.95 / rotation 78.48，加权 84.03 |
| hybrid_final_matrix/ | 模型2 官方四项完整 bench 证据（final_v3 权重） | near 90.89 / far 90.40 / translation 86.42 / rotation 72.06，加权 83.08 |
| opencv_final_provenance.json / hybrid_final_provenance.json | 冻结输入（二进制/配置/仿真器/权重 SHA-256、git HEAD、协议） | — |
| baseline_provenance.json | 冻结基线（二进制 d70b2bc5）矩阵的 provenance | — |

同协议基线（冻结二进制 d70b2bc5）：opencv 90.90/89.90/84.93/70.04（加权 81.90）；
hybrid 90.47/89.91/82.02/66.56（加权 79.88）。

同一份 opencv 代码在本轮早前的另一份完整矩阵：near 90.89 / far 90.98 / translation 86.42 /
rotation 79.47（加权 85.79）—— 差异来自平移/远静止单发抽签，**旋转两轮一致 78.5/79.5
（+8.4~+9.4）为确定提升**。

报告：[Round 24 升级报告](../docs/round24_upgrade_report.md) · [旋转实验](../docs/rot_lab_report.md) ·
[检测实验](../docs/det_lab_report.md) · [NN 实验](../docs/nn_lab_report.md)

复现见报告 §7。所有矩阵均 2 attempts × 20 s、best-of-2、全局 flock 串行、计分期间无人工干预。
