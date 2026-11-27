# Round 13 四项矩阵（best of 2 × 20 s）

> ⚠️ **历史快照，非最终（2026-11-27 标注）**：本文件是 round14 归档时的矩阵，标题沿用当时的
> "Round 13"、数字保留历史原样，**不得作为最终验收依据**。最终复测以
> [final_acceptance_20261127 冻结证据包](../final_acceptance_20261127/README.md) 与
> [2026-11-26 验收报告](../../docs/final_acceptance_report_20261126.md) 为准；
> 整改状态见 [fix_status_20261127.md](../../docs/fix_status_20261127.md)。

| 考核项（权重） | opencv best/mean DPS | opencv best 命中率 | hybrid best/mean DPS | hybrid best 命中率 |
|---|---:|---:|---:|---:|
| 静止 3 m（20） | - | - | - | - |
| 静止 6 m（20） | 91.88 / 91.14 | 100.0% | - | - |
| 平移 4.5 m（25） | 70.53 / 54.65 | 80.7% | 50.66 / 48.20 | 61.1% |
| 旋转 4.5 m（35） | 41.25 / 39.75 | 56.8% | 45.20 / 40.00 | 62.3% |

逐次记录、配置哈希与归因见 matrix.json 与各 run 目录的 run.json/provenance.json。
