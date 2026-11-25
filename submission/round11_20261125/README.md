# Round 11 证据包：静止/近静止自适应 coasting

本轮只改一处行为：漏检 coasting 按目标速度选择时长。

- `coast_static_ms: 100`：`|v| < 0.25 m/s`（静止/近静止/平移换向点）
- `coast_ms: 50`：运动目标（平移高速段、旋转板心）

## 结果（每项 2 attempts × 20 s，按考核取较高值）

| 项目 | OpenCV 基线 → 优化（最好 / 均值） | Hybrid 基线 → 优化（最好 / 均值） |
| --- | --- | --- |
| 静止 3 m | 89.90/89.66 → 90.39/89.90 | 89.90/89.69 → 90.39/90.14 |
| 静止 6 m | 89.90/80.21 → 90.90/87.42 | 88.91/78.00 → 89.39/89.15 |
| 平移 4.5 m | 69.04/66.31 → 74.01/72.02 | 68.55/65.56 → 77.48/75.99 |
| 旋转 4.5 m | 28.81/25.34 → 25.83/25.08 | 25.33/23.60 → 25.83/25.58 |
| **加权 20/20/25/35** | **63.30/59.42 → 63.80/62.25** | **61.76/58.19 → 64.37/63.81** |

- 完整表：[`matrix.md`](matrix.md) · [`matrix.json`](matrix.json)
- 逐次分数：`baseline/<mode>_<phase>/`、`final/<mode>_<phase>/`
- 基线/优化来自不同 session；旋转靶方差大，OpenCV 最好值 −2.98 属单次波动，
  代码路径在旋转靶上仍是 50 ms，没有针对旋转改动。

## 目录

```text
baseline/      # 88eba1a + build/training d5163123…，6 个 run
final/         # round11-final + build/training d8b9c0ed…，6 个 run
ablation/      # fire_stable/aim_lead/loose_fire/switch_assoc 的 run_summary 与 scores
matrix.md/json # 官方四项、均值/最好/加权
reproduce.sh   # 新 session 复测 + 与归档 baseline 对比
```

每个 run 保留 `run_summary.json`、`run.json`、`*_scores.json`、`provenance.json`、
`tracking_config.yaml`、`config.toml`、`simulation.yaml`、面板截图与日志。
完整 `aim.jsonl`/`detections.jsonl` 体积较大，未纳入仓库；如需逐帧复核，
按 `reproduce.sh` 在新目录重跑。

## 复现

```bash
cd /home/minsu/RM/hnurmvision_edu
bash scripts/build_training.sh
ctest --test-dir build --output-on-failure
bash submission/round11_20261125/reproduce.sh /home/minsu/RM/round11_repro
```

`reproduce.sh` 会跑官方四项（两模式、2 attempts）并把新结果与归档 `baseline/` 对比。
基线二进制需在 `88eba1a` 上重建；归档 `baseline/` 已保存其逐次分数和 provenance。

## 结论边界

- 2 次 20 s 不足以给统计显著排名；均值列用于看稳定性。
- 旋转靶换板相位未分层；正式分还要按现场同场第 90 百分位归一化。
- Hybrid 依赖 CUDA/权重；仿真无风阻/散布，实车不能直接照搬。
