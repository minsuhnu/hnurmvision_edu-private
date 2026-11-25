# Round 13 证据包（2026-11-25）

## 内容

| 路径 | 内容 |
|---|---|
| `matrix.md` / `matrix.json` | 四项矩阵（opencv 四项 + hybrid 中距两项），best/mean、逐次 shots/hits/accuracy/DPS、跟踪配置哈希 |
| `opencv_near/` | 静止 3 m：2 attempts × 20 s（run_summary/run.json/逐次 scores/冻结配置） |
| `opencv_far/` | 静止 6 m |
| `opencv_motion/` | 平移 4.5 m（1 m/s 往复）+ 旋转 4.5 m（2 rad/s），各 2 attempts |
| `hybrid_motion/` | hybrid 线中距两项 |

每个 run 目录同时冻结了当次使用的 `tracking_config.yaml`、`simulation.yaml`、
`config.toml`（仿真器配置副本）与 `run.json`（按键/退出码/逐 attempt 记录），
provenance/哈希见各 run 的 `run_summary.json` 与 `run.json`。

## 本轮关键结论（详见 `docs/round13_optimization_report.md`）

- 旋转靶 4.5 m / 2 rad/s：命中率 28–29% → **54.8–65.3%**（best 65.3%），
  DPS 21.86–22.85 → **33.78–40.73**。
- 命中率上限由仿真器 swept 查询失败决定：几何回放显示 88.4% 的射击本就命中
  正对板，其中 29% 被判 `QueryFailure`，理论上限 ≈63–65%。
- 静止 6 m 与平移的 DPS 相对基线下降，取舍与负结果见报告 §2.1 / §5。

## 复现

```bash
cmake --build build -j8 && ctest --test-dir build --output-on-failure
MODES="opencv hybrid" bash experiments/round13/run_final_matrix.sh /tmp/r13_repro
python3 experiments/round13/analyze_shots.py <run_dir> --kind 2      # 逐发 GT 归因
python3 experiments/round13/rotation_aim_error2.py <run_dir>         # 瞄准误差分布
python3 experiments/round13/collect_evidence.py <matrix_dir> submission/round13_20261125
```

> 说明：`hits.jsonl`（逐发 trace）、`aim.jsonl` 等大文件未入库（.gitignore），
> 可由上面命令重新生成；面板 scores/summary/run.json 与冻结配置全部保留。
