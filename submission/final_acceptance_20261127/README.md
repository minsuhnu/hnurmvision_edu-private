# 2026-11-27 整改验收证据包（双策略自瞄）

依据 2026-11-26 验收报告的问题清单完成整改后的**最终复测证据**。配套报告：
[docs/final_acceptance_report_20261127.md](../../docs/final_acceptance_report_20261127.md) ·
[A/B 记录](../../docs/fix_ab_results_20261127.md) · [整改状态](../../docs/fix_status_20261127.md)。

## 结论

**整改通过（不降低 DPS/命中率/稳定性约束）**：P0 崩溃关闭；官方四项 16/16 attempt 有效、0 训练崩溃；
opencv 加权 DPS 71.73 → **75.11**、hybrid 69.24 → **75.91**（同日基线 → 候选，best-of-2）；
延迟与旋转覆盖率同步改善。正式计分仍建议 opencv 线，hybrid 用于答辩/自由演示。

## 1. 冻结对象（2026-11-27 复测所用）

| 项 | 值 |
|---|---|
| 仓库 / 分支 | /home/minsu/RM/hnurmvision_edu · round23-fixes |
| 代码集成提交 | e1f7c5e（W4+W5+W3b 合并）及其后的配置/文档提交（见 git log） |
| 训练二进制 | build/training · SHA-256 d70b2bc5ff191d13fbec34028671698e4d091bbe1756c706dbddf8609a1bed38 |
| opencv 跟踪配置 | configs/lesson05_tracking.yaml · SHA-256 274b738ab7422ef4ced07cad50e3ec9b1f8967f4f954c0192fc5d42b522286e7 |
| hybrid 跟踪配置 | configs/lesson05_tracking_hybrid.yaml · SHA-256 619dd1538f95d0555f3eefa206bf2571d4960a644ce6e2383c94f6f74cf0ae22 |
| 仿真训练配置 | configs/simulation.yaml · SHA-256 5f206289283e62020d2c4ae5e75b22e4349f386316f012ab15d7adf656effafb |
| 仿真器 | simulation/simulator/target/release/daedalus · SHA-256 576ab07b22da23d609dba67838a3c3d6709023a15c71ac339bb8ba35bbf02b6a |
| P0 回归脚本 | experiments/regression_crash_bloom.sh · SHA-256 2bd08462500bb0febfdcb57df960ee0794cf42e88e0fb34c64a29e1c8abbb6bf |
| 协议 | 每项 2 attempts × 20 s，best of 2；单会话串行（全局 flock）；面板 F9 导出 + 面板截图 + X11 录屏 + GT |

## 2. 最终官方四项（final_matrix/，default 配置）

| 项（权重） | opencv best/mean DPS | opencv 命中率 best/mean | hybrid best/mean DPS | hybrid 命中率 best/mean |
|---|---:|---:|---:|---:|
| 静止 3 m（20） | 90.89 / 90.64 | 100% / 100% | 90.88 / 90.88 | 100% / 100% |
| 静止 6 m（20） | 90.97 / 82.51 | 100% / 96.0% | 90.40 / 90.19 | 100% / 100% |
| 平移 4.5 m（25） | 87.48 / 84.72 | 98.3% / 95.5% | 83.44 / 83.44 | 94.9% / 94.6% |
| 旋转 4.5 m（35） | 48.18 / 48.18 | 62.6% / 62.2% | 53.69 / 50.45 | 71.1% / 66.8% |
| **加权 DPS** | **75.11** | | **75.91** | |

与同日基线（opencv 71.73 / hybrid 69.24）相比 +3.38 / +6.67；16/16 attempt 全部有效、0 SIGSEGV、0 串槽。
（opencv 平移使用 history_ms=2600 的最终配置复跑结果；详见 analysis/。）

## 3. A/B 证据（ab/，每臂 2 attempts，逐 run 原始 run_summary/run.json/scores）

| 改动 | 结论 |
|---|---|
| P0 空指针修复 | bloom=0.5 回归通过（2/2 attempt、无 -11）；最终矩阵 0 崩溃 |
| W3 发布路径 | 默认（completion-wake + 输入帧 republish）near 90.68 / trans 82.23 / rot 55.15，不降且优于 legacy；"每结果单发"因发射量化 −5% 被否决 |
| W5 旋转覆盖率 | rotation_used 51–56%→76–79%，旋转 best/mean DPS 44.74/42.98→52.14/49.91；平移负向通过 |
| W4 hybrid 异步分类 | far 90.89/88.65 vs sync 87.98/86.21；trans 85.92/82.73 vs 81.45/80.95；rot 55.13/51.41 vs 50.21/48.70 |
| W2 配置接线 | target_filter/history/max_range 真正生效；depth 600 被否决回退 350 |
| history_ms | 2600（best 87.99 / mean 84.71）优于 1600（83.36 / 81.17），已采纳 |
| 静止 6 m 专项 | 基线 4 attempts mean 82.59 vs 最终构建 89.54（矩阵中的 74.06 属单次退化抽签） |

## 4. 稳定性与环境（stability/、chain 日志）

- bloom=0.5：opencv 2/2 有效、无 SIGSEGV（修复前 100% 崩溃）；hybrid 0 发但 graceful degradation。
- 最终矩阵 8 会话 + bloom/w6/env 共 14 会话：0 训练 SIGSEGV。
- 低照度 100 lux 静止 4.5 m：100% / 89.90 DPS；高噪声 σ=6 旋转：66.7% / 49.70 DPS。
- 2 m：最终构建 fallback OFF/ON 均 100%；基线二进制当日 2 m 也 100% → 11-26 的 0 发射属退化会话。
- 仿真器关闭 SIGABRT 仍存在（Daedalus 已知行为，分数已导出，不影响计分）。

## 5. 未采纳/未验证（详见报告 §7 与 A/B 记录 §10）

- display=false 计分口径：机制可用但 timing 日志写点导致 bench 超时，未取得闭环数据；计分口径不变。
- W6 fallback 默认开启：无收益证据，保持默认 OFF（应急开关）。
- mesh iter10、hybrid depth600、发布单发方案：被数据否决并回退。
- hybrid 数据重训、EKF/每板半径、7.5 m 远距、ASAN：明确不做/未做（理由见报告）。

## 6. 目录

| 路径 | 内容 |
|---|---|
| final_matrix/<mode>_<item>/ | 8 个官方会话全量证据（run_summary/run.json/scores/timing/面板PNG/MP4/provenance/config/log） |
| ab/<batch>/<arm>/ | A/B 各臂 run_summary.json/run.json/*_scores.json |
| analysis/ | final_matrix_summary.md、all_ab_summary.txt、matrix.md、scoring_projection.md、metrics、逐发 trace |
| stability/ | bloom 回归、2m off/on、2026-11-26 崩溃根因与 core 回溯 |
| docs/ | 最终报告、A/B 记录、整改状态副本 |
| SHA256SUMS | 本目录全部文件的 SHA-256 |
