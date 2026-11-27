# 最终验收冻结证据包（2026-11-27）

> **状态：骨架（TBD 待主控填写）**。本目录是 2026-11-27 在 `round23-fixes`（P0 空指针修复后）
> 上重建的官方四项冻结复测证据包；§2–§7 的表格由主控在正式复测跑完后填写，未填项保持
> `TBD`。当前已完成的验收报告是 [docs/final_acceptance_report_20261126.md](../../docs/final_acceptance_report_20261126.md)；
> 整改状态见 [docs/fix_status_20261127.md](../../docs/fix_status_20261127.md)。
>
> 本包与 2026-11-26 包的区别：① 交付二进制包含 `93dd382` 的 P0 空指针修复；② 重新生成
> 二进制/配置/仿真器哈希并写入 `provenance.json`；③ 官方四项按"三会话/模式（near/far/motion）"
> 或"单项会话（`PHASES="near far translation rotation"`）"两种口径均可复跑；④ 默认归档/计分
> 统一用主 yaml `configs/lesson05_tracking.yaml`：hybrid 专用 yaml 虽已由 W2 `2d6602d` 接线
> （depth_sigma 可生效），但仍与主 yaml 漂移（max_error 60/80、缺 sinusoid_window_ms），
> 只可用于受控 A/B 并须记录启动 stderr 的生效参数（见
> [docs/hybrid_tracking_config.md](../../docs/hybrid_tracking_config.md)）。

## 1. 冻结对象（`scripts/run_final_acceptance_20261127.sh` 自动写入 `provenance.json`，此处手抄）

| 项 | 值 |
|---|---|
| 复测日期/时段（Asia/Shanghai） | TBD |
| 分支 / HEAD commit | TBD（`round23-fixes` / 93dd382 之后） |
| 工作区是否干净（`git status --porcelain`） | TBD |
| 交付二进制 | `build/training`，SHA-256 `TBD`，构建时间 TBD |
| 仿真器二进制 | `simulation/simulator/target/release/daedalus`，SHA-256 `TBD` |
| 跟踪配置 | `configs/lesson05_tracking.yaml`，SHA-256 `TBD` |
| 仿真/IO 配置 | `configs/simulation.yaml`，SHA-256 `TBD` |
| 仿真器场景配置 | `simulation/simulator/config.toml`，SHA-256 `TBD` |
| hybrid 权重（仅 hybrid 线） | 路径 `TBD`，SHA-256 `TBD` |
| 复测脚本 | `scripts/run_final_acceptance_20261127.sh`，SHA-256 `TBD` |
| 运行命令 | `bash scripts/run_final_acceptance_20261127.sh OUT`（默认 `MODES="opencv hybrid"`、`PHASES="near far motion"`） |
| 计分口径 | 每项 2 attempts × 20 s，best of 2；`--attempt-retries 1`、`--lock`、`--record`；权重 20/20/25/35 |

自动生成位置：`OUT/provenance.json`（冻结输入哈希、git HEAD、协议、每个 run 状态）与每个
会话目录的 `provenance.json`（bench 级明细）。两份哈希必须一致。

## 2. 官方四项矩阵（TBD 待填）

口径（与 [2026-11-26 验收报告](../../docs/final_acceptance_report_20261126.md) §2.2 一致）：
静止近 3.0 m（`training.targets_x=-8.0`）、静止远 6.0 m（`-5.0`）、
平移 4.5 m（`-6.5`，z 正弦 A=0.5 m、周期 π ≈ 1.0 m/s 峰值）、
旋转 4.5 m（`-6.5`，2.0 rad/s）。

| 考核项（权重） | opencv best/mean DPS | opencv 命中率 best/mean | opencv 发射数 | hybrid best/mean DPS | hybrid 命中率 best/mean | hybrid 发射数 |
|---|---:|---:|---:|---:|---:|---:|
| 静止 3 m（20） | TBD | TBD | TBD | TBD | TBD | TBD |
| 静止 6 m（20） | TBD | TBD | TBD | TBD | TBD | TBD |
| 平移 4.5 m（25） | TBD | TBD | TBD | TBD | TBD | TBD |
| 旋转 4.5 m（35） | TBD | TBD | TBD | TBD | TBD | TBD |
| **加权 DPS（20/20/25/35）** | **TBD** | — | — | **TBD** | — | — |

A/B 判定基线（11-26 现场，仅供"不得退步"对照，非本次成绩）：

| 策略 | 静止 3 m | 静止 6 m | 平移 4.5 m | 旋转 4.5 m | 加权 DPS |
|---|---:|---:|---:|---:|---:|
| opencv | 90.40 | 89.97 | 81.45 | 40.72 | 70.69 |
| hybrid | 89.40 | 77.98 | 77.98 | 36.25 | 65.66 |

判定规则（由主控确认）：每项 best DPS 不低于 11-26 同策略同项的会话抽签方差内；
旋转项必须同时报告"几何命中率 + QueryFailure 占比"，不得只报单次最好值。
只采用 `status=ok` 且 `test_seconds≈20 s` 的干净 attempt；若因崩溃重跑单项会话，
必须在 `analysis/` 中注明重跑原因与对应原会话，不得混用无效 attempt。
逐 attempt 证据在 `OUT/<mode>_<phase>/`（run_summary.json、run.json、`*_scores.json`、
面板 PNG、`*_trace`、provenance、config 副本）；汇总矩阵由主控用
`experiments/final_report.py` / `analyze_run.py` 生成到 `analysis/`。

## 3. 环境 / 距离鲁棒性（TBD 待填）

环境（4.5 m 静止 + 4.5 m 旋转，各 1×20 s；固定 `--sim-set` 见 11-26 报告 §5.1）：

| 环境 | 设置 | opencv 静止 | opencv 旋转 | hybrid 静止 | hybrid 旋转 |
|---|---|---:|---:|---:|---:|
| E0 正常 | 默认（500 lux、噪声 2 DN） | TBD | TBD | TBD | TBD |
| E1 低照度 | `render.illuminance=100` | TBD | TBD | TBD | TBD |
| E4 高噪声 | `vision.noise_sigma=6.0` | TBD | TBD | TBD | TBD |
| E3 辉光（P0 回归） | `vision.bloom_intensity=0.5` | TBD | TBD | TBD | TBD |

距离（静止靶，3–6 m 有效包线；2 m / 7.5 m 包线外需如实标注）：

| 距离（名义） | `training.targets_x` | opencv | hybrid | 结论 |
|---:|---:|---|---|---|
| 2.0 m | -9.0 | TBD | TBD | TBD |
| 3.0 m | -8.0 | TBD | TBD | TBD |
| 4.5 m | -6.5 | TBD | TBD | TBD |
| 6.0 m | -5.0 | TBD | TBD | TBD |
| 7.5 m | -3.5 | TBD | TBD | TBD |

## 4. 稳定性（TBD 待填）

| 指标 | opencv | hybrid | 判据 |
|---|---:|---:|---|
| 会话数 / 计分窗口数 | TBD | TBD | 每模式 3 会话 / 8 个计分窗口（near、far 各 1 场景，motion 2 场景，各 2 attempts） |
| 有效 attempt 数 | TBD | TBD | 必须 8/8（四项 × 2；崩溃/导出失败须注明重跑） |
| 训练进程 SIGSEGV（returncode=-11） | TBD（期望 0） | TBD（期望 0） | >0 即失败 |
| 训练重启次数（training_restarts） | TBD（期望 0） | TBD（期望 0） | 记录并说明原因 |
| 仿真器关闭 SIGABRT | TBD | TBD | 已知 Daedalus 行为，不污染已导出分数 |
| F9 导出失败次数 | TBD | TBD | 面板分数为准，失败须从 hits.jsonl 复算 |
| 槽位校验通过数 | TBD | TBD | 全部 attempt 必须通过 |

## 5. P0 修复验证（`93dd382`，TBD 待填）

验证要点与命令见 [docs/fix_status_20261127.md](../../docs/fix_status_20261127.md) §2。勾选清单：

- [ ] `cmake --build build-wt -j8 --target training` + `ctest --test-dir build-wt --output-on-failure` 全绿
- [ ] `bash experiments/regression_crash_bloom.sh /tmp/rm_crash_regression_bloom` 退出码 0，
      stdout 为 `{"ok": true, "training_returns": [], "attempts": 2, "restarts": 0, ...}`
- [ ] bloom=0.5 下 opencv/hybrid 各 ≥2 attempts 均有效、无 SIGSEGV；
      诊断中出现 `no feasible PnP candidate`（降级为 miss）而非崩溃
- [ ] `run_summary.json` 中 `process_returns` 的 `training@*` 全为 0、`training_restarts` 为空
- [ ] 正常场景官方四项相对 11-26 无 DPS 退化（P0 修复只影响崩溃路径）
- [ ] 证据落盘：本目录 `stability/`（回归 run_summary、面板 PNG、日志）与 `evidence/bloom_*`（如重跑）

## 6. 证据索引与 SHA256SUMS

| 路径 | 内容 |
|---|---|
| `README.md` | 本索引与冻结表 |
| `provenance.json` | 脚本级冻结：git HEAD、输入 SHA-256、协议、每个 run 状态/attempts |
| `SHA256SUMS` | 本目录内全部文件的 SHA-256（不含自身） |
| `analysis/` | 官方四项矩阵、metrics、逐发 trace（主控生成） |
| `OUT/<mode>_<phase>/` 或 `evidence/<mode>_<phase>/` | 每个会话的完整证据（run_summary/run.json/scores/面板 PNG/录屏/config 副本/provenance） |
| `stability/` | P0 回归、崩溃统计、core 回溯（若有） |
| `demo/` | 面板拼图/对比图（可选） |
| `videos/` | X11 录屏汇总（可选；`--record` 产物在会话目录内） |
| `_manifest.json` | 文件清单（可选，与 SHA256SUMS 二选一或并用） |

**SHA256SUMS 生成/校验**（在证据包根目录执行）：

```bash
find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum -c SHA256SUMS
```

说明：① 脚本会在复测结束时自动生成；之后若追加/修改任何文件（例如补写报告、重算矩阵），
必须重新生成，否则校验失败；② `SHA256SUMS` 覆盖面板 PNG/JSON/录屏，不覆盖仓库其它目录；
③ 冻结输入的哈希以 `provenance.json` 的 `inputs` 为准（含仓库外权重路径）。

## 7. 复跑命令

```bash
# 默认：两模式 × 3 会话（near/far/motion）= 四项，2×20 s
bash scripts/run_final_acceptance_20261127.sh /tmp/rm_final_acceptance_20261127

# 只用 opencv 线（正式计分推荐）；或拆成单项会话复跑
MODES="opencv" bash scripts/run_final_acceptance_20261127.sh OUT1
PHASES="near far translation rotation" bash scripts/run_final_acceptance_20261127.sh OUT2

# 先校验输入与哈希（不启动仿真器）
DRY_RUN=1 bash scripts/run_final_acceptance_20261127.sh /tmp/rm_final_dryrun
```

注意：闭环测量必须由主控统一执行（X11/GPU 串行、计分期间不人工干预）；本目录骨架由
W8 文档任务创建，**不得在未实际测量时抢先填写数字**。
