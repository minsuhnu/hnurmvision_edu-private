# 双线离线性能与考核证据复验

2026-11-25。主工程 `379eafd`，独立模型工程 `506acec` 加本轮离线改动。原部署权重与在线处理链的文件哈希保持一致。 [输入版本清单](manifest.json)

## 离线性能

| 设备 | 基线后两轮中位耗时 | 复用后两轮中位耗时 | 2,016 条逐帧对照 | 判定 |
| --- | ---: | ---: | ---: | --- |
| CPU | 55.81 s | 40.19 s | 0 条差异 | **已验收。** 耗时降低 28.0%，两轮均快于基线最快的后续轮次。 |
| CUDA | 33.68 s | 18.62 s | 7 条差异 | **复用未通过验收。** 实验保留，交付入口只允许 CPU 使用复用。 |

每轮含固定的 48 张 JPEG、七组条件和两个后端，每个设备基线与候选各三轮。CPU 基线每轮约花 15.4 秒重复生成输入，复用省去了后续两轮的这段时间。CPU 两组首轮约 55 秒。取三轮后续帧检测 p95 的中位数，CPU 基线的 OpenCV 约 3.24 ms，Hybrid 约 212 ms。CUDA 的 Hybrid 约 29.95 ms，包含等待已同步返回的推理结果。这些是离线测量。CUDA 基线内部也出现 5 条逐帧差异，且这次对照首轮已经出现差异。输入哈希和汇总计数一致，现有数据无法把差异归因于复用。 [CPU 对照](cpu_comparison.json) · [CUDA 对照](cuda_comparison.json) · [负结果对应的候选补丁](candidate_experiment.patch)

## 数据和被动相机

- 2,560 张数据全部解码。341 对相似候选涉及 229 张训练图和 118 张验证图，未见跨集合完全相同的解码像素，源目录未提供可确认的采集序列 ID。CUDA 的局部暗化组中两线都定位 48/48，Hybrid 编号正确 23、未确认 25、错号 0。原始 PNG 的局部暗化组另报为正确 21、未确认 27。 [数据覆盖和 PNG 回放](dataset_audit/summary.json) · [JPEG 回放基线](baseline-cuda/summary.json) · [同帧演示](demo/result.json)
- 使用 `target/release/daedalus` 的 `576ab07b` 构建，关闭自动控制。六次被动观察在暂停恢复后 **28.7–35.5 ms** 收到首个新帧，五次正常退出、一次 `SIGSEGV`。带新增诊断的三次复验均正常退出，另有一条较旧的时间戳被记录。历史计分进程五次 `SIGABRT` 仍未关闭。被动异常日志和正常日志都出现音频告警，且没有可定位的调用栈，无法确认与历史异常同源。 [初次三轮](camera/summary.json) · [诊断复验](camera_diagnostics/summary.json)

## 考核证据

| 项目和权重 | 当前 OpenCV 本地记录 | 当前 Hybrid 本地记录 |
| --- | --- | --- |
| 近静止 20 | 89.88，仅一次 | 缺 |
| 远静止 20 | 89.90／89.89，使用较早 YAML | 57.11／73.01 |
| 中距平移 25 | 50.17／66.55 | 61.09／46.73 |
| 中距旋转 35 | 22.85／23.84 | 23.84／20.86 |

重新核验 Round 7 选定的 28 次原始面板、旧轮 16 次及五段作业录像。按同环境冻结对照两次取高，平移提升 OpenCV 74.0%、Hybrid 64.0%，旋转提升 4.3%、9.1%。现场参考 DPS、提交回执和答辩仍待确认。隔离构建启用两组 CMake 测试后 **3/3 通过**。纯净 Git 检出仍缺当前本机的第四讲 PnP 和第五讲测试源文件。 [计分和交付核验](course_evidence.json) · [CTest 输出](ctest.txt)

## 复现入口

- 离线 A/B 使用[独立模型工程的基准说明](../../../hnurmvision_edu-model/README.md#测量离线回放耗时)。每个设备的 `summary.json`、`timings.jsonl` 和 `cases.csv` 保留三轮数据。CUDA 后续复验按轮生成输入，缓存实验补丁封存供比较。
- 相机复验在加载本机 ROS 2 和项目接口环境后，使用 `experiments/camera_lifecycle.py` 的 `--observer-mode --seconds 4 --repeats 3`，并显式传入 `--binary simulation/simulator/target/release/daedalus`。每次使用新输出目录。
- 作业及历史计分使用 `experiments/audit_course_evidence.py --round7 experiments/round7`，并传入 `--assessment`、`--week3` 和新 `--out`。现用入口、源代码及原始记录的哈希见 [manifest.json](manifest.json)。
