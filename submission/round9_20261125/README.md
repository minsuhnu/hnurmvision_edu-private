# 双线模型完整性与 CUDA 离线复验

2026-11-25。独立模型工程以 `506acec` 为基线，主工程为 `379eafd`。本轮修改独立离线回放和核验工具。 [版本及文件哈希](manifest.json)

## CUDA 复用通过逐帧验收

Hybrid 之前按执行时钟给编号缓存计时。离线回放新增显式帧间隔，可为各轮提供相同的图像时间戳。本轮固定 **20 ms**，模型和测试输入相同，每个片段仍是独立进程。真实耗时继续以墙钟测量。保留旧的默认墙钟回放。

| 核验项 | 结果 |
| --- | --- |
| CUDA 基线与复用，各三轮 | 48 张源图、七组条件、两个后端，**2,016／2,016 条候选与编号完全一致**，每套实验内部三轮也一致 |
| CUDA 后两轮墙钟中位数 | **33.63 s → 18.52 s，缩短 44.9%**，省去后两轮重复生成文件的时间 |
| CUDA Hybrid 后续帧检测 p95 | 基线 **29.58 ms**，复用 **30.18 ms**，为三轮各自 p95 的中位数 |
| CPU 默认回放 | 本轮基线与候选 **288／288 条一致**。本轮基线的 288 条原图记录也与上一轮相同 |

固定 20 ms 条件下，CUDA 原图组两线定位 48/48，Hybrid 编号 48/48。局部暗化组两线仍定位 48/48，Hybrid 编号正确 19、未确认 29、错号 0。这个编号结果对应固定时间轴，早期墙钟回放的 23/48 来自不同时间口径。 [CUDA 对照](cuda_comparison.json) · [CPU 对照](cpu_comparison.json)

## 模型包完整性及被动相机

- 从包含源码、两份权重和样图的 73 文件快照重新构建。ONNX 和 PyTorch 权重与既有 SHA-256 均相符，CUDA 工作进程也报告相同 PyTorch 权重哈希。隔离构建的 CPU CTest 校验包内权重，并运行两个后端。篡改权重、非法间隔及不同时间轴混比均被拒绝。 [文件清单](clean_package_manifest.json) · [构建测试](ctest.txt) · [反向测试](negative_checks.txt)
- 同一版本 Daedalus 被动观察三次，暂停后首个新帧为 **29.3–35.3 ms**，三次均正常退出。上轮被动观察曾有一次 `SIGSEGV`，历史计分退出也曾有 `SIGABRT`，这些故障的根因仍未确认。 [被动观察报告](camera/summary.json) · [上轮故障记录](../round8_20261125/camera/summary.json)

复现入口见 [独立模型项目说明](../../../hnurmvision_edu-model/README.md#测量离线回放耗时)。CUDA 基线和复用均使用 `--device cuda --all-conditions --rounds 3 --frame-interval-ms 20`，仅复用组追加 `--reuse-prepared`。分别保存至新目录后，用 `scripts/compare_benchmarks.py` 比较。
