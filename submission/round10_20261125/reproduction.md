# 版本与复现

## 本机入口

从两个现有仓库和课程材料的本地布局复验。第二个参数使用已有、能导入 OpenCV 4.11.0 的 Python 环境。

```bash
cd /home/minsu/RM/hnurmvision_edu
new_output=$(mktemp -d)
bash submission/round10_20261125/reproduce.sh \
  "$new_output/evidence" /home/minsu/miniforge3/envs/rm-vision/bin/python
```

入口依次执行被动相机观察、历史归档复算、输入编码核验和普通标牌实验。标牌脚本复制到新临时目录后进行 Python 语法编译和执行。复验时独立标牌需要系统 Python、OpenCV、NumPy、Pillow 和清单所列字体。被动观察使用本机 ROS 2 Humble、项目接口环境、Xephyr、xinput、xdpyinfo 和已有仿真资产。归档 PNG 字节校验使用 OpenCV 4.11.0。 [本机依赖版本](host-versions.txt) · [Daedalus 动态依赖](observer-ldd.txt) · [源码和依赖路径及哈希](version-manifest.json)

## 启动解析与快照

| 对象 | 现场前本机核验 |
| --- | --- |
| 主仓库源码 | `379eafde3a8d816039db0fe2b9beaa59a9f8408c`，带已存在的本地改动 |
| 独立模型源码 | `506acecf1391b26fc260e8ec344402bb2059d7bc`，带已存在的本地改动 |
| 常规仿真入口 | 默认解析到 `simulation/simulator/bin/daedalus`，SHA-256 `8bfd9499…d2725d` |
| 历史计分工具 | 解析到 `simulation/simulator/target/release/daedalus`，SHA-256 `576ab07b…b2b6a` |
| 本轮被动演示和复验 | 始终显式选择上述 release 路径与探针生成的同一份实际 TOML，SHA-256 `293ed4a3…391d`。输入哈希在两批运行各自的开始与结束一致 |
| 应用和 YAML | 本机应用 SHA-256 `d5163123…beadc` 与当前 YAML `01d478d8…6a3f` 仅用于识别已有面板版本 |
| 离线模型包 | 现用 `build/replay` 哈希 `d0ad1ff8…e9d60`。Round 9 受测 `build/round9-tested/replay` 哈希 `adb0cb6f…d5c`，与归档一致。ONNX 与 PyTorch 权重逐项核对了完整哈希 |

OpenCV 的离线方案无需模型权重。Hybrid 的历史 CPU 归档使用显式 ONNX，CUDA 归档的工作进程报告了显式 PyTorch 权重的同一哈希。源码读取表明可显式提供模型文件。本轮未重新启动课程检测器，现场应用的显式路径启动能力仍待确认。 [Round 9 隔离模型包证据](../round9_20261125/README.md) · [原始 CTest](../round9_20261125/ctest.txt)

## 被动生命周期新测

| 批次 / 冷启动 | 首帧 s | 恢复首个新帧 ms | 恢复后采集 Hz | 关窗至退出 ms | 退出码 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首批 1 | 1.125 | 29.2 | 59.60 | 363.5 | 0 |
| 首批 2 | 0.765 | 27.8 | 59.06 | 360.4 | 0 |
| 首批 3 | 0.704 | 67.0 | 58.64 | 360.5 | 0 |
| 复现 1 | 0.817 | 59.4 | 59.61 | 370.6 | 0 |
| 复现 2 | 0.697 | 64.4 | 59.29 | 355.3 | 0 |
| 复现 3 | 0.669 | 62.6 | 59.53 | 360.2 | 0 |

暂停 1 秒，恢复后以采集时间戳筛掉恢复前的帧。6 轮每轮各筛掉 1 帧，有效帧时间戳严格递增。采集 Hz 来自首尾采集时间戳，接收 Hz 另列在 CSV，恢复延迟用接收侧单调时钟。关窗使用正常 X11 消息；每轮记录独立 PID，两个批次结束后均无此二进制的残留进程。两批恢复延迟有明显差异，保留 67.0 ms 慢样本及复现批次原值。 [首批原始时间戳和仿真日志](passive/runs/) · [首批汇总](audit/observer-summary.csv) · [复现批次](reproduction/observer-summary.csv)

仿真仅运行相机观察模式，独立显示确认键鼠设备和 XTEST 禁用。ROS 2 仅用本机域，探针订阅图像。本轮两个批次均未复现历史关闭故障。Round 8 的被动观察另有一次 SIGSEGV。存档未见可定位的调用栈，本轮没有异常栈可采集。 [输入隔离证据](passive/display-input.txt) · [PID 和退出检查](passive/processes.json) · [Round 8 原始被动记录](../round8_20261125/camera/summary.json)

## 构建证据边界

- 纯 Git 树的两份测试文件路径均缺失。本机已有 `test/lesson04_pnp_test.cpp` 与 `test/lesson05_aiming_test.cpp`，清单记录实际文件哈希。 [Git 树和本机文件核对](host-versions.txt)
- 既有 Round 8 的实际本地快照有 **3/3 CTest 通过**的隔离记录。Round 9 模型包有 **1/1** 的隔离记录。该主工程包含自动瞄准与发射路径，本轮未重建或打包全栈，也未重新执行这些测试。 [历史主工程构建日志](../round8_20261125/test-build.log) · [历史主工程 CTest](../round8_20261125/ctest.txt) · [历史模型构建日志](../round9_20261125/build.log)
- 本轮实际在隔离目录编译检查并执行了标牌脚本。两次最终逐帧 CSV 与汇总 JSON 字节相同。初次开发跑的行顺序不同，排序后逐帧结果相同。 [隔离原始输出](reproduction/signs-isolated.log) · [一致性检查](reproduction/verification.txt)
