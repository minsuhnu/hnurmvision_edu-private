# Part2A 自瞄优化交付包（2026-11-24）

本目录是二阶段自瞄优化的交付证据索引。所有数字均来自 Daedalus/Bevy 教学仿真器的**计分面板**（DPS 口径），
每次 attempt 的面板截图、完整日志与配置快照保存在 `experiments/final_20261124_2045/`（仓库内）。

## 目录

| 路径 | 内容 |
|---|---|
| `report.md` | 优化总报告（问题定位/改动清单/实验数据/失败实验/复现/局限） |
| `configs/` | 最终冻结的输入配置（simulation.yaml / lesson05_tracking.yaml / lesson04_lamp_meshes.json） |
| `SHA256SUMS` | 最终训练二进制、配置、源码快照的 sha256 |
| `source/` | 交付源码快照（src/lessons/include/io/configs/scripts/experiments 工具） |
| `final_matrix.md` | 最终验收矩阵（随最终 run 生成） |
| `nn_report.md` / `far_report.md` | 神经网络后端、远距离外参两条支线的详细报告（来自 experiments/staging） |

## 最终冻结产物

- 训练二进制：`training` sha256 `c1e3cb85bd4de44587c491e56da282a03ae2b77c8a6b31b1a1f4d1902ec3004f`
  （原始位置：/home/minsu/RM/frozen/final_20261124_2045/training）
- 构建：`cmake -S . -B build-final -DCMAKE_BUILD_TYPE=Release -DBUILD_LESSON04_PNP_TEST=ON -DBUILD_LESSON05_TEST=ON -DPython3_EXECUTABLE=/usr/bin/python3 && cmake --build build-final -j8`
- CTest：3/3 通过。

## 复现

```bash
source /opt/ros/humble/setup.bash && source simulation/install_interfaces/setup.bash
bash experiments/run.sh --out /tmp/repro_3m --scenes static,translation,rotation --seconds 20 --attempts 2 \
  --binary /home/minsu/RM/frozen/final_20261124_2045/training \
  --tracking /home/minsu/RM/frozen/final_20261124_2045/configs/lesson05_tracking.yaml \
  --sim-yaml /home/minsu/RM/frozen/final_20261124_2045/configs/simulation.yaml --lock
python3 experiments/analyze_run.py /tmp/repro_3m --out /tmp/repro_3m_analysis
```

## 安全边界

- 只做仿真；不连接/控制真实机器人或发射器。
- 在线控制路径不使用仿真真值（/tf GT 仅由被动 logger 记录，用于离线评估）。
- 无效时间戳、PnP 无解、状态失锁、速度不可信、目标距离非法时 fail-closed（不发射）。
