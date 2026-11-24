# Part2A 自瞄优化交付包（2026-11-24）

本目录是二阶段自瞄优化（双线：OpenCV + 神经网络）的交付证据索引。所有数字均来自 Daedalus/Bevy
教学仿真器的**计分面板**（DPS 口径），每次 attempt 的面板截图、完整日志与配置快照保存在仓库内
`experiments/final_20261124_2045/`。只做仿真，不连接真实机器人；在线控制不使用仿真真值。

## 最终结果（冻结二进制 818f0cc7，每场景 2 attempts×20 s ×2 session，off_target 全部为 0）

| 场景 | 优化前（冻结基线） | 最终 | 说明 |
|---|---|---|---|
| 静止 3 m | 100%，DPS 88.4–89.4 | **100%，DPS 88.9–89.9** | 无回归 |
| 平移 3 m | 92.8–93.3%，DPS 76.5–78.0 | 89.2–96.4%，DPS 70.0–80.0 | session 方差 4–7pp；A/B 曾达 97–99%/83.4 |
| 旋转 3 m | 42–48%，DPS 16.4–18.9（mean 18.3） | 29.6–39.8%，DPS 16.9–25.3（mean **20.9**，+14%） | 发射量 +40%、TEMP_LOST 45%→1–2%，命中率下降（以量补精度） |
| 静止 4.5 m | **0 命中**（弹着全打靶前课桌） | **97.2–100%，DPS 85.9–88.5** | 相机/枪口外参修正 |
| 静止 6 m | **0 发射**（检测门限失效） | **96.5–97.9%，DPS 67.5–68.0** | 细灯条兜底（连续空检门控） |
| hybrid（NN）3 m | 平移 **0 发射/0 命中**；static 100% | static 100%、translation **98.2%**（DPS 83.5/82.4）、rotation **41.4–46.5%**（DPS 26.3–29.3） | 神经网络后端修复，达到/优于同 session OpenCV |

## 目录

| 路径 | 内容 |
|---|---|
| `report.md` | 优化总报告（问题定位/改动清单/实验数据/失败实验/复现/局限） |
| `nn_report.md` | 神经网络 hybrid 后端根因与修复报告（网络队伍色判错 + context 过紧 + 多尺度/颜色融合/回退） |
| `far_report.md` | 远距离静止靶根因报告（相机→枪口外参标定 + 细灯条检测兜底） |
| `configs/` | 最终冻结输入配置（simulation.yaml / lesson05_tracking.yaml / lesson04_lamp_meshes.json） |
| `SHA256SUMS` | 最终训练二进制、配置、源码快照 sha256 |
| `source/` | 交付源码快照（src/lessons/include/io/configs/scripts/experiments 工具） |
| `media/` | 演示录屏（旋转靶、平移+静止靶，20 fps H.264）与计分面板截图 |
| `final_report.md` / `final_checks.md` | 最终验收矩阵汇总与自动检查清单（由 experiments/final_report.py、final_checks.py 生成） |

## 冻结产物

- 训练二进制 sha256：`818f0cc71b21b02d3aef4bdb7592d5677552227353735558bf62bbe43f03b691`
- 构建：`source /opt/ros/humble/setup.bash && source simulation/install_interfaces/setup.bash`；
  `cmake -S . -B build-final -DCMAKE_BUILD_TYPE=Release -DBUILD_LESSON04_PNP_TEST=ON -DBUILD_LESSON05_TEST=ON -DPython3_EXECUTABLE=/usr/bin/python3 && cmake --build build-final -j8`
- CTest：3/3 通过（lesson04 PnP / lesson04 跟踪 / lesson05 弹道与火控）。

## 复现

```bash
bash experiments/run.sh --out /tmp/repro_3m --scenes static,translation,rotation --seconds 20 --attempts 2 \
  --binary /home/minsu/RM/frozen/final_20261124_2045/training \
  --tracking /home/minsu/RM/frozen/final_20261124_2045/configs/lesson05_tracking.yaml \
  --sim-yaml /home/minsu/RM/frozen/final_20261124_2045/configs/simulation.yaml --lock
# 远距离：
bash experiments/run.sh --out /tmp/repro_6m --scenes static --seconds 20 --attempts 2 \
  --binary /home/minsu/RM/frozen/final_20261124_2045/training \
  --tracking /home/minsu/RM/frozen/final_20261124_2045/configs/lesson05_tracking.yaml \
  --sim-yaml /home/minsu/RM/frozen/final_20261124_2045/configs/simulation.yaml \
  --sim-set training.targets_x=-5.0 --lock
# NN 后端（需 CUDA pose worker）：
bash experiments/run.sh --out /tmp/repro_hyb --scenes static,translation,rotation --seconds 20 --attempts 2 \
  --detector hybrid --binary /home/minsu/RM/frozen/final_20261124_2045/training --lock
python3 experiments/analyze_run.py /tmp/repro_3m --out /tmp/repro_3m_analysis
```

## 安全边界

- 只做仿真；不连接/控制真实机器人或发射器。默认配置 `allow_fire: false`，验收脚本使用独立仿真副本打开模拟开火。
- 在线控制路径不使用仿真真值（/tf GT 仅由被动 logger 记录，用于离线评估）。
- 无效时间戳、PnP 无解、状态失锁、速度不可信、目标距离非法时 fail-closed（不发射）。
