# Round 12 证据包：P1/P2 工程落地（含未达标项）

## 状态

| 项 | 状态 | 证据 |
| --- | --- | --- |
| P1.6 旋转整车状态/相位 | **未达标，未合并** | 三条路线均复测低于/不优于基线；见报告第 1 节、`ablations/lateral_sinusoid/` |
| P1.7 静止/平移低分兜底 | 完成 | `ablations/coast80/`、`coast120/`；默认保留 100 ms |
| P1.8 开火率/云台 settle | 完成诊断；无安全增益 | `diagnostics/*_fire.json`；fire 0.018 反例在 `ablations/fire018/` |
| P1.9 Hybrid 光照/CPU 兜底 | 代码完成；CPU 实测；CLAHE 未 A/B | `scripts/run_realtime.sh --device cpu`；`cpu/benchmark.txt` |
| P2.10 弹道/延迟 | 完成代码+测试+诊断 | `solve_ballistic_drag`；`diagnostics/*_latency.json` |
| P2.11 角点抖动/PnP | 完成抖动诊断；IPPE/迭代对照未做 | `diagnostics/*_jitter.json` |
| P2.12 数据质量硬例 | 完成 CPU 硬例回放 | `hardcases/summary.json` |
| P2.13 推理加速 | CPU 回退/预算/缓存；TensorRT/OpenVINO 未做 | `cpu/benchmark.txt` |

## 最终矩阵

见 [`matrix.md`](matrix.md) / [`matrix.json`](matrix.json)。默认配置相对 Round 11 基线的差异在旋转单次 session 方差内，**不宣称稳定 DPS 提升**。

## 复现

```bash
cd /home/minsu/RM/hnurmvision_edu
bash scripts/build_training.sh
ctest --test-dir build --output-on-failure
# 官方四项（默认 GPU/NPU 路径）
bash experiments/run_assessment.sh /home/minsu/RM/round12_repro_$(date +%H%M)
# CPU 回退
bash scripts/run_realtime.sh --mode hybrid --device cpu --fire
# 诊断
python3 experiments/round12_latency.py <run>/opencv_motion
python3 experiments/round12_fire_rate.py <run>/opencv_motion
python3 experiments/round12_jitter.py <run>/opencv_motion
# 硬例（CPU replay 在独立模型仓库）
python3 experiments/round12_hardcases.py \
  /home/minsu/RM/hnurmvision_edu-model/build/replay \
  /home/minsu/RM/round12_hardcases \
  --pose-model /home/minsu/RM/hnurmvision_edu-model/models/armor_pose_640.onnx
```
