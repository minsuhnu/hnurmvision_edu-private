# 答辩提纲 · 双线视觉

1. **同一张 B4 图。** OpenCV 主展示四角，几何评分 0.948。切到 Hybrid，沿用同一几何框，Pose 给出数字 4，模型分数 0.655，蓝色来自灯条。 [OpenCV 图](../round8_20261125/demo/opencv/1.png) · [Hybrid 图](../round8_20261125/demo/hybrid/1.png)
2. **背景灯多框。** 参考中心仍能定位，48 帧里每线有 96 个候选落在两块背景计数区域。图上标出区域和候选中心。 [背景灯](audit/background-centers.png)
3. **局部暗化。** 固定 20 ms 时间轴，Hybrid 仍定位 48/48，编号正确 19、未确认 29、错号 0。 [unknown 示例](audit/shadow-unknown.png)
4. **纯 Pose 后续方向。** 用独立实拍验证图展示框、四角、B4 和模型分数 0.8195，然后展示历史仿真漏检。后续评价分别记录定位成功分母和定位成功后的编号结果。 [独立推理](../../../week3/week3_submission/03_improved_pose/inference/inference_visualization.png) · [历史仿真漏检](../../../week3/week3_submission/04_dual_runtime/pose_simulator_preview.png)

| 指标 | 台上报哪个数 |
| --- | --- |
| 视觉回放 | OpenCV 原图定位 48/48。Hybrid 原图编号正确 48/48，暗化例保留 unknown。 |
| 离线耗时 | Round 9 CUDA 批次后续帧检测 p50/p95，OpenCV 2.98/3.43 ms，Hybrid 3.13/29.58 ms。复用缩短整批准备时间，逐帧导出一致。 |
| 历史计分 | OpenCV 平移 35.79/38.25 → 50.17/66.55，取高 +74.0%。旋转 22.87/14.40 → 22.85/23.84，取高 +4.3%。保留平移波动和旋转每组仅两次的限制。 |
| 现场状态 | 匹配历史记录的覆盖权重为 OpenCV 60、Hybrid 80。正式量化等现场四项和各项同场 P90。 |

收尾展示一次失败的独立标牌对照。饱和度门槛把亮条组额外候选从 62 降到 0，却引入了褪色标牌的漏检，整组定位从 302/360 降到 280/360。问到稳定性时，报 6 次被动观察正常关窗，历史 8/10 次完整会话 SIGABRT 仍待定位。 [实验反例](signs/samples/washed-out.png) · [考核证据](assessment.md)
