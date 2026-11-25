# 历史面板考核证据

28 条 Round 7 原始面板和早一批 16 条面板已逐条重算。DPS 为面板有效伤害除以实际计分窗口秒数。核对场景和计分槽位、运行内顺序、窗口边界、导出次数、YAML/TOML 快照哈希及退出码。较早计分工具和跟踪 YAML 已在归档路径找到同哈希文件。较早会话的其他原路径版本状态见来源核验字段。 [面板 CSV](audit/historical-panels.csv) · [会话和来源 JSON](course-evidence.json) · [较早文件归档核验](older-provenance-crosscheck.json) · [原始考试规则](/home/minsu/桌面/总结与考核.md)

## 版本匹配与证据覆盖

“覆盖”要求本机应用版本和默认跟踪 YAML 一致、归档场景有效、同项有两次完整面板导出。退出异常有单独的原始记录，现场对退出异常及测试场景的最终判定待考核结果。

| 项目 | 权重 | OpenCV 本地 DPS 原值（显示 2 位） | OpenCV 匹配两次取高 | Hybrid 本地 DPS 原值（显示 2 位） | Hybrid 匹配两次取高 |
| --- | ---: | --- | ---: | --- | ---: |
| 近静止 | 20 | 89.88，仅一次。另有较早二进制 89.40／89.48 | 缺当前第 2 次 | 缺当前版本两次 | 缺 |
| 远静止 | 20 | 89.90／89.89，两次均来自较早 YAML | 缺当前 YAML 两次 | 57.11／73.01 | 73.01 |
| 中距平移 | 25 | 50.17／66.55 | 66.55 | 61.09／46.73 | 61.09 |
| 中距旋转 | 35 | 22.85／23.84 | 23.84 | 23.84／20.86 | 23.84 |

OpenCV 覆盖 **2/4 项，60 分权重**。Hybrid 覆盖 **3/4 项，80 分权重**。这两个数值是证据覆盖权重。正式量化分需等现场四项各自两次取高的正式成绩，以及同场各项第 90 百分位。公式为各项权重乘以 `min(本队现场 DPS / 同场 P90, 1)` 后求和。 [当前版本对应记录](course-evidence.json)

## 同环境冻结对照

每组比较核对同一 Daedalus、场景配置、仿真 YAML 和窗口协议。基线、候选的应用和跟踪版本身份保留在 JSON。用未舍入面板计算比例，表内显示两次记录与两次取高。

| 线与项目 | 冻结基线两次 | 候选两次 | 两次取高的变化 |
| --- | ---: | ---: | --- |
| OpenCV 平移 | 35.79／38.25 | 50.17／66.55 | 38.25 → 66.55，+74.01% |
| OpenCV 旋转 | 22.87／14.40 | 22.85／23.84 | 22.87 → 23.84，+4.27% |
| Hybrid 平移 | 37.25／35.76 | 61.09／46.73 | 37.25 → 61.09，+64.03% |
| Hybrid 旋转 | 21.86／17.88 | 23.84／20.86 | 21.86 → 23.84，+9.08% |

OpenCV 新平移两次相差 16.39 DPS。旋转每组样本仅 2 次，+4.27% 只描述本次两次取高对照。Hybrid 远静止归档冻住的两次为 85.00／71.52，当前这两次均低于冻结较好值 85.00。 [冻结对照逐次记录](audit/historical-panels.csv)

## 退出异常

Round 7 所选 10 个完整会话 **8 个** Daedalus 原始退出码为 **−6（SIGABRT）**，另 2 个为 0。早一批另有 4/6 个 −6。对应窗口停止后有面板导出动作和完整原始面板，部分会话的关闭日志有内存分配器异常。可核实面板数值和导出顺序，现有记录不足以从这些日志定位根因。6 次新测被动观察都通过，历史完整会话故障仍待确认。 [原始退出码索引](audit/historical-exits.csv) · [统计](audit/exit-counts.json) · [异常原日志示例](../../experiments/round7/final_coast_20/motion_opencv_new/simulator.log)

## 课程材料

| 周次 | 可打开的交付入口 | 本机核验 |
| --- | --- | --- |
| 第二讲 | [提交清单](../week02/WEEK2_SUBMISSION_CHECKLIST.md) · [主录像](../week02/week2_io_demo.mp4) | 索引所列主录像另行完整解码。Round 8 核过的操作版也再次解码 |
| 第三讲 | [课程索引](../../../week3/week3_submission/README.md) · [录像](../../../week3/week3_submission/01_recording/armor_tracking_demo.mp4) · [权重及验证](../../../week3/week3_submission/03_improved_pose/verification.json) | 录像完整解码，best/last 哈希相符。[推理图](../../../week3/week3_submission/03_improved_pose/inference/inference_visualization.png) · [损失曲线](../../../week3/week3_submission/03_improved_pose/curves/loss_curve.png) · [mAP 曲线](../../../week3/week3_submission/03_improved_pose/curves/map_curve.png) |
| 第四讲 | [提交清单](../lesson04_ready/submission_checklist.md) · [录像](../lesson04_ready/lesson04_demo.mp4) | 清单 10 项哈希和大小相符，代码压缩包 CRC 通过，录像完整解码 |
| 第五讲 | [最终提交索引](../week05/README.md) · [验收记录](../week05/final_20261121/acceptance_report.md) | 清单 15 项核验通过，静止与运动两段录像均完整解码 |

课程平台收件缺可核对的回执，状态为待确认。 [总材料入口](../README.md) · [复验视频帧数与哈希](course-evidence.json) · [第二讲索引录像的单独核验](version-manifest.json)
