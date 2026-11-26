# 门诊断配对（v1/v2 门提示词）

门帧 5 张 × 2 轮 × 2 版提示词 = 20 条记录。模型 DeepSeek-V4.1-Flash-1017-Event，温度 0。清单与真值来源见 v2_door_manifest.csv。

## 逐帧判定矩阵

| 帧 | 真值来源 | v1 r1 | v1 r2 | v2 r1 | v2 r2 |
|---|---|---|---|---|---|
| 000964 | 官方 door=开 | normal | normal | normal | normal |
| 008195 | 官方 door=开（人工确认证据清晰） | normal | unknown | normal | normal |
| 104962 | 仅人工=关（与 964 非同门） | normal | normal | normal | normal |
| 036111 | 官方 door=开（远景 ~40x90） | normal | normal | **unknown** | anomaly |
| 007847 | 官方 door=开（极远 18x55） | unknown | unknown | unknown | normal |

- 双轮一致：v1 4/5，v2 3/5。
- 开关门正例（964、008195）：两版均报"门扇与门框贴合、关闭"。008195 的门扇外伸证据人工可辨，模型仍断言贴合。
- 弃权纪律：v2 在 036111 r1、007847 r1 正确弃权并说明缺少哪类证据；v1 对 036111 两轮都给出确定关闭。
- 104962（关闭白门负例）：两版均判正常，未误报开启。
- spark-x2.6 探针：网关接口不接收图片（返回"图像内容不可读"），无法作为门检测的替代模型。

## 结论

1. v2 门提示词的"证据不足即弃权"规则生效，修复了 036111 的确定错误。
2. 开门漏检在 v1/v2 下均存在，属于模型视觉能力限制而非提示词规则问题：模型在开门帧上断言了不存在的"贴合"证据。
3. 温度 0 下推理模型仍有轮间波动（036111 v2 r2 由弃权翻为开启），门的单轮判定不可靠。
4. 汇报口径保持：**同门开合敏感性未验证**；已定位为本模型在这些场景上无法可靠识别开门。后续可试：门提示词 v3（角度/外伸几何线索）、固定近距机位、或换有视觉能力的模型。

## 运行记录

- v1：runs/corridors_v2door_v1_20261126/
- v2：runs/corridors_v2door_v2_20261126/
- 清单：数据/HazardsAndRobots/Corridors/v2dev/v2_door_manifest.csv
- 协议：数据/HazardsAndRobots/Corridors/protocol_v2_door.json
