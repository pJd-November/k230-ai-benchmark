# 钢球100张精度差异诊断：第一轮

2026-12-06核验：模拟器已完成100/100，paired_predictions.jsonl包含100条，summary状态ok。本轮不修改模型、验证集或阈值，不测量板端速度。

## 对照结果

| 条件 | mAP50 | mAP50-95 |
|---|---:|---:|
| 历史ONNX参考 | 86.6341% | 55.9121% |
| 同一参考结果，仅xywh取整 | 86.5508% | 55.7558% |
| 取整并将score保留6位小数 | 86.5508% | 55.7558% |
| 新跑ONNX，相同输入与PC后处理 | 86.6341% | 55.9121% |
| kmodel模拟器，相同图像张量与PC后处理 | 80.0538% | 40.6434% |
| 模拟器结果，xywh取整及score保留6位 | 80.1240% | 40.3766% |
| 历史K230实机，固件Ai2d与aidemo后处理 | 77.8809% | 36.6651% |

PC输入先统一生成RGB、top_left letterbox、padding114的uint8 NCHW张量。模拟器接收uint8，ONNX接收同一张量转float32并除255；kmodel内部已有对应归一化。两者均使用项目的同一decode/NMS函数。置信度收集0.001、NMS IoU0.7、最多300个框；Precision/Recall报告阈值0.25。100张共有881个标注目标。

## 可以得到的结论

- 对历史ONNX框在NMS之后取整，mAP50-95仅下降0.1564个百分点。score保留6位在该对照中没有额外改变汇总指标。不能用这一步解释19.2470个百分点的历史板端差距。
- 统一PC输入和后处理后，ONNX与kmodel模拟器仍相差15.2687个百分点。这把主要排查方向收窄到编译/量化/模拟器执行链路，而不是仅由板端框坐标取整造成。
- 模拟器浮点框与历史实机还差3.9783个百分点；模拟器框取整后仍差3.7115个百分点。Ai2d插值、固件aidemo解码/NMS、其他取整位置和执行后端都还没有被隔离。
- 这不是可相加的因果分解。不能把15.2687全部称为纯量化损失，也不能给剩余差异分配确定原因。取整实验只隔离最终输出坐标序列化，不覆盖固件内部坐标处理。

## 复现

需要本地完整100张验证图、标注、历史结果和nncase 2.9.0工具链；它们不会因本次文档发布而全部上传。3张公开示例不等于该100张实验。

```powershell
python scripts/diagnose_accuracy.py experiments/steel_ball_yolov8_int8.json --board runs/steel-ball-yolov8-320-int8_20260915_191305_239665/board/results.jsonl --reference runs/steel-ball-yolov8-320-int8_20260915_191305_239665/reference/results.jsonl --model artifacts/steel-ball-yolov8-320-int8-top-left/steel-ball-yolov8-320-int8.kmodel --output runs/accuracy_diagnosis_new --simulate
```

输出目录必须不存在。省略 `--simulate` 仅做取整实验。模拟器较慢，程序每10张输出一次进度；它没有板端实时性能意义。结果包含配置/模型/历史结果以及每张图和标签的哈希；逐图预测保存在本地，不作为本轮公开附件。

工具版本：nncase2.9.0、ONNX Runtime1.18.1、NumPy1.26.4。

- ONNX SHA256：`4B28BCEA323EC7A5C2178BBB263068DDE3839AC2082254A6D827C08768DF6D15`
- kmodel SHA256：`208A72D62523E30EA05E38434C0B3ABB7D2441AB3A08A1CE9C169B62D4AC70AE`
- 历史板端JSONL SHA256：`E310833A1688AC3D4D3559F9DB75DC3D507F4233FB52675D3148BEA39D3B0DE4`
- 历史参考JSONL SHA256：`4220FE28D449254CB1D7321461DB7C09553ADDF16F2863198EBAA847DEBC1FED`

## 下一轮

3张图的实机张量对照现已完成，见[第二轮诊断](stage_diagnosis.md)。发现读图RGB565位截断特征；同一板端输入下模拟器与KPU原始输出完全一致。该小样本结论不替代100张正式对比。

先在少量固定图片上对照板端与PC实际预处理张量，并保存板端原始输出供同一PC后处理解码。这样可区分预处理和后处理影响。随后按quantization_plan.md比较校准集数量与种子；所有方案仍使用固定100张验证集，不改阈值来制造提升。
