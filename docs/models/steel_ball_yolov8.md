# 钢球YOLOv8模型卡

## 来源

- 训练权重：`models/steel_ball_yolov8_best.pt`
- PT SHA256：`FF6F436D4281E17D0D59F2ED6E230C1B86CEEC8D646739B189F1ABD9013D4BEC`
- PT文件大小：6,197,610 bytes
- 原始ONNX：`models/steel_ball_yolov8_best.onnx`
- 原始ONNX SHA256：`1BE5D2DF91FE92A6E283554F1116BBE205546BAA325F165FADD8E4F4DAB46660`
- 原始ONNX文件大小：12,139,163 bytes
- 部署ONNX：`models/steel_ball_yolov8_deploy_opset17.onnx`
- 部署ONNX SHA256：`4B28BCEA323EC7A5C2178BBB263068DDE3839AC2082254A6D827C08768DF6D15`
- 部署ONNX文件大小：12,112,568 bytes

## 原始ONNX元数据

- Ultralytics：8.4.104
- 任务：目标检测
- 模型头：Detect
- 输入名：`images`
- 输入形状：`1 × 3 × 320 × 320`
- 输入类型：`FLOAT`
- 输出名：`output0`
- 输出形状：`1 × 5 × 2100`
- 输出类型：`FLOAT`
- batch：1
- stride：32
- ONNX IR：10
- ONNX opset：22
- ONNX节点数：231
- 类别：`steel_ball`
- end-to-end：False
- 图内NMS：False
- 导出时启用simplify：True

以上结构已经通过ONNX 1.16.2解析和`onnx.checker.check_model`检查。

## 部署ONNX

使用Ultralytics 8.4.104、PyTorch 2.5.1+cpu从PT权重重新导出，参数如下：

- `imgsz=320`
- `opset=17`
- `dynamic=False`
- `simplify=False`
- `nms=False`
- `device=cpu`

部署模型的输入输出仍为`images: [1,3,320,320] FLOAT`和`output0: [1,5,2100] FLOAT`，ONNX IR为8，节点数为231。

验证结果：

1. ONNX 1.16.2 checker通过；
2. ONNX Runtime 1.18.1 CPU执行器成功创建会话并完成真实验证图推理；
3. 样例图PT与ONNX均检出12个钢球，12个框一对一匹配；最小IoU为0.9889，平均IoU为0.9923，最大坐标差为0.201像素，最大置信度差为0.0053；
4. nncase 2.9.0成功以`target=k230`导入该ONNX。

原始opset 22 ONNX结构本身没有损坏，但ONNX Runtime 1.18.1不支持创建该模型的会话，因此不再作为部署输入。INT8 PTQ和kmodel生成属于下一阶段。

## 数据集

- 训练图片：400张
- 验证图片：100张
- 训练/验证标签目录中各有一个额外的`classes.txt`，正式评测时应忽略。
- 项目内图片：`图片及标签/images/{train,val}`
- 项目内标签：`图片及标签/labels/{train,val}`
- 原始数据配置：`E:/datasets/steel_ball/steel_ball.yaml`

## 首轮基准目标

1. 使用100张训练图片作为INT8量化校准样本。
2. 使用100张验证图片进行ONNX与K230检测结果对齐。
3. 分别统计letterbox、KPU推理、YOLOv8解码/NMS和端到端延迟。
4. 报告量化前后Precision、Recall、mAP50和mAP50:95变化。

## INT8 kmodel

- 文件：`artifacts/steel-ball-yolov8-320-int8/steel-ball-yolov8-320-int8.kmodel`
- nncase/nncase-kpu：2.9.0
- 目标：K230
- 校准集：训练集确定性抽取100张，随机种子42
- 校准方法：KLD
- 输入量化：uint8
- 权重量化：int8
- 文件大小：3,340,592 bytes
- SHA256：`7F49A4DF4854507753E5DD8A3EAE88EE9F558E5137B0049A821CADB334B1440F`
- 输入：`uint8 [1,3,320,320]`
- 输出：`float32 [1,5,2100]`

该文件已通过nncase 2.9.0 Windows Simulator加载，并使用一张真实验证图完成推理；输出张量全部为有限值。Windows模拟器需要能够从`PATH`找到nncase安装目录中的`nncase.simulator.k230.sc.exe`，`kbench inspect-kmodel`会自动处理该进程级PATH设置。

## 真实板卡冒烟测试

- 日期：2026-09-15
- 板卡：韦东山K230
- CanMV：`v1.3-32-g5c8a7fa`，构建日期2025-07-09
- 固件：`CanMV-K230_DONGSHANPI_micropython_local_nncase_v2.9.0.img`
- 测试图：`IMG_1735689696.png`，800×480，标签目标35个
- 参数：置信度0.25、NMS IoU 0.70、预热3次、测量10次
- 结果：25个候选框；纯KPU平均22.441 ms；完整算法链路平均24.847 ms；约40.247 FPS
- 产物：`runs/board_smoke_dongshanpi_20260915/`

该测试已经确认kmodel加载、Ai2d、KPU、YOLOv8后处理、USB CDC回传和结果图保存链路可用。它只使用一张图片和展示阈值，不代表正式召回率或mAP。随后正式评测已将PC与CanMV统一为左上对齐letterbox。

## 100张真实板卡评测

- 日期：2026-09-15
- 正式kmodel：`artifacts/steel-ball-yolov8-320-int8-top-left/steel-ball-yolov8-320-int8.kmodel`
- kmodel SHA256：`208A72D62523E30EA05E38434C0B3ABB7D2441AB3A08A1CE9C169B62D4AC70AE`
- 预处理：RGB、NCHW、0-1归一化编入kmodel、左上对齐letterbox、padding 114
- 完整性：K230 100/100、ONNX Runtime 100/100、未报告失败0
- K230 INT8：Precision 0.6727、Recall 0.7957、mAP50 0.7788、mAP50-95 0.3667
- FP32 ONNX：Precision 0.8275、Recall 0.8661、mAP50 0.8663、mAP50-95 0.5591
- KPU延迟：平均22.375 ms，P95 22.492 ms，P99 22.534 ms
- 算法链路：平均24.922 ms，P95 25.272 ms，P99 25.616 ms，40.126 FPS
- 产物：`runs/steel_ball_k230_batch_top_left_20260915/`

板端相对参考端的mAP50下降0.0875，mAP50-95下降0.1925，说明当前全INT8模型的定位精度损失显著。该差异是在同一图片、同一top-left letterbox、同一置信度收集阈值和同一NMS阈值下计算，下一阶段应优先比较校准集、量化方法和混合精度方案。
