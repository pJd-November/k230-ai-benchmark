# v0.4.0 支持范围与依赖说明

这是经过一个真实模型验证的早期版本。已验证组合是 Windows、韦东山K230、CanMV nncase 2.9.0 固件、YOLOv8目标检测、320×320输入。其他模型和固件需要重新适配验证。

## 使用范围

- `doctor`、`validate`、`plan`、`report-demo`可在最小安装环境使用。
- ONNX推理、部署包生成及评测需要 `pip install -e ".[onnx]"`。
- nncase编译环境另见 `windows_e_drive_toolchain.md`；不能仅靠上述pip命令获得完整编译环境。
- 实机自动化必须从完整源码仓库运行。配置文件放在仓库的 `experiments/` 下，辅助脚本和板端程序从仓库读取；目前不支持把wheel单独安装到任意目录后进行实机部署。
- 板端依赖固件提供的 `nncase_runtime`、`libs.Utils` 和 `libs.YOLO`。使用相同芯片但缺少这些库的固件不保证可用。
- 仅支持同尺寸验证图片和 `top_left` letterbox；分类、分割、姿态及实时摄像头评测未验证。
- `run` 接受已有kmodel；编译是单独的 `compile` 命令。`export-onnx`支持可信标准YOLO检测PT，固定opset17、batch1、无图内NMS，并对真实样例验证输出。

## 结果解释

板端当前将部署清单中的模型/图像哈希写入结果，主机据此核对清单一致性。板端没有重新计算实际文件的SHA256，因此这不构成板端文件字节的独立验证。MTP部署检查文件名称和大小。

报告固件字段主要来自板卡配置，Python版本来自运行时；固件字段不是自动探测版本的证明。性能FPS由预处理、KPU推理和后处理平均时间计算，不代表摄像头、显示或SD卡读取的实时帧率。

CI测试在PC上运行，不编译kmodel、不连接板卡，也不代替实机验收。公开样例来自2026-09-15的历史验收，不代表每次发布都重新测试了板卡。

## 许可证与第三方

本仓库自身代码沿用项目元数据中声明的MIT许可证，见根目录LICENSE。第三方软件、模型、固件和数据不因本仓库许可证而获得重新授权。

- nncase及K230/CanMV库来源：https://github.com/kendryte/nncase 和 https://github.com/kendryte/k230_canmv 。按对应版本的上游许可使用。
- YOLO模型导出工具Ultralytics来源：https://github.com/ultralytics/ultralytics 。模型与工具的使用条件应单独核对。
- ONNX Runtime来源：https://github.com/microsoft/onnxruntime 。
- 仓库包含用户授权的钢球小型示例：3张验证图、对应标签、PT/ONNX/kmodel。它不是完整训练数据集；模型的上游使用条件仍需单独核对。固件、CanMV库副本和其余数据不分发，本地 `tmp/` 不提交。

## 已知限制

Windows MTP辅助进程的输出在该阶段结束后统一显示；主机设有进程超时，但Windows已经发起的异步复制未必随辅助进程终止而取消。失败后应检查独立板端目录，不能假定操作已回滚。

每次部署目录会保留，磁盘空间需要用户管理；串口控制会中断当前板端程序，运行后不自动恢复原应用。自动重试、断点续跑、多板MTP选择、量化策略批量对比仍待实现。
