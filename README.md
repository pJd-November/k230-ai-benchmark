# K230端侧AI性能评测框架

面向K230的可复现端侧AI评测工具。目标是把“模型转换、板端运行、精度对齐、性能统计、报告生成”串成一个稳定流程，而不是只打印一次推理FPS。

> 当前阶段：100张真实板卡一键评测闭环（v0.4）。钢球YOLOv8已经完成统一预处理契约、nncase 2.9.0 INT8 kmodel生成、Windows MTP自动部署、USB CDC串口自动启动、韦东山K230批量推理、结果自动回收、ONNX Runtime参考推理、精度/延迟统计和HTML报告。100张验证图全部完成且无未报告失败。

## 架构

```text
ONNX/TFLite + 数据集 + 实验配置
              │
              ▼
       PC端 kbench CLI
       ├─ 配置与版本记录
       ├─ nncase转换
       ├─ ONNX参考推理
       ├─ Windows MTP无损部署/回收
       ├─ USB CDC串口启动/进度监控
       └─ 指标计算与HTML报告
              │
              ▼
       K230 CanMV Runner
       ├─ Ai2d预处理
       ├─ KPU推理
       ├─ 后处理适配器
       └─ JSON Lines结果协议
```

## 快速开始

希望直接使用独立窗口时，可运行 `python -m kbench desktop`，或使用[原生桌面客户端](docs/desktop.md)的Windows便携EXE。它不启动网页服务，指标在原生窗口中查看；推理/编译使用独立配置的Python引擎。

工作站新增[新建项目向导和引擎体检](docs/workstation.md)，支持导入自己的模型/数据并自动生成配置。当前尚不是包含全部AI工具链的免环境安装包。

没有模型时，可从[YOLO数据集模块](docs/dataset.md)开始：检查已有train/val图片和标签、浏览标注框、定位错误、衔接已有LabelImg、导出训练YAML。随后可用[本地训练模块](docs/training.md)和已有可信YOLOv8检测PT训练：独立数据副本、进度指标、正常停止/断点续训，best.pt接入导出；目前仅做了短CPU功能实测，不代表模型精度提升。

Python与AI依赖由用户自备，不再计划内置。工作站聚焦模型转换、USB部署、KPU实机验证和结果分析；RTSP图传已退出客户端主流程，已有[预览实验](docs/preview.md)仅保留命令行入口。

现在可使用[本地图形界面](docs/gui.md)：在已配置环境中运行 `python -m kbench gui`，浏览器打开评测工作台。可选择实验/模型、检查环境、启动预检和完整评测、查看日志与历史报告。没有板卡时可点击内置钢球示例。

界面也支持可信PT导出ONNX及nncase INT8编译，产物自动回到模型选择列表。编译需要自己的训练校准集和匹配工具链；原配置与模型保留，输出存入独立目录。

新电脑/新板卡接入、3张钢球真实样例以及PT导出命令见[逐步复现说明](docs/fresh_setup.md)。量化工作的下一阶段见[量化对比计划](docs/quantization_plan.md)。

精度诊断已发现：所测固件PNG读图输出存在RGB565位截断特征，PC RGB888与板端“转RGB888”并非相同输入。相同板端张量下，3张图的模拟器和KPU原始输出完全一致。详见[100张初步诊断](docs/accuracy_diagnosis.md)及[实机逐阶段对照](docs/stage_diagnosis.md)。当前精度差距不能全部称为量化损失。

首次使用请先阅读[支持范围、已知限制与第三方说明](docs/release_scope.md)。本项目是早期版本，当前实机自动化仅验证了Windows与指定韦东山CanMV固件。历史验收的[示例报告](examples/steel_ball/report.html)和[结构化结果](examples/steel_ball/run_manifest.json)可用于查看输出；HTML下载后用浏览器打开。

建议使用Python 3.10或更高版本：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

以上最小安装支持环境检查、配置校验与示意报告。需要ONNX推理和数据集评测时执行 `python -m pip install -e ".[onnx]"`；运行测试执行 `python -m pip install -e ".[onnx,dev]"` 和 `python -m pytest`。实机部署请保留完整仓库目录结构。仓库包含3张图的钢球小型示例及对应模型；100张完整评测仍需自行准备原始数据。

本项目当前使用独立Conda环境，复现命令为：

```powershell
conda env create --prefix E:\conda-envs\k230bench -f environment.yml
conda activate E:\conda-envs\k230bench
kbench doctor
```

本机项目位置为`E:/...pRoject/K230AI`，环境位置为`E:/conda-envs/k230bench`，Python版本为3.10.20。项目使用英文目录是为了避开Windows下Conda、pip editable和部分AI工具的中文路径编码问题；使用显式`--prefix`可以避免Conda按照默认`envs_dirs`再次把环境创建到C盘。

Windows下的PyTorch CPU wheel、nncase-kpu插件、OpenMP依赖和E盘缓存配置见`docs/windows_e_drive_toolchain.md`。Ultralytics设置目录已重定向到`E:/conda-envs/k230bench/ultralytics-config`，nncase K230插件目录已写入该Conda环境变量。

运行当前已有的命令：

```powershell
kbench doctor
kbench validate experiments\mobilenetv2_int8.json
kbench plan experiments\mobilenetv2_int8.json
kbench validate experiments\steel_ball_yolov8_int8.json
kbench plan experiments\steel_ball_yolov8_int8.json
kbench compile experiments\steel_ball_yolov8_int8.json
kbench inspect-kmodel artifacts\steel-ball-yolov8-320-int8\steel-ball-yolov8-320-int8.kmodel
kbench run experiments\steel_ball_yolov8_int8.json --model artifacts\steel-ball-yolov8-320-int8-top-left\steel-ball-yolov8-320-int8.kmodel
kbench prepare-board experiments\steel_ball_yolov8_int8.json --model artifacts\steel-ball-yolov8-320-int8-top-left\steel-ball-yolov8-320-int8.kmodel --output work\kbench_batch_top_left
kbench reference experiments\steel_ball_yolov8_int8.json --output runs\reference.jsonl
kbench evaluate experiments\steel_ball_yolov8_int8.json --board-jsonl runs\results.jsonl --reference-jsonl runs\reference.jsonl --output-dir runs\steel_ball_eval
kbench report-demo --output runs\demo\report.html
```

未安装项目时，也可以从源码运行：

```powershell
$env:PYTHONPATH = "src"
python -m kbench doctor
```

YAML配置是可选功能：

```powershell
python -m pip install -e ".[yaml]"
```

## 当前命令

- `kbench preflight CONFIG --model MODEL [--board]`：本地检查模型/数据契约；可选板端库、版本字符串、串口与剩余空间检查。`--board`会中断当前板端程序。
- `kbench export-onnx PT --sample IMAGE --output ONNX`：导出可信标准YOLO检测模型并验证真实图片的PT/ONNX原始输出一致性。

- `kbench run CONFIG --model MODEL [--port COMx]`：自动发现唯一CanMV MTP与USB CDC串口，生成独立部署包、运行板端100张推理、回收并校验结果、执行ONNX参考推理，最后生成完整HTML报告。这是日常评测的推荐入口。
- `kbench doctor`：检查Python版本及可选工具链。
- `kbench validate CONFIG`：校验实验配置结构。
- `kbench plan CONFIG`：显示未来将执行的转换、参考推理、部署和报告步骤。
- `kbench compile CONFIG`：使用配置中的校准集执行nncase PTQ并生成K230 kmodel及可复现清单。
- `kbench inspect-kmodel MODEL`：检查kmodel文件头、哈希、输入输出形状及模拟器加载状态。
- `kbench prepare-board CONFIG --model MODEL`：生成可复制到CanMV SD卡的模型、100张图片、板端runner和哈希清单。
- `kbench reference CONFIG`：使用相同预处理和后处理运行ONNX Runtime参考推理。
- `kbench evaluate CONFIG`：校验板端/参考JSONL完整性，计算检测精度与延迟并生成真实HTML报告。
- `kbench report-demo`：用示意数据验证HTML报告通路。

## 一键实机评测

前提只有三项：Windows主机使用本项目的E盘Conda环境；韦东山K230已经刷入上文指定的CanMV/nncase 2.9.0固件；USB连接后“此电脑”能看到`CanMV/sdcard`且设备管理器能看到USB CDC串口。运行前关闭MobaXterm等会占用串口的软件，不需要打开资源管理器或手工进入REPL。

```powershell
conda activate E:\conda-envs\k230bench
cd E:\...pRoject\K230AI
kbench run experiments\steel_ball_yolov8_int8.json `
  --model artifacts\steel-ball-yolov8-320-int8-top-left\steel-ball-yolov8-320-int8.kmodel
```

程序默认按VID/PID自动发现串口；接入多块板时用`--port COM3`明确指定串口，但MTP层仍要求只连接一台名为CanMV的设备，以免部署到错误板卡。每次执行都会创建唯一的`/sdcard/kbench_<运行ID>`，拒绝覆盖同名目录，也不会删除或修改`/sdcard/main.py`、`libs`、`examples`和既有项目。板端目录会保留用于复核，需要释放空间时可在确认报告已回收后手工删除对应的本次目录。

本地产物位于`runs/<运行ID>/`：

- `run_status.json`：逐阶段状态、设备、串口、模型哈希和明确错误码；失败时先看这个文件。
- `board/results.jsonl`与`reference/results.jsonl`：K230 INT8和ONNX FP32逐图原始结果。
- `evidence/`：实验配置、部署/数据哈希、校准清单、编译参数与nncase日志。
- `metrics.json`、`latency.json`、`failures.json`、`run_manifest.json`：精度、延迟和完整性机器可读结果。
- `report.html`：可直接用浏览器打开的最终报告。

常见失败码包括`MTP_DEVICE_NOT_FOUND`、`MTP_MULTIPLE_DEVICES`、`MTP_DEPLOY_TIMEOUT`、`SERIAL_PORT_BUSY`、`BOARD_RUN_TIMEOUT`和`RESULT_HASH_MISMATCH`。所有失败都会保留已经生成的本地产物和板端独立目录，不执行破坏性清理。

## 首个真实模型

`experiments/steel_ball_yolov8_int8.json`登记了一个单类别钢球YOLOv8模型：输入为`1×3×320×320`，验证集100张，计划使用100张训练图片进行INT8校准。模型文件保存在本地`models/`目录，数据集保存在本地`图片及标签/`目录，两者均被Git忽略；模型来源、哈希和导出元数据记录在`docs/models/steel_ball_yolov8.md`。

原始ONNX使用opset 22并保留作来源记录。当前实验使用从`best.pt`重新导出的`models/steel_ball_yolov8_deploy_opset17.onnx`：固定输入`1×3×320×320`，已通过ONNX checker、ONNX Runtime 1.18.1真实图片推理和nncase 2.9.0 K230导入。模型文件与验证数据均保留在本地并由Git忽略。

当前正式评测模型使用固定随机种子42从训练集选择100张校准图片，并显式采用与CanMV适配器一致的`top_left` letterbox。产物为`artifacts/steel-ball-yolov8-320-int8-top-left/steel-ball-yolov8-320-int8.kmodel`；编译器与固件runtime均为2.9.0，SHA256为`208A72D62523E30EA05E38434C0B3ABB7D2441AB3A08A1CE9C169B62D4AC70AE`，输入为`uint8 [1,3,320,320]`，输出为`[1,5,2100]`。

2026-09-15在真实韦东山K230上完成首轮单图冒烟评测：预热3次、测量10次，纯KPU推理平均22.441 ms，预处理+推理+后处理平均24.847 ms（约40.247 FPS）。串口原始记录、JSONL事件、汇总和标框结果图位于`runs/board_smoke_dongshanpi_20260915/`。该结果用于确认部署链路和计时，不作为100张验证集正式精度结论。

同日完成100张正式验证集评测，产物位于`runs/steel_ball_k230_batch_top_left_20260915/`：板端和参考端均100/100成功，K230 INT8的mAP50为0.7788、mAP50-95为0.3667；FP32 ONNX参考分别为0.8663和0.5591。KPU平均延迟22.375 ms，算法链路平均24.922 ms、P95为25.272 ms，对应40.126 FPS。

同日又用单条`kbench run`完成自动化验收，产物位于`runs/steel-ball-yolov8-320-int8_20260915_191305_239665/`。MTP部署、COM3启动、板端100/100、结果回收、参考端100/100和报告生成全部自动完成，完整性状态`ok`、失败0；算法链路平均25.317 ms，P50/P90/P95/P99分别为25.268/25.521/25.731/26.372 ms，对应39.500 FPS。

## 目标板卡

- 板卡：韦东山K230
- 系统：CanMV MicroPython
- 固件：`CanMV-K230_DONGSHANPI_micropython_local_nncase_v2.9.0.img`
- 板端nncase runtime：2.9.0
- PC编译器目标版本：nncase 2.9.0
- 配置文件：`boards/dongshanpi_k230.json`

编译器和板端runtime版本必须一致；项目执行计划会检查并提示版本不匹配。

## 目录说明

```text
src/kbench/              PC端Python包
device/canmv/            K230板端MicroPython程序
experiments/             可版本管理的实验配置
models/                  本地模型（默认不提交）
datasets/                本地数据集（默认不提交）
artifacts/               生成的kmodel等产物
runs/                    每次实验的日志、结果与报告
tests/                   PC端基础测试
docs/                    设计与协议文档
```

## 近期里程碑

1. 已完成：真实校准集INT8 PTQ与预处理契约统一。
2. 已完成：100张验证集K230/ONNX双端推理与结果完整性校验。
3. 已完成：mAP、Precision/Recall、P50/P90/P95/P99和HTML报告。
4. 已完成：Windows MTP部署/回收与USB CDC串口启动的一键自动化，并覆盖关键失败路径测试。
5. 下一步：针对INT8定位精度损失，自动执行多套量化策略并生成对比报告。

## 设计原则

- 结果必须绑定模型哈希、配置、固件和工具链版本。
- 同时报告纯推理、算法链路和端到端性能。
- 预热与正式样本分开，报告P50/P95/P99而非只有均值。
- 摄像头实时演示与固定数据集可复现实验分开。
