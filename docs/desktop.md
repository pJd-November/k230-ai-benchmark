# 原生桌面客户端

客户端使用Tk原生窗口，不启动HTTP服务，不打开浏览器，也不嵌入网页。包含评测、模型准备、实时预览和结果报告四个页面，复用现有任务引擎。

新增“实时预览”页面，可接收已有RTSP图传或测试视频，并可在PC执行ONNX检测。详见[预览说明与验收边界](preview.md)。它不是KPU实时推理部署功能。

新增[项目向导与引擎体检](workstation.md)：从顶部导入自己的模型、图片和标签，自动生成配置；在“评测”页对选定Python执行真实依赖导入及初始化检查，不再只看安装包是否存在。

## Windows便携客户端

打开 `dist/K230BenchDesktop/K230BenchDesktop.exe`。需要保留同目录 `_internal` 文件夹，不能只复制EXE。目录式打包不需要像单文件模式那样在启动时解压客户端依赖。

本机已配置项目根目录和 `E:/conda-envs/k230bench/python.exe`。在其他电脑上使用“项目与引擎设置”选择完整项目和已安装评测依赖的Python环境。引擎设置保存在该项目的 `.kbench-desktop.json`，默认不提交Git。

这是独立桌面客户端，不是内置全部推理工具链的免环境包：窗口自身带Python/Tcl/Tk运行依赖；ONNX推理、PyTorch导出和nncase编译由外部Python环境执行，仍需按项目说明安装相应依赖和工具链。另需完整源码项目、模型、数据和板端固件。客户端不自动下载或安装它们。

## 从源码运行

```powershell
python -m kbench desktop
# 或指定其他引擎
python -m kbench desktop --project E:\path\to\k230-ai-benchmark --python E:\conda-envs\k230bench\python.exe
```

Python需要Tk绑定；Windows常规Python通常包含，部分Linux发行版需要安装python3-tk。这里只验证Windows原生客户端，Linux上的PC测试不等于桌面适配验收。

## 操作

- 评测：选择实验、kmodel和串口，执行环境检查、预检或完整实机评测；操作板端前勾选中断确认。
- 无板卡示例：按钮或Ctrl+R，运行3张ONNX推理并对比历史板端输出。
- 模型准备：选择可信PT、验证图和尺寸进行导出；使用“评测”页所选配置的训练校准数据编译，自动选择新产物。
- 结果报告：选中报告，点击“查看指标”或双击，以原生表格查看完整性、精度、分阶段延迟、预处理与系统字段。HTML仅在主动导出时保存，不调用浏览器。
- 任务执行期间可切换页面、查看日志；客户端会阻止直接关闭窗口，避免中断任务。没有强制取消功能。

模型、图片和配置仍从项目目录选择；不含通用配置编辑器或文件上传功能。只允许同一客户端内单任务，多个客户端/CLI之间的板卡并发没有统一锁，不应同时控制同一块板卡。

## 构建

在独立构建环境安装PyInstaller，然后在仓库根目录执行：

```powershell
python -m pip install pyinstaller
powershell -ExecutionPolicy Bypass -File scripts/build_desktop.ps1 -Python E:\path\to\build-env\python.exe
```

脚本会重新生成 `dist/K230BenchDesktop`，不应将个人文件存入该构建目录。构建临时文件及PyInstaller缓存位于项目tmp，科学计算依赖显式排除，避免把完整PyTorch/nncase环境塞入客户端。本机采用PyInstaller6.22.3、Python3.10.20构建；Conda基础DLL通过构建脚本补充搜索路径。

## 验收

2026-12-06：源码原生窗口完成3张示例和原生指标窗口显示。打包后的EXE实际启动，并经Ctrl+R完成独立引擎调用：参考3/3、报告ok、returncode0，任务目录 `runs/gui_jobs/20261206_181735_2a6b21/`。网页服务已停止，客户端没有HTTP监听端口。46项PC测试通过，包括外部引擎命令、打包环境变量隔离及报告路径边界。

本次没有在EXE中重新编译模型或运行实机；它们复用已验证的CLI引擎，但仍需后续专项验收。客户端尚未做代码签名、安装向导、自动更新或其他电脑的干净安装验收。
