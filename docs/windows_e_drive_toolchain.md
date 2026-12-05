# Windows E盘工具链

本项目目录固定为纯英文路径`E:\...pRoject\K230AI`，Python环境固定在`E:\conda-envs\k230bench`。Conda包缓存建议固定在`E:\conda-pkgs`，临时文件位于项目的`work/`，Ultralytics配置位于环境内的`ultralytics-config/`。这样可以同时避免C盘占用和Windows中文路径编码问题。

## 创建和激活环境

```powershell
$env:CONDA_PKGS_DIRS = "E:\conda-pkgs"
Set-Location E:\...pRoject\K230AI
conda env create --prefix E:\conda-envs\k230bench -f environment.yml
conda activate E:\conda-envs\k230bench
```

`environment.yml`使用PyTorch官方CPU wheel，固定Ultralytics 8.4.104、nncase 2.9.0和LLVM OpenMP 17.0.6。Windows版`nncase-kpu`不在PyPI中，需要从nncase v2.9.0官方Release安装：

```powershell
python -m pip install .\artifacts\toolchain\nncase_kpu-2.9.0-py2.py3-none-win_amd64.whl
```

当前本地wheel校验值：

- `nncase-2.9.0-cp310-cp310-win_amd64.whl`：`C0D6C4D021FFAEA52769F940077E933AE852A8FFD9C8F9631B6CCED15F0A0EA0`
- `nncase_kpu-2.9.0-py2.py3-none-win_amd64.whl`：`046B1D141877361C354CD717F9F64E1297537834F3EECFC098F9865D0EF1DBA1`

## Windows DLL补充

nncase 2.9.0的Windows wheel会查找`libomp140.x86_64.dll`和`nethost.dll`。本机环境使用以下方式补齐，所有目标文件仍在E盘Conda环境内：

```powershell
$site = "E:\conda-envs\k230bench\Lib\site-packages"
Copy-Item "E:\conda-envs\k230bench\Library\bin\libomp.dll" `
  "$site\libomp140.x86_64.dll"
Copy-Item "C:\Program Files\dotnet\packs\Microsoft.NETCore.App.Host.win-x64\7.0.20\runtimes\win-x64\native\nethost.dll" `
  "$site\nethost.dll"
```

`nethost.dll`来自系统已经安装的.NET 7；这一步只从C盘读取，并把副本放入E盘环境，没有在C盘安装新内容。不同.NET 7补丁版本下，源目录中的`7.0.20`需要换成实际版本。

## 持久环境变量

```powershell
conda env config vars set --prefix E:\conda-envs\k230bench `
  "YOLO_CONFIG_DIR=E:\conda-envs\k230bench\ultralytics-config" `
  "NNCASE_PLUGIN_PATH=E:\conda-envs\k230bench\Lib\site-packages\nncase\modules"
```

设置后重新激活环境。验证命令：

```powershell
python -c "import torch, ultralytics, nncase; o=nncase.CompileOptions(); o.target='k230'; nncase.Compiler(o); print('toolchain ok')"
```

当前已验证版本：Python 3.10.20、PyTorch 2.5.1+cpu、torchvision 0.20.1+cpu、Ultralytics 8.4.104、ONNX 1.16.2、ONNX Runtime 1.18.1、nncase/nncase-kpu 2.9.0。
