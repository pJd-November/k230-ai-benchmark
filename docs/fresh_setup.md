# 从新电脑和新板卡开始

验证记录：在独立Python 3.10环境（未安装nncase、PyTorch和Ultralytics）安装 `.[onnx]`，完成本地预检、3/3 ONNX推理及历史板端结果对比，报告status=ok。PT导出另外在固定Conda工具链中真实运行通过。

2026-12-05在现有韦东山K230上完成新增预检和3张示例的实机验收：MTP、COM3、必需库、CanMV版本字符串和存储检查通过；板端3/3、参考端3/3、失败0、报告status=ok。运行ID为 `steel-ball-mini_20261205_213301_eb8bdf`，算法链路P50/P95为24.921/25.298 ms。该记录验证现有板卡的新代码，不代表另购板卡或重新烧录固件的首次复现。

验收发现此固件的 `statvfs` 返回 `frsize=0`、`bavail=0` 占位字段；预检已兼容使用 `bsize*bfree`，并记录采用的计算来源。正常文件系统的bavail为0仍视为没有可用空间。若出现 `SERIAL_WRITE_TIMEOUT`，先关闭其他串口应用并复位/重连；本次USB CDC无响应经物理复位恢复。

## 无板卡：先运行钢球小型示例

在仓库根目录执行，环境及缓存都放在E盘（路径可修改）：

```powershell
python -m venv E:\venvs\k230-demo
E:\venvs\k230-demo\Scripts\Activate.ps1
$env:PIP_CACHE_DIR = 'E:\pip-cache'
$env:TEMP = 'E:\pip-cache'
$env:TMP = 'E:\pip-cache'
New-Item -ItemType Directory -Force E:\pip-cache | Out-Null
python -m pip install -e ".[onnx]"
kbench doctor
kbench preflight experiments\steel_ball_mini.json --model examples\steel_ball\mini\models\steel_ball.kmodel
kbench reference experiments\steel_ball_mini.json --output runs\mini\reference.jsonl
kbench evaluate experiments\steel_ball_mini.json --board-jsonl examples\steel_ball\mini\historical_board.jsonl --reference-jsonl runs\mini\reference.jsonl --output-dir runs\mini\report
```

打开 `runs/mini/report/report.html`。板端结果是2026-09-15历史100张测试中抽取的3张；参考结果是本次PC真实推理。这不是新的板卡测试，3张图也不能替代100张正式精度评测。

示例资产的指纹和来源记录在 `examples/steel_ball/mini/assets.json`。示例kmodel由原训练集100张图片校准得到，不要用3张验证图重新校准后冒充同一模型；小型配置不含校准集，故不用于 `compile`。

## 新韦东山K230

1. 按板卡厂商说明准备存储卡并烧入 `CanMV-K230_DONGSHANPI_micropython_local_nncase_v2.9.0.img`。烧录会覆盖目标介质，需自行确认目标并备份。
2. USB连接后，确认Windows“此电脑”出现CanMV、内部有sdcard，设备管理器出现USB CDC串口。关闭MobaXterm/IDE中的串口连接。
3. 固件需自带 `nncase_runtime`、`libs.Utils`、`libs.YOLO`；板端不安装Conda或PC版PyTorch。
4. 执行下面预检。注意 `--board` 会通过Ctrl+C中断当前板端程序，但不部署文件。

```powershell
kbench preflight experiments\steel_ball_mini.json --model examples\steel_ball\mini\models\steel_ball.kmodel --board
kbench run experiments\steel_ball_mini.json --model examples\steel_ball\mini\models\steel_ball.kmodel
```

本地预检检查模型结构、类别数、图片尺寸、标签、配置版本与一次ONNX推理；板端预检检查串口可打开、必需库可导入、CanMV版本字符串及SD卡剩余空间。实际kmodel能否加载仍由板端执行确认；nncase运行时版本不能仅从CanMV字符串独立证明。

成功标准：3/3板端、3/3参考端，报告status=ok，failure_count=0。完成后才运行100张正式配置。新板首次接入的实测仍待有板卡连接时验收；PC和模拟测试通过不能替代它。

常见错误：SERIAL_PORT_BUSY先关闭占用串口的软件；BOARD_LIBRARY_MISSING检查固件库；BOARD_FIRMWARE_MISMATCH核对固件；BOARD_SPACE_LOW释放确认不再需要的历史目录；BOARD_PREFLIGHT_TIMEOUT检查USB/REPL。不要不断重试覆盖原项目。

## PT导出ONNX

使用 `environment.yml` 中已验证的CPU工具链，或在独立环境安装 `pip install -e ".[export]"`。后者依赖解析结果不一定与固定工具链完全相同。只加载来源可信的PT文件，加载过程可能执行其中的Python对象。

```powershell
kbench export-onnx examples\steel_ball\mini\models\steel_ball.pt --sample examples\steel_ball\mini\images\IMG_1735689687.png --output work\my-export\steel_ball.onnx --size 320
```

输出ONNX和 `.export.json`，记录版本、哈希、类别、输入输出形状和真实图片的PT/ONNX原始输出误差。现有文件拒绝覆盖。导出采用固定输入、opset17、CPU、无简化和无图内NMS；自定义网络和不兼容输出会失败，不承诺所有PT都能转换。导出通过不等于量化精度通过，也不会自动修改既有实验配置或kmodel。
