# 实时预览：图传接收与PC ONNX检测

客户端“实时预览”页接入已经运行的视频源。支持RTSP和本地avi/mp4/mkv/mov测试视频，以原生窗口显示画面；不依赖网页、浏览器或Pillow。

## 使用

1. 在K230上启动已有RTSP图传程序，确认PC与板卡网络互通，获得程序打印的RTSP地址。
2. 打开工作站“实时预览”页，填写地址。当前接收端不会部署摄像头程序，也不会改写main.py或配置无线网络。
3. 选择“仅图传预览”，或选择“PC ONNX检测（非KPU）”。后者使用“评测”页的ONNX配置和本页置信度。
4. 开始预览，在原生窗口查看画面；停止按钮或关闭预览窗口会请求正常停止，等待当前有超时的读取结束并释放视频源。

当前需要用户自备Python环境及OpenCV FFmpeg后端。PC检测还需要ONNX Runtime；不新增内置Python或AI环境包。RTSP服务的启动方式取决于板卡固件和用户现有程序。

## 指标与边界

- “仅图传预览”没有本机模型推理。输入流中是否已经包含板端框，完全由视频源决定。
- “PC ONNX检测”在PC CPU运行模型，并在PC画面上画框；不代表KPU推理。标签暂以class ID和置信度显示，类别名称顺序来自所选配置。
- PC检测时间包含预处理、ONNX与PC后处理，采用高分辨率时钟；不包含视频读取。窗口最多刷新5Hz，不能用窗口刷新率当作板端FPS。
- 本地测试视频用于验证接收/显示流程，并未按原始帧率节流，不能拿其处理速度当作摄像头实时性能。
- 切换阈值或模式后需停止并重新启动；尚未支持在线更新、录像、板端KPU元数据同步、自动重连、端到端延迟测量。
- RTSP打开超时5秒、单次读取超时3秒。流异常时退出任务并报告错误，用户修复网络/服务后可新建预览会话。
- 预览占用当前客户端任务队列，不能同时启动部署、编译或另一任务。

## 本地结果

任务目录 `runs/gui_jobs/<ID>/` 保存console.log、gui_job.json、preview_status.json和最新frame.ppm，不保存整段视频。停止通过stop.request请求，不强制杀死解码进程；不覆盖旧会话。地址和项目位置属于本地任务信息，分享日志时需注意其中的连接信息。

PC命令入口：

```powershell
python -m kbench preview --source rtsp://设备IP:8554/test --output runs/my_preview
python -m kbench preview --source path/to/test.avi --mode pc --config experiments/steel_ball_mini.json --output runs/my_preview_pc
```

## 验收

2026-12-06以合成测试视频实际验证：原生窗口显示解码帧、PC ONNX检测执行、停止请求生效并释放资源，状态stopped、ended_reason=user_stop、board_inference=false。PC测试覆盖离线视频帧数、失败状态、停止释放与协议边界。

当前没有连接K230，未进行真实RTSP网络流、相机稳定性或板端KPU检测叠加验收。旧图传代码只作为本地设计参考，未把其中网络设置或程序副本上传。本功能是接收端和PC调试入口，不是完成的板端摄像头部署方案。
