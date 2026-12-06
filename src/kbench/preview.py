"""Live RTSP/file receiver with optional explicitly PC-side ONNX detection."""
from __future__ import annotations
import json
import math
import os
import time
from pathlib import Path


def validate_source(source):
    if not isinstance(source, str) or not source.strip():
        raise ValueError("请填写RTSP地址或选择测试视频")
    if source.lower().startswith("rtsp://"):
        from urllib.parse import urlsplit
        parsed = urlsplit(source)
        if not parsed.hostname:
            raise ValueError("RTSP地址缺少主机")
        return source
    path = Path(source).resolve()
    if not path.is_file() or path.suffix.lower() not in {".avi", ".mp4", ".mkv", ".mov"}:
        raise ValueError("仅支持rtsp://地址和本地avi/mp4/mkv/mov测试视频")
    return str(path)


def atomic_write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


class FrameDetector:
    def __init__(self, config, confidence):
        import onnxruntime as ort
        self.config, self.confidence = config, confidence
        if config.model.adapter != "ultralytics_yolov8_detect" or config.model.task != "detection":
            raise ValueError("预览检测仅支持标准YOLO检测配置")
        source = Path(config.model.source)
        if not source.is_absolute():
            source = config.source_path.parent.parent / source
        self.session = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
        inp, out = self.session.get_inputs(), self.session.get_outputs()
        if len(inp) != 1 or inp[0].shape != list(config.model.input_shape) or inp[0].name != config.model.input_name or inp[0].type != "tensor(float)":
            raise ValueError("ONNX输入与配置不一致")
        if len(out) != 1 or len(out[0].shape) != 3 or out[0].shape[1] != 4 + len(config.model.class_names):
            raise ValueError("ONNX输出与类别不一致")
        for key, value in {"color": "RGB", "layout": "NCHW", "normalization": "0_1"}.items():
            if config.preprocess.get(key) != value:
                raise ValueError(f"当前PC预览要求{key}={value}")

    def detect(self, bgr):
        import cv2
        import numpy as np
        from kbench.vision.preprocess import letterbox_rgb
        from kbench.vision.yolov8 import decode_yolov8_detection
        c = self.config
        image, transform = letterbox_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), tuple(c.model.input_shape[2:]),
                                         c.preprocess.get("padding_value", 114), c.preprocess.get("letterbox_alignment", "top_left"))
        tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        outputs = self.session.run(None, {c.model.input_name: tensor})
        return decode_yolov8_detection(outputs[0], transform, self.confidence,
                                      c.metrics.get("nms_iou_threshold", .7), c.metrics.get("max_detections", 300))


def run_preview(source, output, mode="stream", config=None, confidence=.25, max_frames=None):
    import cv2
    if mode not in {"stream", "pc"} or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("预览模式或阈值无效")
    source = validate_source(source)
    if mode == "pc" and config is None:
        raise ValueError("PC检测需要实验配置")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ('preview_status.json', 'frame.ppm', 'stop.request')):
        raise ValueError("预览输出目录含旧会话，请使用新目录")
    capture = None
    started = time.monotonic()
    stats = {"status": "opening", "mode": mode, "inference_device": "PC CPU" if mode == 'pc' else "none",
             "board_inference": False, "received_frames": 0, "published_frames": 0,
             "source_kind": "RTSP" if source.lower().startswith("rtsp://") else "local_test_video"}
    def save():
        atomic_write(output / "preview_status.json", json.dumps(stats, ensure_ascii=False).encode())
    save()
    try:
        detector = FrameDetector(config, confidence) if mode == "pc" else None
        # All reads are bounded by FFmpeg; no indefinite CAP_ANY fallback.
        capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                                         cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])
        if not capture.isOpened():
            raise RuntimeError("无法打开视频源；请检查图传服务、PC网络和RTSP地址")
        stats["status"] = "running"
        last_publish = 0
        while not (output / "stop.request").exists():
            ok, frame = capture.read()
            if not ok:
                if stats["source_kind"] == "local_test_video" and stats["received_frames"]:
                    stats["ended_reason"] = "end_of_file"
                    break
                raise RuntimeError("视频流读取失败或超时；已结束预览，可检查连接后重新启动")
            stats["received_frames"] += 1
            stats["source_width"], stats["source_height"] = int(frame.shape[1]), int(frame.shape[0])
            infer_start = time.perf_counter()
            boxes = detector.detect(frame) if detector else []
            stats["pc_detection_ms"] = (time.perf_counter() - infer_start) * 1000 if detector else None
            stats["detections"] = len(boxes)
            now = time.monotonic()
            # Cap native-window refresh to 5Hz; this is not a KPU FPS metric.
            if now - last_publish >= .2:
                for box in boxes:
                    x, y, w, h = [int(round(box[key])) for key in ("x", "y", "w", "h")]
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (80, 230, 170), 2)
                    label = f"class {box['class_id']} {box['score']:.2f}"
                    cv2.putText(frame, label, (max(x, 0), max(y-5, 12)), cv2.FONT_HERSHEY_SIMPLEX, .45, (80, 230, 170), 1)
                scale = min(720 / frame.shape[1], 400 / frame.shape[0], 1)
                if scale < 1:
                    frame = cv2.resize(frame, (max(1, round(frame.shape[1]*scale)), max(1, round(frame.shape[0]*scale))))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                height, width = rgb.shape[:2]
                atomic_write(output / "frame.ppm", f"P6\n{width} {height}\n255\n".encode() + rgb.tobytes())
                stats["published_frames"] += 1
                stats["received_fps"] = stats["received_frames"] / max(now-started, .001)
                stats["refresh_limit_fps"] = 5
                save()
                last_publish = now
            if max_frames and stats["received_frames"] >= max_frames:
                stats["ended_reason"] = "frame_limit"
                break
        if (output / "stop.request").exists():
            stats["ended_reason"] = "user_stop"
        stats["status"] = "stopped"
        save()
        print(f"PREVIEW_STOPPED {stats['received_frames']} frames · {mode}; board_inference=false", flush=True)
        return stats
    except Exception as exc:
        stats.update(status="failed", error=str(exc))
        save()
        raise
    finally:
        if capture is not None:
            capture.release()
