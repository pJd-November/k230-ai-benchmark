"""Steel-ball YOLOv8 smoke benchmark for CanMV K230.

Start it from the CanMV REPL with::

    import sys
    sys.path.append("/sdcard/kbench")
    import runner
    runner.main()

It benchmarks a fixed SD-card image so camera and display work do not pollute
the measurements. Output is UTF-8 JSON Lines on the USB CDC serial port.
"""

import gc
import os
import sys
import time

import nncase_runtime as nn

from libs.Utils import letterbox_pad_param, read_image
from libs.YOLO import YOLOv8

from protocol import emit


RUNNER_VERSION = "0.2.0"
BOARD_ID = "dongshanpi-k230"
FIRMWARE = "CanMV-K230_DONGSHANPI_micropython_local_nncase_v2.9.0.img"
KMODEL_PATH = "/sdcard/kbench/steel_ball_yolov8_320_int8.kmodel"
IMAGE_PATH = "/sdcard/kbench/test.png"
RESULT_IMAGE_PATH = "/sdcard/kbench/result.jpg"
MODEL_SHA256 = "7f49a4df4854507753e5dd8a3eae88ee9f558e5137b0049a821cadb334b1440f"

MODEL_INPUT_SIZE = [320, 320]
LABELS = ["steel_ball"]
PADDING_VALUE = 114
CONFIDENCE_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.70
MAX_BOXES = 100
WARMUP = 3
REPEAT = 10


def ticks_us():
    if hasattr(time, "ticks_us"):
        return time.ticks_us()
    return int(time.time() * 1000000)


def ticks_diff(end, start):
    if hasattr(time, "ticks_diff"):
        return time.ticks_diff(end, start)
    return end - start


def elapsed_ms(end, start):
    return ticks_diff(end, start) / 1000.0


def _file_size(path):
    try:
        return os.stat(path)[6]
    except Exception:
        return -1


def _python_version():
    try:
        return sys.version
    except Exception:
        return "unknown"


def configure_preprocess(yolo, image_size):
    """Build the RGB/letterbox-114 preprocessing used during conversion."""
    top, bottom, left, right, scale = letterbox_pad_param(
        image_size, MODEL_INPUT_SIZE
    )
    yolo.scale = scale
    yolo.ai2d.pad(
        [0, 0, 0, 0, top, bottom, left, right],
        0,
        [PADDING_VALUE, PADDING_VALUE, PADDING_VALUE],
    )
    yolo.ai2d.resize(nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
    yolo.ai2d.build(
        [1, 3, image_size[1], image_size[0]],
        [1, 3, MODEL_INPUT_SIZE[1], MODEL_INPUT_SIZE[0]],
    )


def run_once(yolo, input_np):
    """Return stage timings and detections for one inference.

    pre_ms includes Ai2d and input binding. infer_ms measures only kpu.run().
    post_ms includes copying output tensors plus YOLO decode/NMS.
    """
    started = ticks_us()
    tensors = yolo.preprocess(input_np)
    for index in range(yolo.kpu.inputs_size()):
        yolo.kpu.set_input_tensor(index, tensors[index])
    pre_done = ticks_us()

    yolo.kpu.run()
    infer_done = ticks_us()

    outputs = []
    for index in range(yolo.kpu.outputs_size()):
        output_tensor = yolo.kpu.get_output_tensor(index)
        outputs.append(output_tensor.to_numpy())
        del output_tensor
    detections = yolo.postprocess(outputs)
    post_done = ticks_us()

    return (
        elapsed_ms(pre_done, started),
        elapsed_ms(infer_done, pre_done),
        elapsed_ms(post_done, infer_done),
        detections,
    )


def compact_detections(result):
    records = []
    if not result or len(result) < 3:
        return records

    boxes, class_ids, scores = result[0], result[1], result[2]
    for index in range(len(boxes)):
        box = boxes[index]
        records.append(
            {
                "x": int(round(float(box[0]))),
                "y": int(round(float(box[1]))),
                "w": int(round(float(box[2]))),
                "h": int(round(float(box[3]))),
                "class_id": int(class_ids[index]),
                "score": round(float(scores[index]), 6),
            }
        )
    return records


def save_annotated_image(image_obj, detections):
    for det in detections:
        image_obj.draw_rectangle(
            det["x"],
            det["y"],
            det["w"],
            det["h"],
            color=(255, 0, 0),
            thickness=3,
        )
    # CanMV can draw on RGB888, but this firmware only encodes RGB565 images.
    save_image = image_obj.to_rgb565()
    save_image.save(RESULT_IMAGE_PATH, quality=95)
    del save_image


def _mean(rows, key):
    if not rows:
        return 0.0
    total = 0.0
    for row in rows:
        total += row[key]
    return total / len(rows)


def main():
    yolo = None
    emit(
        "system",
        runner_version=RUNNER_VERSION,
        status="starting",
        board=BOARD_ID,
        firmware=FIRMWARE,
        python=_python_version(),
        model_sha256=MODEL_SHA256,
    )

    try:
        model_size = _file_size(KMODEL_PATH)
        image_size = _file_size(IMAGE_PATH)
        if model_size <= 0:
            raise OSError("kmodel not found: " + KMODEL_PATH)
        if image_size <= 0:
            raise OSError("test image not found: " + IMAGE_PATH)

        load_started = ticks_us()
        input_np, original_image = read_image(IMAGE_PATH)
        source_size = [input_np.shape[2], input_np.shape[1]]
        image_loaded = ticks_us()

        yolo = YOLOv8(
            task_type="detect",
            mode="image",
            kmodel_path=KMODEL_PATH,
            labels=LABELS,
            rgb888p_size=source_size,
            model_input_size=MODEL_INPUT_SIZE,
            conf_thresh=CONFIDENCE_THRESHOLD,
            nms_thresh=NMS_IOU_THRESHOLD,
            max_boxes_num=MAX_BOXES,
            debug_mode=0,
        )
        configure_preprocess(yolo, source_size)
        model_ready = ticks_us()

        emit(
            "ready",
            model_bytes=model_size,
            image_bytes=image_size,
            image_width=source_size[0],
            image_height=source_size[1],
            image_load_ms=round(elapsed_ms(image_loaded, load_started), 3),
            model_setup_ms=round(elapsed_ms(model_ready, image_loaded), 3),
            warmup=WARMUP,
            repeat=REPEAT,
        )

        for _ in range(WARMUP):
            run_once(yolo, input_np)
        gc.collect()

        rows = []
        last_result = None
        for index in range(REPEAT):
            pre_ms, infer_ms, post_ms, last_result = run_once(yolo, input_np)
            rows.append(
                {
                    "index": index,
                    "pre_ms": pre_ms,
                    "infer_ms": infer_ms,
                    "post_ms": post_ms,
                }
            )

        # Emit only after all measured runs so serial I/O cannot affect timing.
        for row in rows:
            emit(
                "sample",
                id="%06d" % row["index"],
                pre_ms=round(row["pre_ms"], 3),
                infer_ms=round(row["infer_ms"], 3),
                post_ms=round(row["post_ms"], 3),
            )

        detections = compact_detections(last_result)
        emit(
            "prediction",
            id="test.png",
            count=len(detections),
            boxes=detections,
        )

        result_saved = True
        result_error = ""
        try:
            save_annotated_image(original_image, detections)
        except Exception as exc:
            result_saved = False
            result_error = "%s: %s" % (type(exc).__name__, exc)

        mean_pre = _mean(rows, "pre_ms")
        mean_infer = _mean(rows, "infer_ms")
        mean_post = _mean(rows, "post_ms")
        mean_total = mean_pre + mean_infer + mean_post
        emit(
            "summary",
            status="ok",
            samples=len(rows),
            detections=len(detections),
            mean_pre_ms=round(mean_pre, 3),
            mean_infer_ms=round(mean_infer, 3),
            mean_post_ms=round(mean_post, 3),
            mean_total_ms=round(mean_total, 3),
            pipeline_fps=round(1000.0 / mean_total, 3) if mean_total else 0.0,
            result_image=RESULT_IMAGE_PATH if result_saved else "",
            result_image_error=result_error,
        )
    except KeyboardInterrupt:
        emit("error", code="INTERRUPTED", message="benchmark interrupted")
    except BaseException as exc:
        emit(
            "error",
            code="BOARD_RUN_FAILED",
            message="%s: %s" % (type(exc).__name__, exc),
        )
        try:
            sys.print_exception(exc)
        except Exception:
            pass
    finally:
        if yolo is not None:
            try:
                yolo.deinit()
            except Exception:
                pass
        gc.collect()


if __name__ == "__main__":
    main()
