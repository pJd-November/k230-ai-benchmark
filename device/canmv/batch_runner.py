"""Run a manifest-defined YOLOv8 validation set on CanMV K230.

Deploy this file under ``/sdcard/kbench_batch`` and start it from the REPL:

    import sys
    sys.path.append("/sdcard/kbench_batch")
    import batch_runner
    batch_runner.main()

The durable result is ``/sdcard/kbench_batch/results.jsonl``. Serial output is
progress-only and is never emitted inside a measured interval.
"""

import gc
import json
import os
import sys
import time

import nncase_runtime as nn

from libs.Utils import letterbox_pad_param, read_image
from libs.YOLO import YOLOv8


try:
    from runner_config import ROOT
except ImportError:
    ROOT = "/sdcard/kbench_batch"
MANIFEST_PATH = ROOT + "/manifest.json"
RESULTS_PATH = ROOT + "/results.jsonl"
RUNNER_VERSION = "0.3.0"


def ticks_us():
    return time.ticks_us() if hasattr(time, "ticks_us") else int(time.time() * 1000000)


def ticks_diff(end, start):
    return time.ticks_diff(end, start) if hasattr(time, "ticks_diff") else end - start


def elapsed_ms(end, start):
    return ticks_diff(end, start) / 1000.0


def load_json(path):
    with open(path, "r") as stream:
        return json.load(stream)


def write_event(stream, event_type, **payload):
    record = {"type": event_type}
    record.update(payload)
    stream.write(json.dumps(record))
    stream.write("\n")
    stream.flush()


def configure_preprocess(yolo, image_size, model_size, padding_value, alignment):
    if alignment != "top_left":
        raise ValueError("CanMV batch runner currently requires top_left letterbox")
    top, bottom, left, right, scale = letterbox_pad_param(image_size, model_size)
    yolo.scale = scale
    yolo.ai2d.pad(
        [0, 0, 0, 0, top, bottom, left, right],
        0,
        [padding_value, padding_value, padding_value],
    )
    yolo.ai2d.resize(nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
    yolo.ai2d.build(
        [1, 3, image_size[1], image_size[0]],
        [1, 3, model_size[1], model_size[0]],
    )


def run_once(yolo, input_np):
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


def main():
    yolo = None
    result_stream = None
    failed = 0
    completed = 0
    run_started = ticks_us()
    try:
        manifest = load_json(MANIFEST_PATH)
        model = manifest["model"]
        runtime = manifest["runtime"]
        preprocess = manifest["preprocess"]
        images = manifest["images"]
        model_size = manifest["model_input_size"]
        image_size = manifest["image_size"]
        if len(images) == 0:
            raise ValueError("manifest contains no images")

        result_stream = open(RESULTS_PATH, "w")
        write_event(
            result_stream,
            "system",
            status="starting",
            runner_version=RUNNER_VERSION,
            board="dongshanpi-k230",
            firmware=manifest["firmware"],
            python=sys.version,
            experiment=manifest["experiment"],
            model_sha256=model["sha256"],
            dataset_sha256=manifest["dataset_sha256"],
        )

        setup_started = ticks_us()
        yolo = YOLOv8(
            task_type="detect",
            mode="image",
            kmodel_path=ROOT + "/" + model["file"],
            labels=manifest["labels"],
            rgb888p_size=image_size,
            model_input_size=model_size,
            conf_thresh=runtime["confidence_threshold"],
            nms_thresh=runtime["nms_iou_threshold"],
            max_boxes_num=runtime["max_detections"],
            debug_mode=0,
        )
        configure_preprocess(
            yolo,
            image_size,
            model_size,
            preprocess["padding_value"],
            preprocess["letterbox_alignment"],
        )
        setup_done = ticks_us()

        warm_input, warm_original = read_image(ROOT + "/" + images[0]["file"])
        del warm_original
        for _ in range(runtime["warmup"]):
            run_once(yolo, warm_input)
        del warm_input
        gc.collect()
        write_event(
            result_stream,
            "ready",
            samples=len(images),
            warmup=runtime["warmup"],
            model_setup_ms=round(elapsed_ms(setup_done, setup_started), 3),
        )
        print("KBENCH_BATCH_READY", len(images))

        for index in range(len(images)):
            sample = images[index]
            try:
                load_started = ticks_us()
                input_np, original = read_image(ROOT + "/" + sample["file"])
                del original
                load_done = ticks_us()
                if input_np.shape[2] != image_size[0] or input_np.shape[1] != image_size[1]:
                    raise ValueError("image dimensions differ from deployment manifest")

                pre_ms, infer_ms, post_ms, result = run_once(yolo, input_np)
                detections = compact_detections(result)
                write_event(
                    result_stream,
                    "sample",
                    status="ok",
                    id=sample["id"],
                    sha256=sample["sha256"],
                    image_load_ms=round(elapsed_ms(load_done, load_started), 3),
                    pre_ms=round(pre_ms, 3),
                    infer_ms=round(infer_ms, 3),
                    post_ms=round(post_ms, 3),
                    boxes=detections,
                )
                completed += 1
                del detections
                del result
                del input_np
            except BaseException as exc:
                failed += 1
                write_event(
                    result_stream,
                    "sample",
                    status="error",
                    id=sample.get("id", str(index)),
                    error="%s: %s" % (type(exc).__name__, exc),
                )
            gc.collect()
            if (index + 1) % 10 == 0 or index + 1 == len(images):
                print("KBENCH_BATCH_PROGRESS", index + 1, len(images), failed)

        write_event(
            result_stream,
            "summary",
            status="ok" if failed == 0 else "completed_with_errors",
            expected=len(images),
            completed=completed,
            failed=failed,
            duration_ms=round(elapsed_ms(ticks_us(), run_started), 3),
        )
        print("KBENCH_BATCH_DONE", completed, failed, RESULTS_PATH)
    except BaseException as exc:
        if result_stream is not None:
            write_event(
                result_stream,
                "error",
                code="BATCH_RUN_FAILED",
                message="%s: %s" % (type(exc).__name__, exc),
                completed=completed,
                failed=failed,
            )
        print("KBENCH_BATCH_FAILED", type(exc).__name__, exc)
        try:
            sys.print_exception(exc)
        except Exception:
            pass
    finally:
        if result_stream is not None:
            result_stream.close()
        if yolo is not None:
            try:
                yolo.deinit()
            except Exception:
                pass
        gc.collect()


if __name__ == "__main__":
    main()
