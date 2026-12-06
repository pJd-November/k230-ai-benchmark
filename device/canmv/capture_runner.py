"""Diagnostic runner: capture decoded pixels, Ai2d tensor and raw KPU output.

Copied to an isolated bundle as batch_runner.py, beside benchmark_core.py.
No timing measurements are made in this runner.
"""
import gc
import json
import sys
sys.modules.pop("benchmark_core", None)
import benchmark_core as core
from libs.Utils import read_image
from libs.YOLO import YOLOv8


def main():
    yolo = None
    try:
        m = core.load_json(core.MANIFEST_PATH)
        yolo = YOLOv8(task_type="detect", mode="image",
                      kmodel_path=core.ROOT + "/model.kmodel", labels=m["labels"],
                      rgb888p_size=m["image_size"], model_input_size=m["model_input_size"],
                      conf_thresh=m["runtime"]["confidence_threshold"],
                      nms_thresh=m["runtime"]["nms_iou_threshold"],
                      max_boxes_num=m["runtime"]["max_detections"], debug_mode=0)
        core.configure_preprocess(yolo, m["image_size"], m["model_input_size"],
                                  m["preprocess"]["padding_value"], m["preprocess"]["letterbox_alignment"])
        with open(core.RESULTS_PATH, "w") as log, open(core.ROOT + "/capture.bin", "wb") as data:
            offset = 0
            for sample in m["images"]:
                image, original = read_image(core.ROOT + "/" + sample["file"])
                del original
                tensors = yolo.preprocess(image)
                yolo.kpu.set_input_tensor(0, tensors[0])
                yolo.kpu.run()
                raw = yolo.kpu.get_output_tensor(0).to_numpy()
                pre = tensors[0].to_numpy()
                fields = []
                for name, array, dtype in (("decoded_rgb", image, "uint8"), ("ai2d", pre, "uint8"), ("kpu", raw, "float32")):
                    payload = array.tobytes()
                    data.write(payload)
                    fields.append({"name": name, "shape": list(array.shape), "dtype": dtype,
                                   "offset": offset, "bytes": len(payload)})
                    offset += len(payload)
                    del payload
                boxes = core.compact_detections(yolo.postprocess([raw]))
                core.write_event(log, "sample", status="ok", id=sample["id"], fields=fields, boxes=boxes)
                del raw, pre, image, tensors
                gc.collect()
            core.write_event(log, "summary", status="ok", completed=len(m["images"]), failed=0, bytes=offset)
        print("KBENCH_BATCH_DONE", len(m["images"]), 0, core.RESULTS_PATH)
    except BaseException as exc:
        print("KBENCH_BATCH_FAILED", type(exc).__name__, exc)
        sys.print_exception(exc)
    finally:
        if yolo is not None:
            yolo.deinit()
        gc.collect()
