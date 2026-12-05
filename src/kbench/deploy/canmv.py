"""Prepare deterministic SD-card bundles for CanMV K230 validation runs."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kbench.config import ExperimentConfig
from kbench.converter.nncase import IMAGE_SUFFIXES, sha256_file


@dataclass(frozen=True)
class CanMVBatchBundle:
    root: Path
    manifest_path: Path
    deployment_manifest_path: Path
    image_count: int
    total_bytes: int


def _dataset_hash(entries: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for entry in entries:
        digest.update(entry["id"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(entry["sha256"].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest().upper()


def _image_size(path: Path) -> tuple[int, int]:
    import cv2
    import numpy as np

    encoded = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to decode deployment image: {path}")
    return int(image.shape[1]), int(image.shape[0])


def prepare_canmv_batch(
    config: ExperimentConfig,
    model_path: Path,
    output_dir: Path,
    board_root: str = "/sdcard/kbench_batch",
) -> CanMVBatchBundle:
    """Create a complete local directory for one isolated board run."""

    root = config.source_path.parent.parent
    model_path = model_path.resolve()
    output_dir = output_dir.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"kmodel does not exist: {model_path}")
    if not board_root.startswith("/sdcard/") or board_root.count("/") != 2:
        raise ValueError("board_root must be one direct child of /sdcard")
    remote_name = board_root.rsplit("/", 1)[-1]
    if not remote_name or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
        for character in remote_name
    ):
        raise ValueError("board_root contains unsupported characters")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"deployment output is not empty: {output_dir}")

    source_dir = Path(config.runtime.input)
    source_dir = (source_dir if source_dir.is_absolute() else root / source_dir).resolve()
    images = sorted(
        path
        for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(images) < config.runtime.repeat:
        raise ValueError(
            f"runtime.repeat={config.runtime.repeat} exceeds images={len(images)}"
        )
    images = images[: config.runtime.repeat]
    if not images:
        raise ValueError("deployment dataset contains no supported images")

    first_size = _image_size(images[0])
    for image_path in images[1:]:
        if _image_size(image_path) != first_size:
            raise ValueError("CanMV batch v1 requires all images to share dimensions")

    output_dir.mkdir(parents=True, exist_ok=True)
    image_output = output_dir / "val"
    image_output.mkdir()
    model_output = output_dir / "model.kmodel"
    shutil.copy2(model_path, model_output)
    shutil.copy2(root / "device/canmv/batch_runner.py", output_dir / "batch_runner.py")
    (output_dir / "runner_config.py").write_text(
        f"ROOT = {board_root!r}\n", encoding="utf-8"
    )

    entries: list[dict[str, Any]] = []
    total_bytes = model_output.stat().st_size
    for source in images:
        destination = image_output / source.name
        shutil.copy2(source, destination)
        sha256 = sha256_file(source)
        entries.append(
            {
                "id": source.name,
                "file": "val/" + source.name,
                "sha256": sha256,
                "bytes": source.stat().st_size,
            }
        )
        total_bytes += source.stat().st_size

    board_profile_path = Path(config.compile.board_profile or "")
    board_profile_path = (
        board_profile_path
        if board_profile_path.is_absolute()
        else root / board_profile_path
    ).resolve()
    board_profile = json.loads(board_profile_path.read_text(encoding="utf-8"))
    dataset_sha256 = _dataset_hash(entries)
    manifest = {
        "schema_version": 1,
        "experiment": config.name,
        "model": {
            "file": "model.kmodel",
            "sha256": sha256_file(model_output),
            "bytes": model_output.stat().st_size,
        },
        "dataset_sha256": dataset_sha256,
        "image_size": list(first_size),
        "model_input_size": [config.model.input_shape[3], config.model.input_shape[2]],
        "labels": list(config.model.class_names),
        "preprocess": {
            "color": config.preprocess.get("color", "RGB"),
            "letterbox_alignment": config.preprocess.get(
                "letterbox_alignment", "center"
            ),
            "padding_value": int(config.preprocess.get("padding_value", 114)),
            "layout": config.preprocess.get("layout", "NCHW"),
        },
        "runtime": {
            "warmup": config.runtime.warmup,
            "confidence_threshold": float(
                config.metrics.get("confidence_threshold", 0.001)
            ),
            "nms_iou_threshold": float(config.metrics.get("nms_iou_threshold", 0.7)),
            "max_detections": int(config.metrics.get("max_detections", 300)),
        },
        "firmware": board_profile["firmware"],
        "images": entries,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    shutil.copy2(config.source_path, output_dir / "experiment.json")
    shutil.copy2(board_profile_path, output_dir / "board_profile.json")
    total_bytes += sum(
        path.stat().st_size
        for path in output_dir.iterdir()
        if path.is_file() and path != model_output
    )
    deployment_manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "board_destination": board_root,
        "experiment": config.name,
        "model_source": model_path.as_posix(),
        "model_sha256": manifest["model"]["sha256"],
        "dataset_source": source_dir.as_posix(),
        "dataset_sha256": dataset_sha256,
        "image_count": len(entries),
        "total_bytes": total_bytes,
    }
    deployment_manifest_path = output_dir / "deploy_manifest.json"
    deployment_manifest_path.write_text(
        json.dumps(deployment_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return CanMVBatchBundle(
        root=output_dir,
        manifest_path=manifest_path,
        deployment_manifest_path=deployment_manifest_path,
        image_count=len(entries),
        total_bytes=total_bytes,
    )
