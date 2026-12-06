"""Image preprocessing shared by calibration and PC reference inference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


LETTERBOX_ALIGNMENTS = {"center", "top_left"}


def truncate_rgb565(image: np.ndarray) -> np.ndarray:
    """Diagnostic emulation of the observed CanMV decoded RGB888 values.

    Zero-fill the RGB565 low bits before resize. This is not bit replication
    and is not applied to normal reference/calibration inputs automatically.
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected uint8 RGB HWC image")
    return image & np.array([248, 252, 248], dtype=np.uint8)


@dataclass(frozen=True)
class LetterboxTransform:
    original_width: int
    original_height: int
    target_width: int
    target_height: int
    resized_width: int
    resized_height: int
    scale: float
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int
    alignment: str


def letterbox_rgb(
    image: np.ndarray,
    size: tuple[int, int],
    padding_value: int = 114,
    alignment: str = "center",
) -> tuple[np.ndarray, LetterboxTransform]:
    """Resize and pad an RGB HWC image, returning the exact geometry.

    ``top_left`` deliberately matches the CanMV 1.3 YOLO helper shipped in
    the DongshanPI firmware: resized dimensions are truncated and all padding
    is placed on the right/bottom. ``center`` matches Ultralytics-style
    symmetric letterbox behavior.
    """

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("letterbox_rgb expects an RGB HWC image")
    if alignment not in LETTERBOX_ALIGNMENTS:
        choices = ", ".join(sorted(LETTERBOX_ALIGNMENTS))
        raise ValueError(f"alignment must be one of: {choices}")
    if not 0 <= padding_value <= 255:
        raise ValueError("padding_value must be between 0 and 255")

    import cv2

    target_height, target_width = size
    if target_height <= 0 or target_width <= 0:
        raise ValueError("letterbox target dimensions must be positive")

    height, width = image.shape[:2]
    scale = min(target_width / width, target_height / height)
    if alignment == "top_left":
        resized_width = max(1, int(width * scale))
        resized_height = max(1, int(height * scale))
    else:
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))

    if (resized_width, resized_height) != (width, height):
        image = cv2.resize(
            image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )

    delta_width = target_width - resized_width
    delta_height = target_height - resized_height
    if alignment == "top_left":
        left = 0
        top = 0
        right = delta_width
        bottom = delta_height
    else:
        left = round(delta_width / 2 - 0.1)
        right = round(delta_width / 2 + 0.1)
        top = round(delta_height / 2 - 0.1)
        bottom = round(delta_height / 2 + 0.1)

    output = cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(padding_value, padding_value, padding_value),
    )
    transform = LetterboxTransform(
        original_width=width,
        original_height=height,
        target_width=target_width,
        target_height=target_height,
        resized_width=resized_width,
        resized_height=resized_height,
        scale=scale,
        pad_left=left,
        pad_top=top,
        pad_right=right,
        pad_bottom=bottom,
        alignment=alignment,
    )
    return output, transform
