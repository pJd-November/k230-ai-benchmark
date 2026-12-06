import runpy
from pathlib import Path
import numpy as np
import pytest


def test_difference_avoids_uint8_wraparound():
    code = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/compare_stages.py"))
    diff = code["difference"](np.array([0, 255], dtype=np.uint8), np.array([255, 0], dtype=np.uint8))
    assert diff == {"mae": 255.0, "max_abs": 255.0, "equal_fraction": 0.0}


def test_difference_rejects_broadcast_shape():
    code = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/compare_stages.py"))
    with pytest.raises(ValueError):
        code["difference"](np.zeros((1, 3)), np.zeros((3,)))
