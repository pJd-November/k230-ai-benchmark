import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from kbench.config import load_config
from kbench.preview import run_preview, validate_source


def video(tmp_path):
    path = tmp_path / 'sample.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (80, 48))
    assert writer.isOpened()
    for value in (20, 80, 140):
        writer.write(np.full((48, 80, 3), value, dtype=np.uint8))
    writer.release()
    return path


def test_offline_stream_is_labelled_and_produces_native_frame(tmp_path):
    source = video(tmp_path)
    output = tmp_path / 'preview'
    result = run_preview(str(source), output)
    assert result['received_frames'] == 3
    assert result['status'] == 'stopped'
    assert result['source_kind'] == 'local_test_video'
    assert result['board_inference'] is False
    assert (output / 'frame.ppm').read_bytes().startswith(b'P6\n')
    assert json.loads((output / 'preview_status.json').read_text())['ended_reason'] == 'end_of_file'


def test_pc_detection_explicitly_not_kpu(tmp_path):
    config = load_config(Path(__file__).resolve().parents[1] / 'experiments/steel_ball_mini.json')
    result = run_preview(str(video(tmp_path)), tmp_path / 'preview', mode='pc', config=config, max_frames=1)
    assert result['inference_device'] == 'PC CPU'
    assert result['board_inference'] is False
    assert result['pc_detection_ms'] >= 0
    assert result['ended_reason'] == 'frame_limit'


def test_stop_flag_ends_loop_and_releases_source(tmp_path, monkeypatch):
    source = video(tmp_path)
    output = tmp_path / 'preview'
    class Capture:
        released = False
        def isOpened(self): return True
        def read(self):
            (output / 'stop.request').touch()
            return True, np.zeros((48, 80, 3), dtype=np.uint8)
        def release(self): self.released = True
    capture = Capture()
    monkeypatch.setattr(cv2, 'VideoCapture', lambda *args: capture)
    result = run_preview(str(source), output)
    assert result['ended_reason'] == 'user_stop'
    assert capture.released


def test_failed_source_produces_explicit_status(tmp_path, monkeypatch):
    source = video(tmp_path)
    class Capture:
        def isOpened(self): return False
        def release(self): pass
    monkeypatch.setattr(cv2, 'VideoCapture', lambda *args: Capture())
    output = tmp_path / 'preview'
    with pytest.raises(RuntimeError, match='无法打开'):
        run_preview(str(source), output)
    assert json.loads((output / 'preview_status.json').read_text(encoding='utf-8'))['status'] == 'failed'


def test_source_does_not_accept_arbitrary_ffmpeg_protocols():
    for source in ('http://example.com/video', 'concat:a|b', 'rtsp://'):
        with pytest.raises(ValueError):
            validate_source(source)
