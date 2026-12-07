import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from kbench.dataset import scan_dataset
from kbench.gui import Dashboard
from kbench.training import (atomic_json, file_hash, finite_metrics, fresh_report,
                            resume_inputs, run_training, snapshot_data, validate_architecture, validate_parameters)


@pytest.fixture
def training_data(tmp_path):
    source = tmp_path / 'original data'
    for split, value in [('train', 20), ('val', 80)]:
        (source / 'images' / split).mkdir(parents=True)
        (source / 'labels' / split).mkdir(parents=True)
        cv2.imencode('.png', np.full((40, 60, 3), value, np.uint8))[1].tofile(source / 'images' / split / 'a.png')
        (source / 'labels' / split / 'a.txt').write_text('0 .5 .5 .2 .2', encoding='utf-8')
    report = scan_dataset({'source': str(source), 'classes': ['ball']})
    path = tmp_path / 'dataset_report.json'
    path.write_text(json.dumps(report), encoding='utf-8')
    return source, report, path


def test_trust_confirmation_and_numeric_limits():
    with pytest.raises(ValueError, match='来源可信'):
        validate_parameters({})
    assert validate_parameters({'trusted_pt': True}) == {'epochs': 50, 'imgsz': 320, 'batch': 8, 'device': 'cpu'}
    for value in [{'epochs': 0}, {'batch': -1}, {'epochs': True}, {'imgsz': 65}, {'device': '0,1'}, {'device': '-1'}]:
        with pytest.raises(ValueError):
            validate_parameters({'trusted_pt': True, **value})


def test_architecture_check_does_not_require_yaml_filename():
    config = {'backbone': [[-1, 1, name, []] for name in ['Conv', 'C2f', 'SPPF']],
              'head': [[-1, 1, name, []] for name in ['nn.Upsample', 'Concat', 'C2f', 'Detect']]}
    model = SimpleNamespace(task='detect', model=SimpleNamespace(yaml=config))
    validate_architecture(model)
    config['head'][-1][2] = 'Segment'
    with pytest.raises(ValueError, match='YOLOv8'):
        validate_architecture(model)


def test_training_snapshot_is_independent_and_original_is_unchanged(training_data, tmp_path):
    source, report, path = training_data
    original = {p: p.read_bytes() for p in source.rglob('*') if p.is_file()}
    copied_yaml, snapshot = snapshot_data(fresh_report(path), tmp_path / 'snapshot')
    assert copied_yaml.is_file() and snapshot['ready_for_training']
    assert {p: p.read_bytes() for p in original} == original
    (tmp_path / 'snapshot/labels/train/a.txt').write_text('', encoding='utf-8')
    assert (source / 'labels/train/a.txt').read_text(encoding='utf-8') == '0 .5 .5 .2 .2'
    with pytest.raises(FileExistsError):
        snapshot_data(report, tmp_path / 'snapshot')


def test_stale_or_invalid_report_cannot_start_training(training_data):
    source, report, path = training_data
    (source / 'labels/train/a.txt').write_text('0 .5 .5 .3 .3', encoding='utf-8')
    with pytest.raises(ValueError, match='已改变'):
        fresh_report(path)
    report['error_count'] = 1
    path.write_text(json.dumps(report), encoding='utf-8')
    with pytest.raises(ValueError, match='仍有错误'):
        fresh_report(path)


def test_snapshot_rejects_changed_source_and_path_escape(training_data, tmp_path):
    source, report, path = training_data
    report['images'][0]['relative'] = '../escape.png'
    with pytest.raises(ValueError, match='不安全'):
        snapshot_data(report, tmp_path / 'unsafe')
    report['images'][0]['relative'] = 'a.png'
    (source / 'labels/train/a.txt').write_text('', encoding='utf-8')
    with pytest.raises(ValueError, match='复制期间'):
        snapshot_data(report, tmp_path / 'changed')


def test_resume_checks_state_checkpoint_hash_and_dataset_copy(training_data, tmp_path):
    _, report, _ = training_data
    run = tmp_path / 'previous'
    run.mkdir()
    _, snapshot = snapshot_data(report, run / 'dataset')
    checkpoint = run / 'resume.pt'
    checkpoint.write_bytes(b'only a test stub; never deserialized')
    manifest = {'schema_version': 1, 'kind': 'kbench_yolov8_training', 'parameters': {'epochs': 3},
                'missing_labels': 'error', 'snapshot_fingerprint': snapshot['source_fingerprint']}
    atomic_json(run / 'training_manifest.json', manifest)
    status = {'resume_available': True, 'completed_epochs': 1, 'resume_sha256': file_hash(checkpoint)}
    atomic_json(run / 'training_status.json', status)
    assert resume_inputs(run / 'training_manifest.json')[2] == checkpoint
    checkpoint.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='断点文件已改变'):
        resume_inputs(run / 'training_manifest.json')
    status['completed_epochs'] = 3
    atomic_json(run / 'training_status.json', status)
    with pytest.raises(ValueError, match='未完成训练'):
        resume_inputs(run / 'training_manifest.json')


def test_atomic_status_and_metrics_do_not_emit_nan(tmp_path):
    value = finite_metrics({'map': .4, 'loss': float('nan'), 'invalid': 'not a number'})
    assert value == {'map': .4, 'loss': None}
    atomic_json(tmp_path / 'status.json', value)
    atomic_json(tmp_path / 'status.json', {'state': 'running'})
    assert json.loads((tmp_path / 'status.json').read_text()) == {'state': 'running'}
    assert not (tmp_path / 'status.json.tmp').exists()


def test_training_plan_requires_report_and_trusted_local_model(tmp_path):
    app = Dashboard(tmp_path, 'external-engine')
    (tmp_path / 'runs/check').mkdir(parents=True)
    report = tmp_path / 'runs/check/dataset_report.json'
    report.write_text('{}', encoding='utf-8')
    model = tmp_path / 'local.pt'
    model.write_bytes(b'never loaded by launcher')
    request = {'dataset_report': 'runs/check/dataset_report.json', 'checkpoint': str(model), 'trusted_pt': True}
    command = app.plan('train', None, None, None, tmp_path / 'job', {'training': request})[0]
    assert command[:5] == ['external-engine', '-u', '-B', '-m', 'kbench.training']
    with pytest.raises(ValueError, match='可信'):
        app.plan('train', None, None, None, tmp_path / 'job', {'training': {**request, 'trusted_pt': False}})
    with pytest.raises(ValueError, match='本地PT'):
        app.plan('train', None, None, None, tmp_path / 'job', {'training': {**request, 'checkpoint': 'https://example.com/model.pt'}})


def test_stop_training_never_stops_unrelated_task(tmp_path):
    app = Dashboard(tmp_path)
    job = tmp_path / 'runs/gui_jobs/test'
    job.mkdir(parents=True)
    app.job = {'action': 'compile', 'status': 'running', 'directory': 'runs/gui_jobs/test'}
    assert not app.stop_training() and not (job / 'stop.request').exists()
    app.job['action'] = 'train'
    assert app.stop_training() and (job / 'stop.request').is_file()


def test_untrusted_training_and_existing_output_never_overwrite_user_files(tmp_path):
    output = tmp_path / 'existing'
    with pytest.raises(ValueError, match='可信'):
        run_training({}, output, tmp_path / 'stop')
    assert not output.exists()
    output.mkdir()
    original = output / 'user.txt'
    original.write_text('preserve me', encoding='utf-8')
    with pytest.raises(FileExistsError, match='拒绝覆盖'):
        run_training({'trusted_pt': True}, output, tmp_path / 'stop')
    assert original.read_text(encoding='utf-8') == 'preserve me'
