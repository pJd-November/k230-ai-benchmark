import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest
import yaml

from kbench.annotation import discover_labelimg, labelimg_command
from kbench.dataset import class_names, export_yaml, render_image, resolve_request, scan_dataset
from kbench.gui import Dashboard


@pytest.fixture
def data(tmp_path):
    root = tmp_path / '数据集 with spaces'
    for split, value, shape in [('train', 20, (40, 60)), ('val', 80, (50, 80))]:
        (root / 'images' / split).mkdir(parents=True)
        (root / 'labels' / split).mkdir(parents=True)
        image = root / 'images' / split / '钢球.png'
        cv2.imencode('.png', np.full((*shape, 3), value, np.uint8))[1].tofile(image)
        (root / 'labels' / split / '钢球.txt').write_text('0 .5 .5 .2 .4\n', encoding='utf-8')
        (root / 'labels' / split / 'classes.txt').write_text('钢球\n', encoding='utf-8')
    return root, {'source': str(root), 'name': '钢球检查'}


def save_report(tmp_path, report):
    path = tmp_path / 'dataset_report.json'
    path.write_text(json.dumps(report, ensure_ascii=False), encoding='utf-8')
    return path


def test_model_free_scan_supports_mixed_sizes_and_preserves_sources(data):
    root, request = data
    before = {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    report = scan_dataset(request)
    assert report['ready_for_training']
    assert report['error_count'] == 0
    assert report['spec']['classes'] == ['钢球']
    assert report['summary']['train']['class_boxes'] == [1]
    assert report['summary']['val']['dimensions'] == [[80, 50]]
    assert before == {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert len(report['source_files']) == 6


@pytest.mark.parametrize('text', ['0 nan .5 .2 .2', '1 .5 .5 .2 .2', '0 .95 .5 .2 .2',
                                 '0 .5 .5 0 .2', '0 .5 .5 .2 .2 .3', '0.5 .5 .5 .2 .2'])
def test_invalid_boxes_are_reported_with_filename_and_line(data, text):
    root, request = data
    label = root / 'labels/train/钢球.txt'
    label.write_text('\n' + text, encoding='utf-8')
    report = scan_dataset(request)
    error = next(p for p in report['issues'] if p['code'] == 'INVALID_BOX')
    assert error['line'] == 2 and error['label'] == str(label)
    assert report['error_count'] >= 1 and not report['ready_for_training']


def test_missing_empty_and_orphan_labels_are_distinct(data):
    root, request = data
    (root / 'labels/train/钢球.txt').unlink()
    (root / 'labels/val/钢球.txt').write_text('', encoding='utf-8')
    (root / 'labels/val/orphan.txt').write_text('0 .5 .5 .2 .2', encoding='utf-8')
    report = scan_dataset(request)
    assert report['error_count'] == 1
    assert {p['code'] for p in report['issues']} == {'MISSING_LABEL', 'ORPHAN_LABEL'}
    assert report['summary']['val']['background'] == 1
    allowed = scan_dataset({**request, 'missing_labels': 'background'})
    assert allowed['ready_for_training'] and allowed['warning_count'] == 2


def test_exact_train_validation_leakage_blocks_export(data, tmp_path):
    root, request = data
    shutil.copy2(root / 'images/train/钢球.png', root / 'images/val/钢球.png')
    report = scan_dataset(request)
    assert any(p['code'] == 'SPLIT_LEAKAGE' and p['severity'] == 'error' for p in report['issues'])
    with pytest.raises(ValueError, match='阻断错误'):
        export_yaml(save_report(tmp_path, report), tmp_path / 'station')


def test_corrupt_images_and_same_stem_are_actionable(data):
    root, request = data
    (root / 'images/train/bad.jpg').write_bytes(b'not an image')
    (root / 'images/val/钢球.jpg').write_bytes(b'not an image either')
    report = scan_dataset(request)
    assert {'IMAGE_DECODE', 'AMBIGUOUS_IMAGE', 'MISSING_LABEL'} <= {p['code'] for p in report['issues']}


def test_labelimg_class_order_mismatch_is_an_error(data):
    root, request = data
    (root / 'labels/val/classes.txt').write_text('wrong\n', encoding='utf-8')
    assert any(p['code'] == 'CLASS_NAMES_MISMATCH' for p in scan_dataset(request)['issues'])


def test_yaml_paths_are_explicit_and_never_execute_download(data, tmp_path):
    root, _ = data
    config = root / 'data.yaml'
    config.write_text(yaml.safe_dump({'path': '.', 'train': 'images/train', 'val': 'images/val',
                                     'names': {0: '钢球'}, 'download': 'raise RuntimeError("must not execute")'}, allow_unicode=True), encoding='utf-8')
    report = scan_dataset({'source': str(config)})
    assert report['ready_for_training'] and report['spec']['root'] == str(root)
    with pytest.raises(ValueError, match='不一致'):
        resolve_request({'source': str(config), 'classes': ['wrong']})
    with pytest.raises(ValueError, match='连续整数'):
        class_names({1: 'wrong'})
    with pytest.raises(ValueError, match='连续整数'):
        class_names({0.5: 'wrong'})
    config.write_text('!!python/object/apply:os.system ["must_not_execute"]', encoding='utf-8')
    with pytest.raises(yaml.YAMLError):
        scan_dataset({'source': str(config)})


def test_empty_split_blocks_export_and_nested_layout_is_supported(data):
    root, request = data
    shutil.move(str(root / 'images/train'), root / 'images/old_train')
    (root / 'images/train').mkdir()
    report = scan_dataset(request)
    assert any(p['code'] == 'EMPTY_SPLIT' for p in report['issues'])
    assert not report['ready_for_training']
    for split in ('train', 'val'):
        (root / split).mkdir()
        # Restore a populated train split while changing to root/train/images.
        source = root / 'images' / ('old_train' if split == 'train' else split)
        shutil.move(str(source), root / split / 'images')
        shutil.move(str(root / 'labels' / split), root / split / 'labels')
    (root / 'images/train').rmdir()
    assert scan_dataset(request)['ready_for_training']


def test_yaml_list_splits_are_rejected_explicitly(data):
    root, _ = data
    config = root / 'data.yaml'
    config.write_text(yaml.safe_dump({'train': ['images/train'], 'val': 'images/val', 'names': ['ball']}), encoding='utf-8')
    with pytest.raises(ValueError, match='不支持列表'):
        resolve_request({'source': str(config)})


def test_export_references_existing_data_and_rejects_stale_report(data, tmp_path):
    root, request = data
    report = scan_dataset(request)
    path = save_report(tmp_path, report)
    result = export_yaml(path, tmp_path / 'station')
    config = yaml.safe_load(Path(result['yaml']).read_text(encoding='utf-8'))
    assert Path(config['train']) == root / 'images/train'
    assert config['names'] == {0: '钢球'}
    assert scan_dataset({'source': result['yaml']})['ready_for_training']
    assert export_yaml(path, tmp_path / 'station')['yaml'] != result['yaml']
    (root / 'labels/train/钢球.txt').write_text('0 .5 .5 .3 .3', encoding='utf-8')
    with pytest.raises(ValueError, match='已改变'):
        export_yaml(path, tmp_path / 'station')
    with pytest.raises(ValueError, match='已改变'):
        render_image(path, 0, tmp_path / 'stale.ppm')


def test_preview_uses_external_decode_and_preserves_label_boxes(data, tmp_path):
    root, request = data
    report = scan_dataset(request)
    result = render_image(save_report(tmp_path, report), 0, tmp_path / 'frame.ppm')
    assert result['width'] == 60 and result['height'] == 40
    assert (tmp_path / 'frame.ppm').read_bytes().startswith(b'P6\n60 40\n255\n')
    assert report['images'][0]['boxes'][0]['xywh'] == [.5, .5, .2, .4]


def test_external_labelimg_command_uses_explicit_paths(data, tmp_path):
    root, _ = data
    executable = tmp_path / 'existing annotation env/labelImg.exe'
    executable.parent.mkdir()
    executable.write_bytes(b'fake for argv test only')
    command = labelimg_command(executable, root / 'images/train/钢球.png', root / 'labels/train/classes.txt', root / 'labels/train')
    assert command == list(map(str, (executable, root / 'images/train/钢球.png', root / 'labels/train/classes.txt', root / 'labels/train')))
    with pytest.raises(ValueError, match='已有LabelImg'):
        labelimg_command(tmp_path / 'missing.exe', *command[1:])


def test_dataset_task_plan_does_not_require_model(tmp_path):
    app = Dashboard(tmp_path, 'external-python')
    command = app.plan('dataset_scan', None, None, None, tmp_path / 'job', {'dataset': {'source': 'test'}})[0]
    assert command[:6] == ['external-python', '-u', '-B', '-m', 'kbench.dataset', 'scan']
    (tmp_path / 'runs/check').mkdir(parents=True)
    report = tmp_path / 'runs/check/dataset_report.json'
    report.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='索引'):
        app.plan('dataset_preview', None, None, None, tmp_path / 'job', {'dataset_report': 'runs/check/dataset_report.json', 'image_index': -1})
    (tmp_path / 'outside.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='检查报告'):
        app.plan('dataset_export', None, None, None, tmp_path / 'job', {'dataset_report': 'outside.json'})


def test_labelimg_discovery_reads_existing_conda_registry_only(tmp_path, monkeypatch):
    user = tmp_path / 'user'
    (user / '.conda').mkdir(parents=True)
    environment = tmp_path / 'existing env'
    (environment / 'Scripts').mkdir(parents=True)
    tool = environment / 'Scripts/labelImg.exe'
    tool.write_bytes(b'test stub')
    (user / '.conda/environments.txt').write_text(str(environment) + '\n' + str(tmp_path/'missing') + '\n', encoding='utf-8')
    monkeypatch.setattr(Path, 'home', lambda: user)
    assert discover_labelimg() == [str(tool)]


def test_within_split_duplicate_is_warning_not_cross_split_error(data):
    root, request = data
    shutil.copy2(root / 'images/train/钢球.png', root / 'images/train/copy.png')
    shutil.copy2(root / 'labels/train/钢球.txt', root / 'labels/train/copy.txt')
    report = scan_dataset(request)
    assert report['ready_for_training']
    assert any(p['code'] == 'DUPLICATE_IMAGE' and p['severity'] == 'warning' for p in report['issues'])
