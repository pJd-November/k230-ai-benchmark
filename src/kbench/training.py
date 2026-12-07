"""Local, offline YOLOv8 training with copied data and resumable epoch checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time

from kbench.dataset import load_report, scan_dataset

VALIDATED_ULTRALYTICS = '8.4.104'


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_parameters(request):
    if not isinstance(request, dict):
        raise ValueError('缺少训练参数')
    if request.get('trusted_pt') is not True:
        raise ValueError('须明确确认PT来源可信，加载权重可能执行Python代码')
    result = {}
    for key, default, low, high in [('epochs', 50, 1, 10000), ('imgsz', 320, 64, 2048), ('batch', 8, 1, 512)]:
        value = request.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f'{key}须为{low}至{high}的整数')
        result[key] = value
    if result['imgsz'] % 32:
        raise ValueError('输入尺寸须为32的倍数')
    device = request.get('device', 'cpu')
    if not isinstance(device, str) or not re.fullmatch(r'cpu|\d+', device):
        raise ValueError('v1仅支持cpu或单张CUDA GPU编号，如0；不支持多卡')
    result['device'] = device
    return result


def fresh_report(path):
    report = load_report(path)
    if report['error_count']:
        raise ValueError('数据检查仍有错误，请修正后重新检查')
    current = scan_dataset(report['request'])
    if current['error_count'] or current['source_fingerprint'] != report['source_fingerprint']:
        raise ValueError('数据已改变，请重新检查数据集后开始训练')
    return current


def snapshot_data(report, destination):
    """Copy only checked images/labels; never let Ultralytics cache in the source."""
    import yaml
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    for split in ('train', 'val'):
        (destination / 'images' / split).mkdir(parents=True)
        (destination / 'labels' / split).mkdir(parents=True)
    for record in report['images']:
        relative = Path(record['relative'])
        if relative.is_absolute() or '..' in relative.parts or record['split'] not in ('train', 'val'):
            raise ValueError('检查报告含不安全的图片相对路径')
        image = destination / 'images' / record['split'] / relative
        label = destination / 'labels' / record['split'] / relative.with_suffix('.txt')
        for source, target, expected in [(Path(record['path']), image, record['sha256']),
                                         (Path(record['label']), label, record['label_sha256'])]:
            if expected is None:
                if source.exists():
                    raise ValueError('复制期间源数据改变，请重新检查')
                continue
            raw = source.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError('复制期间源数据改变，请重新检查')
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(raw)
    config = {'path': destination.as_posix(), 'train': 'images/train', 'val': 'images/val',
              'names': dict(enumerate(report['spec']['classes']))}
    yaml_path = destination / 'data.yaml'
    yaml_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    snapshot_request = {'source': str(yaml_path), 'missing_labels': report['spec']['missing_labels']}
    snapshot = scan_dataset(snapshot_request)
    if snapshot['error_count']:
        raise ValueError('训练副本检查失败；原文件未改变')
    return yaml_path, snapshot


def load_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('kind') != 'kbench_yolov8_training' or manifest.get('schema_version') != 1:
        raise ValueError('请选择本工作站生成的training_manifest.json')
    return path, manifest


def resume_inputs(manifest_path):
    path, manifest = load_manifest(manifest_path)
    checkpoint = path.parent / 'resume.pt'
    status = json.loads((path.parent / 'training_status.json').read_text(encoding='utf-8'))
    if not checkpoint.is_file() or not status.get('resume_available') or status['completed_epochs'] >= manifest['parameters']['epochs']:
        raise ValueError('没有未完成训练的可用断点；已完成权重应作为新训练的起点')
    if file_hash(checkpoint) != status.get('resume_sha256'):
        raise ValueError('断点文件已改变，拒绝续训')
    request = {'source': str(path.parent / 'dataset/data.yaml'), 'missing_labels': manifest['missing_labels']}
    report = scan_dataset(request)
    if report['error_count'] or report['source_fingerprint'] != manifest['snapshot_fingerprint']:
        raise ValueError('原训练数据副本已改变，不能直接续训')
    return manifest, report, checkpoint


def finite_metrics(values):
    result = {}
    for key, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        result[str(key)] = number if math.isfinite(number) else None
    return result


def validate_architecture(model):
    config = model.model.yaml
    backbone = [str(layer[2]) for layer in config.get('backbone', [])]
    head = [str(layer[2]) for layer in config.get('head', [])]
    if (model.task != 'detect' or 'C2f' not in backbone or 'SPPF' not in backbone
            or not set(backbone) <= {'Conv', 'C2f', 'SPPF'}
            or not head or head[-1] != 'Detect'
            or not set(head) <= {'Conv', 'C2f', 'Concat', 'nn.Upsample', 'Detect'}):
        raise ValueError('v1仅接入Conv/C2f/SPPF骨干及Detect头的标准YOLOv8检测PT')


class StopBeforeTraining(Exception):
    pass


def run_training(request, output, stop_file):
    parameters = validate_parameters(request)
    output, stop_file = Path(output).resolve(), Path(stop_file).resolve()
    if output.exists():
        raise FileExistsError('训练输出目录已存在，拒绝覆盖；请新建训练任务')
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    status = {'state': 'preparing', 'completed_epochs': 0, 'total_epochs': parameters['epochs'],
              'epoch': 0, 'batch': 0, 'batches': 0, 'metrics': {}, 'resume_available': False,
              'device': parameters['device'], 'message': '检查参数与数据，准备独立训练副本'}
    def save_status():
        status['elapsed_seconds'] = round(time.monotonic() - started, 2)
        atomic_json(output / 'training_status.json', status)
    save_status()
    atomic_json(output / 'training_manifest.json', {
        'schema_version': 1, 'kind': 'kbench_yolov8_training', 'parameters': parameters,
        'preparation_incomplete': True, 'dataset_report': request.get('dataset_report'),
        'initial_model': request.get('checkpoint'), 'resume_source': request.get('resume_manifest')})
    result = None
    try:
        # These settings apply only inside the external worker process.
        os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false', WANDB_MODE='disabled',
                          NO_ALBUMENTATIONS_UPDATE='1', YOLO_VERBOSE='true')
        config_dir = output / 'ultralytics_config'
        config_dir.mkdir()
        os.environ['YOLO_CONFIG_DIR'] = str(config_dir)
        from importlib.metadata import version
        if version('ultralytics') != VALIDATED_ULTRALYTICS:
            raise ValueError(f'训练适配当前仅验证Ultralytics {VALIDATED_ULTRALYTICS}，请使用匹配的现有环境')
        import torch
        if parameters['device'] != 'cpu' and (not torch.cuda.is_available() or int(parameters['device']) >= torch.cuda.device_count()):
            raise ValueError('所选CUDA设备不可用；当前Python可能是CPU版PyTorch，请选cpu或更换已有GPU环境')
        resume_source = request.get('resume_manifest')
        if resume_source:
            previous, report, initial_model = resume_inputs(resume_source)
            if previous['ultralytics_version'] != version('ultralytics'):
                raise ValueError('续训环境版本与原训练不一致')
            parameters = {**previous['parameters'], 'device': parameters['device']}
            status.update(total_epochs=parameters['epochs'])
            save_status()
        else:
            initial_model = Path(request.get('checkpoint', '')).resolve()
            if not initial_model.is_file() or initial_model.suffix.lower() != '.pt':
                raise ValueError('请选择已有本地PT文件，不会自动下载模型')
            report = fresh_report(request.get('dataset_report', ''))
        if stop_file.exists():
            raise StopBeforeTraining()
        source_bytes = sum(Path(p).stat().st_size for p in report['source_files'])
        required_bytes = source_bytes + Path(initial_model).stat().st_size * 8 + 128 * 1024 * 1024
        if shutil.disk_usage(output).free < required_bytes:
            raise ValueError(f'训练目录空间不足；数据副本及检查点预计至少需要{required_bytes // (1024*1024)} MiB（含余量）')
        data_yaml, snapshot = snapshot_data(report, output / 'dataset')
        model_path = output / 'initial.pt'
        source_model_digest = file_hash(initial_model)
        shutil.copy2(initial_model, model_path)
        if file_hash(model_path) != source_model_digest:
            raise ValueError('复制期间源权重改变，请重新选择稳定的本地PT')
        manifest = {'schema_version': 1, 'kind': 'kbench_yolov8_training', 'parameters': parameters,
                    'ultralytics_version': version('ultralytics'), 'torch_version': torch.__version__,
                    'initial_model': str(initial_model), 'initial_sha256': file_hash(model_path),
                    'source_model_sha256': source_model_digest,
                    'source_fingerprint': report['source_fingerprint'], 'snapshot_fingerprint': snapshot['source_fingerprint'],
                    'missing_labels': snapshot['spec']['missing_labels'], 'class_names': snapshot['spec']['classes'],
                    'dataset_report': request.get('dataset_report'), 'resume_source': resume_source,
                    'description': '仅本地训练；独立数据副本；不自动安装、不下载、不接入云端训练日志'}
        if resume_source:
            # Rebase a private copy so resume never rewrites the previous run.
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            if checkpoint.get('optimizer') is None or not 0 <= checkpoint.get('epoch', -1) < parameters['epochs']-1:
                raise ValueError('断点没有可恢复的epoch/optimizer状态')
            checkpoint['train_args'].update(data=str(data_yaml), project=str(output), name='run',
                                             save_dir=str(output / 'run'), device=parameters['device'])
            torch.save(checkpoint, model_path)
            status['completed_epochs'] = checkpoint['epoch'] + 1
            del checkpoint
        manifest['initial_sha256'] = file_hash(model_path)
        atomic_json(output / 'training_manifest.json', manifest)
        from ultralytics import YOLO
        from unittest.mock import patch
        model = YOLO(str(model_path), task='detect')
        validate_architecture(model)

        def on_start(trainer):
            if stop_file.exists():
                raise StopBeforeTraining()
            status.update(state='running', message='本地训练中；停止请求将在完整epoch保存后生效')
            save_status()

        def on_epoch(trainer):
            status.update(epoch=trainer.epoch+1, batch=0, batches=len(trainer.train_loader))
            save_status()

        def on_batch(trainer):
            status['batch'] += 1
            if status['batch'] % 10 == 0 or status['batch'] == status['batches']:
                save_status()

        def on_save(trainer):
            checkpoint_path = output / 'resume.pt'
            temporary = output / 'resume.pt.tmp'
            shutil.copy2(trainer.last, temporary)
            os.replace(temporary, checkpoint_path)
            status.update(completed_epochs=trainer.epoch+1, resume_available=trainer.epoch+1 < trainer.epochs,
                          resume_sha256=file_hash(checkpoint_path),
                          metrics=finite_metrics({**trainer.label_loss_items(trainer.tloss, prefix='train'), **trainer.metrics}))
            if stop_file.exists() and status['resume_available']:
                trainer.stop = True
                status.update(state='stopping', message='本轮已保存，正在完成最终验证并正常停止')
            save_status()
            print(f"KBENCH_TRAIN_EPOCH {status['completed_epochs']}/{trainer.epochs}", flush=True)

        model.add_callback('on_train_start', on_start)
        model.add_callback('on_train_epoch_start', on_epoch)
        model.add_callback('on_train_batch_end', on_batch)
        model.add_callback('on_model_save', on_save)
        # Prevent optional font fetching and third-party telemetry integrations.
        with patch('ultralytics.data.utils.check_font'), \
             patch('ultralytics.engine.trainer.callbacks.add_integration_callbacks'), \
             patch('ultralytics.engine.model.checks.check_pip_update_available'):
            model.train(data=str(data_yaml), epochs=parameters['epochs'], imgsz=parameters['imgsz'],
                        batch=parameters['batch'], device=parameters['device'], workers=0, amp=False,
                        project=str(output), name='run', save_dir=str(output / 'run'), exist_ok=False,
                        save=True, plots=False, cache=False, close_mosaic=0,
                        resume=str(model_path) if resume_source else False)
        user_stopped = stop_file.exists() and status['completed_epochs'] < parameters['epochs']
        if not user_stopped:
            status['resume_available'] = False
        status.update(state='stopped' if user_stopped else 'completed',
                      ended_reason='user_stop' if user_stopped else 'epoch_target' if status['completed_epochs'] >= parameters['epochs'] else 'early_stopping',
                      message='已正常停止，可从保存的断点续训' if status['resume_available'] else '训练已结束；可使用best.pt进行验证或导出')
    except StopBeforeTraining:
        status.update(state='stopped', message='已在训练开始前停止，没有可续训断点')
    except (Exception, KeyboardInterrupt) as exc:
        status.update(state='failed', error=f'{type(exc).__name__}: {exc}', message='训练失败；请查看日志，已有断点不会自动删除')
        raise
    finally:
        save_status()
        best, last = output / 'run/weights/best.pt', output / 'run/weights/last.pt'
        sample_dir = output / 'dataset/images/val'
        sample = next((str(p) for p in sample_dir.rglob('*') if p.is_file()), '') if sample_dir.exists() else ''
        result = {**status, 'directory': str(output), 'manifest': str(output / 'training_manifest.json'),
                  'best': str(best) if best.is_file() else '', 'last': str(last) if last.is_file() else '',
                  'resume': str(output / 'resume.pt') if status['resume_available'] else '', 'sample': sample,
                  'imgsz': parameters['imgsz']}
        atomic_json(output / 'training_result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--stop', required=True)
    args = parser.parse_args()
    run_training(json.loads(Path(args.request).read_text(encoding='utf-8')), args.output, args.stop)


if __name__ == '__main__':
    main()
