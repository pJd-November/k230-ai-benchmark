"""Read-only YOLO detection dataset checks and explicit training-YAML export."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import uuid

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def class_names(value):
    if isinstance(value, dict):
        if any(isinstance(k, bool) or not re.fullmatch(r'\d+', str(k)) for k in value):
            raise ValueError('names的类别ID须为从0开始的连续整数')
        try:
            pairs = sorted((int(k), v) for k, v in value.items())
        except (ValueError, TypeError):
            raise ValueError('names的类别ID须为从0开始的连续整数') from None
        if [k for k, _ in pairs] != list(range(len(pairs))):
            raise ValueError('names的类别ID须为从0开始的连续整数')
        value = [v for _, v in pairs]
    if not isinstance(value, list) or not value or any(not isinstance(v, str) or not v.strip() or '\n' in v or '\r' in v for v in value):
        raise ValueError('需要非空类别名称列表；可填写类别或提供names/classes.txt')
    result = [v.strip() for v in value]
    if len(set(result)) != len(result):
        raise ValueError('类别名称不能重复')
    return result


def labels_directory(images):
    parts = list(images.parts)
    indices = [i for i, p in enumerate(parts) if p == 'images']
    if not indices:
        raise ValueError(f'图片目录须包含images路径段，以匹配Ultralytics的labels规则：{images}')
    parts[indices[-1]] = 'labels'
    return Path(*parts)


def resolve_request(request):
    if not isinstance(request, dict) or not isinstance(request.get('source'), str) or not request['source'].strip():
        raise ValueError('请选择标准数据集根目录或data.yaml')
    source = Path(request['source']).resolve()
    classes = request.get('classes') or None
    if source.is_file() and source.suffix.lower() in {'.yaml', '.yml'}:
        import yaml
        config = yaml.safe_load(source.read_text(encoding='utf-8-sig'))
        if not isinstance(config, dict):
            raise ValueError('data.yaml须为映射，包含train、val和names')
        root_value = config.get('path') or '.'
        if not isinstance(root_value, str):
            raise ValueError('data.yaml的path须为本地目录')
        root = Path(root_value)
        root = (root if root.is_absolute() else source.parent / root).resolve()
        splits = {}
        for split in ('train', 'val'):
            value = config.get(split)
            if not isinstance(value, str) or not value:
                raise ValueError('v1仅支持train/val各一个本地图片目录，不支持列表、图片清单或下载数据集')
            folder = Path(value)
            splits[split] = (folder if folder.is_absolute() else root / folder).resolve()
            if not splits[split].is_dir():
                raise ValueError(f'{split}图片目录不存在：{splits[split]}；相对路径按YAML文件所在目录解析，请核对path')
        yaml_classes = class_names(config.get('names'))
        if classes and class_names(classes) != yaml_classes:
            raise ValueError('填写的类别与data.yaml的names不一致；请清空类别输入或修正配置')
        classes = yaml_classes
        source_yaml = str(source)
    elif source.is_dir():
        root, source_yaml = source, None
        splits = {}
        for split in ('train', 'val'):
            candidates = [p for p in (root / 'images' / split, root / split / 'images') if p.is_dir()]
            if len(candidates) != 1:
                raise ValueError(f'请提供唯一的images/{split}或{split}/images目录；v1不自动划分数据')
            splits[split] = candidates[0].resolve()
        if not classes:
            for path in (root / 'classes.txt', *(labels_directory(v) / 'classes.txt' for v in splits.values())):
                if path.is_file():
                    classes = path.read_text(encoding='utf-8-sig').splitlines()
                    break
    else:
        raise ValueError('数据源不存在，或不是目录/YAML文件')
    classes = class_names(classes)
    name = request.get('name') or root.name
    if not isinstance(name, str) or not name.strip() or len(name) > 100:
        raise ValueError('数据集名称须为1至100字')
    missing = request.get('missing_labels', 'error')
    if missing not in ('error', 'background'):
        raise ValueError('缺失标签策略无效')
    return {'name': name.strip(), 'root': str(root), 'source_yaml': source_yaml,
            'classes': classes, 'splits': {k: {'images': str(v), 'labels': str(labels_directory(v))} for k, v in splits.items()},
            'missing_labels': missing}


def scan_dataset(request):
    import cv2
    import numpy as np
    spec = resolve_request(request)
    classes = spec['classes']
    issues, records, files, seen = [], [], {}, {}
    summaries = {}

    def issue(code, message, split='', image='', label='', line=None, severity='error'):
        issues.append({'code': code, 'message': message, 'split': split, 'image': image,
                       'label': label, 'line': line, 'severity': severity})

    def read(path):
        data = path.read_bytes()
        files[str(path)] = sha(data)
        return data

    if spec['source_yaml']:
        read(Path(spec['source_yaml']))
    for split, paths in spec['splits'].items():
        image_dir, label_dir = Path(paths['images']), Path(paths['labels'])
        images = sorted(p for p in image_dir.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            issue('EMPTY_SPLIT', '图片目录中没有jpg/jpeg/png/bmp图片', split)
        expected_labels, stems = set(), {}
        summary = {'images': len(images), 'boxes': 0, 'background': 0, 'missing_labels': 0,
                   'dimensions': [], 'class_boxes': [0] * len(classes), 'class_images': [0] * len(classes)}
        geometries = set()
        for number, image in enumerate(images, 1):
            relative = image.relative_to(image_dir)
            label = label_dir / relative.with_suffix('.txt')
            expected_labels.add(str(label))
            record = {'split': split, 'path': str(image), 'relative': relative.as_posix(), 'label': str(label),
                      'width': None, 'height': None, 'sha256': None, 'label_sha256': None, 'boxes': []}
            first_issue = len(issues)
            stem = relative.with_suffix('').as_posix().casefold()
            if stem in stems:
                issue('AMBIGUOUS_IMAGE', '同路径同名图片对应同一标签，需人工确认', split, str(image), str(label))
            stems[stem] = str(image)
            try:
                raw = read(image)
                record['sha256'] = sha(raw)
                decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if decoded is None:
                    raise ValueError('无法解码')
                record['height'], record['width'] = map(int, decoded.shape[:2])
                geometries.add((record['width'], record['height']))
            except (OSError, ValueError, cv2.error) as exc:
                issue('IMAGE_DECODE', f'图片读取或解码失败：{exc}', split, str(image), str(label))
            digest = record['sha256']
            if digest:
                previous = seen.get(digest)
                if previous:
                    cross = previous['split'] != split
                    issue('SPLIT_LEAKAGE' if cross else 'DUPLICATE_IMAGE',
                          '文件内容完全相同：' + previous['path'], split, str(image), str(label),
                          severity='error' if cross else 'warning')
                else:
                    seen[digest] = record
            try:
                if not label.is_file():
                    summary['missing_labels'] += 1
                    issue('MISSING_LABEL', '缺少同名txt；确认背景图可使用空txt或显式允许缺失标签作为背景',
                          split, str(image), str(label), severity='warning' if spec['missing_labels'] == 'background' else 'error')
                else:
                    label_bytes = read(label)
                    record['label_sha256'] = sha(label_bytes)
                    for line_number, line in enumerate(label_bytes.decode('utf-8-sig').splitlines(), 1):
                        if not line.strip():
                            continue
                        try:
                            parts = line.split()
                            if len(parts) != 5:
                                raise ValueError('要求class_id x_center y_center width height，共5列；不支持分割/姿态标注')
                            class_id = int(parts[0])
                            if not 0 <= class_id < len(classes):
                                raise ValueError('类别ID超出names范围')
                            x, y, w, h = map(float, parts[1:])
                            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h)) or min(w, h) <= 0:
                                raise ValueError('坐标须为有限的0到1归一化值，宽高须大于0')
                            if min(x-w/2, y-h/2) < -1e-6 or max(x+w/2, y+h/2) > 1+1e-6:
                                raise ValueError('标注框边缘超出图片范围')
                            record['boxes'].append({'class_id': class_id, 'xywh': [x, y, w, h], 'line': line_number})
                        except ValueError as exc:
                            issue('INVALID_BOX', str(exc), split, str(image), str(label), line_number)
            except (OSError, UnicodeError) as exc:
                issue('LABEL_READ', f'无法读取UTF-8标签：{exc}', split, str(image), str(label))
            record['issue_indices'] = list(range(first_issue, len(issues)))
            records.append(record)
            present = set()
            for box in record['boxes']:
                cid = box['class_id']
                summary['class_boxes'][cid] += 1
                present.add(cid)
            for cid in present:
                summary['class_images'][cid] += 1
            summary['boxes'] += len(record['boxes'])
            if not record['boxes'] and not any(p['severity'] == 'error' for p in issues[first_issue:]):
                summary['background'] += 1
            if number % 100 == 0 or number == len(images):
                print(f'[数据集] {split}: {number}/{len(images)}', flush=True)
        summary['dimensions'] = [list(v) for v in sorted(geometries)]
        summaries[split] = summary
        if label_dir.is_dir():
            for label in sorted(label_dir.rglob('*')):
                if not label.is_file() or label.suffix.lower() != '.txt':
                    continue
                try:
                    data = read(label)
                    if label.name == 'classes.txt':
                        if class_names(data.decode('utf-8-sig').splitlines()) != classes:
                            issue('CLASS_NAMES_MISMATCH', 'classes.txt与所选类别顺序不一致', split, label=str(label))
                    elif str(label) not in expected_labels:
                        issue('ORPHAN_LABEL', '标签没有对应的支持格式图片', split, label=str(label), severity='warning')
                except (OSError, UnicodeError, ValueError) as exc:
                    issue('LABEL_READ', str(exc), split, label=str(label))
    root_classes = Path(spec['root']) / 'classes.txt'
    if root_classes.is_file() and str(root_classes) not in files:
        try:
            data = read(root_classes)
            if class_names(data.decode('utf-8-sig').splitlines()) != classes:
                issue('CLASS_NAMES_MISMATCH', '根目录classes.txt与所选类别不一致', label=str(root_classes))
        except (OSError, UnicodeError, ValueError) as exc:
            issue('LABEL_READ', str(exc), label=str(root_classes))
    errors = sum(v['severity'] == 'error' for v in issues)
    warnings = len(issues) - errors
    fingerprint = sha(json.dumps({'spec': spec, 'files': files}, sort_keys=True, ensure_ascii=False).encode())
    return {'schema_version': 1, 'kind': 'yolo_dataset_check', 'spec': spec, 'request': request,
            'images': records, 'issues': issues, 'summary': summaries,
            'error_count': errors, 'warning_count': warnings, 'ready_for_training': errors == 0,
            'source_fingerprint': fingerprint, 'source_files': files,
            'validation_scope': '文件字节重复检查；不是近重复、采集批次或人工标注正确性检查'}


def load_report(path):
    report = json.loads(Path(path).read_text(encoding='utf-8'))
    if report.get('kind') != 'yolo_dataset_check' or report.get('schema_version') != 1:
        raise ValueError('请选择YOLO数据集检查报告dataset_report.json')
    return report


def render_image(report_path, index, output):
    import cv2
    import numpy as np
    report = load_report(report_path)
    if not 0 <= index < len(report['images']):
        raise ValueError('图片索引越界')
    record = report['images'][index]
    image = Path(record['path'])
    raw = image.read_bytes()
    label = Path(record['label'])
    if sha(raw) != record['sha256'] or (sha(label.read_bytes()) if label.is_file() else None) != record['label_sha256']:
        raise ValueError('图片或标签已改变，请重新检查数据集后浏览')
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError('该图片无法解码，请查看问题清单')
    ratio = min(1280/frame.shape[1], 800/frame.shape[0], 1)
    if ratio < 1:
        frame = cv2.resize(frame, (max(1, round(frame.shape[1]*ratio)), max(1, round(frame.shape[0]*ratio))))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    output = Path(output)
    output.write_bytes(f'P6\n{w} {h}\n255\n'.encode() + rgb.tobytes())
    return {'index': index, 'width': w, 'height': h, 'frame': str(output)}


def export_yaml(report_path, project):
    import yaml
    report = load_report(report_path)
    if report['error_count']:
        raise ValueError('检查报告仍有阻断错误，修正后重新检查再导出')
    current = scan_dataset(report['request'])
    if current['source_fingerprint'] != report['source_fingerprint'] or current['error_count']:
        raise ValueError('源数据或类别配置已改变，请重新检查后导出')
    destination = Path(project).resolve() / 'datasets' / 'prepared' / ('data_' + uuid.uuid4().hex[:12])
    destination.mkdir(parents=True, exist_ok=False)
    spec = current['spec']
    config = {'path': Path(spec['root']).as_posix(),
              **{k: Path(v['images']).as_posix() for k, v in spec['splits'].items()},
              'names': dict(enumerate(spec['classes']))}
    target = destination / 'data.yaml'
    with target.open('x', encoding='utf-8') as stream:
        yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
    (destination / 'source_manifest.json').write_text(json.dumps({
        'source_report': str(Path(report_path).resolve()), 'source_fingerprint': current['source_fingerprint'],
        'source_files': current['source_files'], 'warning_count': current['warning_count'],
        'images_are_referenced_not_copied': True}, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'yaml': str(target), 'source_report': str(Path(report_path).resolve()),
            'message': '仅导出训练配置，图片/标签仍引用原目录；本阶段未启动训练'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['scan', 'render', 'export'])
    parser.add_argument('--request')
    parser.add_argument('--report')
    parser.add_argument('--index', type=int)
    parser.add_argument('--project')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    reserved = [output]
    if args.action == 'scan':
        reserved.append(output.parent / 'labelimg_classes.txt')
    elif args.action == 'render':
        reserved.append(output.parent / 'dataset_frame.ppm')
    if any(path.exists() for path in reserved):
        raise FileExistsError('输出目录含旧会话文件，请使用新的输出位置')
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.action == 'scan':
        result = scan_dataset(json.loads(Path(args.request).read_text(encoding='utf-8')))
        (output.parent / 'labelimg_classes.txt').write_text('\n'.join(result['spec']['classes'])+'\n', encoding='utf-8')
        print(f"[数据集] 检查完成：{len(result['images'])}张；错误{result['error_count']}，警告{result['warning_count']}", flush=True)
    elif args.action == 'render':
        result = render_image(args.report, args.index, output.parent / 'dataset_frame.ppm')
    else:
        result = export_yaml(args.report, args.project)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
