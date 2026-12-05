"""Small static HTML report used to validate the reporting boundary."""

from __future__ import annotations

from html import escape
from pathlib import Path

from kbench.metrics.latency import summarize_latency


def _percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def _milliseconds(value: float) -> str:
    return f"{value:.3f} ms"


def write_benchmark_report(output: Path, result: dict[str, object]) -> None:
    """Write a self-contained report for one real K230 benchmark run."""

    accuracy = result["accuracy"]  # type: ignore[index]
    board = accuracy["board_int8"]  # type: ignore[index]
    reference = accuracy["reference_fp32"]  # type: ignore[index]
    delta = accuracy["delta_board_minus_reference"]  # type: ignore[index]
    latency = result["latency"]  # type: ignore[index]
    integrity = result["integrity"]  # type: ignore[index]
    system = result["system"]  # type: ignore[index]
    pipeline = latency["pipeline_ms"]  # type: ignore[index]
    kpu = latency["kpu_inference_ms"]  # type: ignore[index]

    def accuracy_row(label: str, data: dict[str, float]) -> str:
        return (
            f"<tr><td>{escape(label)}</td><td>{_percent(data['precision'])}</td>"
            f"<td>{_percent(data['recall'])}</td><td>{_percent(data['map50'])}</td>"
            f"<td>{_percent(data['map50_95'])}</td></tr>"
        )

    def latency_row(label: str, data: dict[str, float]) -> str:
        return (
            f"<tr><td>{escape(label)}</td><td>{_milliseconds(data['mean_ms'])}</td>"
            f"<td>{_milliseconds(data['p50_ms'])}</td>"
            f"<td>{_milliseconds(data['p90_ms'])}</td>"
            f"<td>{_milliseconds(data['p95_ms'])}</td>"
            f"<td>{_milliseconds(data['p99_ms'])}</td></tr>"
        )

    accuracy_rows = "".join(
        (
            accuracy_row("K230 INT8", board),
            accuracy_row("ONNX FP32", reference),
            accuracy_row("差值（板端-参考）", delta),
        )
    )
    latency_labels = {
        "preprocess_ms": "Ai2d预处理",
        "kpu_inference_ms": "KPU推理",
        "postprocess_ms": "解码与NMS",
        "pipeline_ms": "算法链路",
        "image_load_ms": "SD卡图片读取",
        "image_to_result_ms": "图片读取到结果",
    }
    latency_rows = "".join(
        latency_row(label, latency[key])  # type: ignore[arg-type,index]
        for key, label in latency_labels.items()
    )
    status_class = "ok" if result["status"] == "ok" else "warn"
    model_hash = escape(str(system.get("model_sha256", "unknown")))
    dataset_hash = escape(str(system.get("dataset_sha256", "unknown")))
    firmware_data = system.get("firmware", "unknown")
    if isinstance(firmware_data, dict):
        firmware_text = (
            f"{firmware_data.get('image', 'unknown')} | "
            f"CanMV {firmware_data.get('canmv_version', 'unknown')} | "
            f"nncase runtime {firmware_data.get('nncase_runtime_version', 'unknown')}"
        )
    else:
        firmware_text = str(firmware_data)
    firmware = escape(firmware_text)
    preprocess = result["preprocess"]  # type: ignore[index]
    preprocess_text = escape(
        f"{preprocess.get('color', 'unknown')} / "
        f"{preprocess.get('layout', 'unknown')} / "
        f"letterbox {preprocess.get('letterbox_alignment', 'unknown')} / "
        f"padding {preprocess.get('padding_value', 'unknown')}"
    )
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(str(result['experiment']))} / K230评测报告</title>
<style>
:root{{--bg:#08111f;--panel:#101d30;--line:#263954;--text:#edf5ff;--muted:#9db0ca;--cyan:#45d4d0;--amber:#ffca72;}}
*{{box-sizing:border-box}}body{{margin:0;background:linear-gradient(145deg,#07101d,#0c1930);color:var(--text);font-family:system-ui,"Microsoft YaHei",sans-serif}}
main{{max-width:1180px;margin:auto;padding:46px 24px 72px}}h1{{font-size:clamp(30px,5vw,54px);margin:8px 0}}h2{{margin-top:38px}}.eyebrow{{color:var(--cyan);letter-spacing:.16em;font-size:12px}}
.status{{display:inline-block;padding:6px 10px;border-radius:999px;background:#153c37;color:#8dffe8}}.status.warn{{background:#443619;color:var(--amber)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;margin:26px 0}}.card{{background:rgba(16,29,48,.94);border:1px solid var(--line);border-radius:15px;padding:18px}}.card span{{display:block;color:var(--muted);font-size:13px}}.card strong{{display:block;font-size:28px;margin-top:8px}}
.panel{{background:rgba(16,29,48,.88);border:1px solid var(--line);border-radius:16px;padding:18px;overflow:auto}}table{{border-collapse:collapse;width:100%;min-width:680px}}th,td{{padding:12px;border-bottom:1px solid var(--line);text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{color:var(--muted);font-size:13px}}code{{color:#a9fff1;word-break:break-all}}.note{{color:var(--muted);line-height:1.7}}
</style></head><body><main>
<div class="eyebrow">KBENCH / DONGSHANPI K230 / REAL DEVICE</div>
<h1>{escape(str(result['experiment']))}</h1>
<span class="status {status_class}">{escape(str(result['status']))}</span>
<div class="grid">
  <div class="card"><span>板端 mAP50</span><strong>{_percent(board['map50'])}</strong></div>
  <div class="card"><span>板端 mAP50-95</span><strong>{_percent(board['map50_95'])}</strong></div>
  <div class="card"><span>KPU 平均延迟</span><strong>{kpu['mean_ms']:.2f} ms</strong></div>
  <div class="card"><span>算法链路 P95</span><strong>{pipeline['p95_ms']:.2f} ms</strong></div>
  <div class="card"><span>算法链路 FPS</span><strong>{latency['pipeline_fps_from_mean']:.2f}</strong></div>
  <div class="card"><span>样本完整性</span><strong>{integrity['board_samples']}/{integrity['expected_samples']}</strong></div>
</div>
<h2>精度对比</h2><div class="panel"><table><thead><tr><th>运行端</th><th>Precision@0.25</th><th>Recall@0.25</th><th>mAP50</th><th>mAP50-95</th></tr></thead><tbody>{accuracy_rows}</tbody></table></div>
<h2>板端延迟</h2><div class="panel"><table><thead><tr><th>阶段</th><th>Mean</th><th>P50</th><th>P90</th><th>P95</th><th>P99</th></tr></thead><tbody>{latency_rows}</tbody></table></div>
<h2>复现信息</h2><div class="panel"><p>模型 SHA256：<code>{model_hash}</code></p><p>数据集 SHA256：<code>{dataset_hash}</code></p><p>预处理：<code>{preprocess_text}</code></p><p>固件：<code>{firmware}</code></p><p>未报告失败：<strong>{integrity['unreported_failures']}</strong>；总失败记录：<strong>{integrity['failure_count']}</strong></p></div>
<p class="note">固定验证集模式，置信度0.001收集候选，0.25报告Precision/Recall；AP使用IoU 0.50:0.95与101点插值。摄像头、显示和串口输出均不在计时区间内。</p>
</main></body></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")


def write_demo_report(output: Path) -> None:
    """Write an explicitly illustrative report without external dependencies."""

    illustrative_samples = [11.8, 12.0, 12.1, 12.3, 12.4, 12.8, 13.0, 13.2]
    summary = summarize_latency(illustrative_samples)
    output.parent.mkdir(parents=True, exist_ok=True)
    cards = "".join(
        f'<div class="card"><span>{escape(key)}</span><strong>{value:.2f}</strong></div>'
        for key, value in summary.items()
        if key != "count"
    )
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>K230 Bench 演示报告</title>
  <style>
    body {{ margin: 0; font-family: system-ui, sans-serif; background: #0b1020; color: #eaf0ff; }}
    main {{ max-width: 960px; margin: 0 auto; padding: 56px 24px; }}
    .notice {{ color: #ffdd85; background: #30270c; padding: 12px 16px; border-radius: 10px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit,minmax(180px,1fr)); gap: 14px; margin-top: 24px; }}
    .card {{ background: #151d35; padding: 18px; border: 1px solid #26304d; border-radius: 14px; }}
    .card span {{ display: block; color: #91a0c5; font-size: 13px; }}
    .card strong {{ display: block; margin-top: 8px; font-size: 26px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 28px; }}
    th, td {{ padding: 12px; border-bottom: 1px solid #26304d; text-align: left; }}
  </style>
</head>
<body><main>
  <p>K230 BENCH / REPORT PREVIEW</p>
  <h1>MobileNetV2 INT8</h1>
  <p class="notice">这是用于验证报告通路的示意数据，不是K230实测结果。</p>
  <div class="grid">{cards}</div>
  <table>
    <tr><th>项目</th><th>状态</th></tr>
    <tr><td>配置校验</td><td>通过</td></tr>
    <tr><td>nncase转换</td><td>等待里程碑1接入</td></tr>
    <tr><td>K230板端运行</td><td>等待里程碑1接入</td></tr>
    <tr><td>HTML报告</td><td>骨架可用</td></tr>
  </table>
</main></body></html>"""
    output.write_text(html, encoding="utf-8")
