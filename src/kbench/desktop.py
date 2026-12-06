"""Native Tk desktop client; no HTTP listener, browser or embedded web view."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from kbench.gui import Dashboard


BG, PANEL, FIELD, TEXT, MUTED, ACCENT = "#0b1119", "#142131", "#0f1925", "#edf4fc", "#acbdce", "#62e2bc"


def read_report(root, relative):
    directory = (root / relative).resolve()
    if not directory.is_relative_to(root / "runs"):
        raise ValueError("报告必须位于项目runs目录")
    return json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))


class Desktop:
    def __init__(self, window, project, python):
        self.window = window
        self.project = Path(project).resolve()
        self.engine = str(Path(python).resolve())
        self.backend = Dashboard(self.project, self.engine)
        self.catalog = {}
        self.last_job = None
        self.last_status = None
        self.fields = {}
        self.actions = []
        self.reports = []
        window.title("K230 Bench · 桌面评测客户端")
        width = min(1220, window.winfo_screenwidth() - 60)
        height = min(860, window.winfo_screenheight() - 90)
        window.geometry(f"{width}x{height}")
        window.minsize(min(980, width), min(700, height))
        window.configure(background=BG)
        self._style()
        self._build()
        self.refresh()
        window.bind("<Control-r>", lambda _: self.start("example"))
        window.protocol("WM_DELETE_WINDOW", self.close)
        window.after(350, self.poll)

    def _style(self):
        style = ttk.Style(self.window)
        style.theme_use("clam")
        style.configure(".", font=("Microsoft YaHei UI", 10), background=PANEL, foreground=TEXT)
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 22, "bold"))
        style.configure("TButton", background="#263c51", padding=(12, 8), borderwidth=0)
        style.map("TButton", background=[("active", "#35556c")], foreground=[("disabled", "#738494")])
        style.configure("Accent.TButton", background=ACCENT, foreground="#092c22", font=("Microsoft YaHei UI", 10, "bold"))
        style.map("Accent.TButton", background=[("active", "#8af0d2")], foreground=[("disabled", "#738494")])
        style.configure("TCombobox", fieldbackground=FIELD, background=PANEL, foreground=TEXT, padding=6)
        style.map("TCombobox", fieldbackground=[("readonly", FIELD)], foreground=[("readonly", TEXT)])
        style.configure("TEntry", fieldbackground=FIELD, foreground=TEXT, padding=6)
        style.configure("TCheckbutton", background=BG, foreground=TEXT)
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL, padding=(22, 10))
        style.map("TNotebook.Tab", background=[("selected", "#254438")], foreground=[("selected", ACCENT)])
        style.configure("Treeview", background=FIELD, fieldbackground=FIELD, foreground=TEXT, rowheight=32)
        style.configure("Treeview.Heading", background=PANEL, foreground=MUTED)
        style.configure("TProgressbar", background=ACCENT, troughcolor=PANEL, borderwidth=0)
        self.window.option_add("*TCombobox*Listbox.background", FIELD)
        self.window.option_add("*TCombobox*Listbox.foreground", TEXT)

    def _build(self):
        outer = ttk.Frame(self.window, padding=24)
        outer.pack(fill="both", expand=True)
        header = ttk.Frame(outer)
        header.pack(fill="x")
        ttk.Label(header, text="K230 Bench", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="原生桌面客户端  /  本地任务引擎", style="Muted.TLabel").pack(side="left", padx=20)
        ttk.Button(header, text="项目与引擎设置", command=self.settings).pack(side="right")
        ttk.Button(header, text="新建项目向导", command=self.project_wizard).pack(side="right", padx=10)
        self.location = ttk.Label(outer, style="Muted.TLabel")
        self.location.pack(fill="x", pady=(8, 16))
        self.notebook = ttk.Notebook(outer)
        self.notebook.pack(fill="both", expand=True)
        bench, prepare, camera, reports = [ttk.Frame(self.notebook, padding=18) for _ in range(4)]
        for frame, title in ((bench, "评测"), (prepare, "模型准备"), (camera, "实时预览"), (reports, "结果报告")):
            self.notebook.add(frame, text=title)
        self._combo(bench, "config", "实验配置", 0)
        self.fields["config"].bind("<<ComboboxSelected>>", lambda _: self.describe_config())
        self._combo(bench, "model", "K230模型", 1)
        self._combo(bench, "port", "串口（留空自动发现）", 2)
        self.description = ttk.Label(bench, style="Muted.TLabel", wraplength=1000)
        self.description.grid(row=3, column=0, columnspan=2, sticky="w", pady=10)
        self.ack = tk.BooleanVar()
        ttk.Checkbutton(bench, text="允许中断板端当前程序，以执行预检或评测", variable=self.ack).grid(row=4, column=0, columnspan=2, sticky="w", pady=8)
        row = ttk.Frame(bench)
        row.grid(row=5, column=0, columnspan=2, sticky="w", pady=8)
        for action, text in (("engine_check", "引擎体检"), ("local_check", "本地预检"), ("board_check", "板端预检"), ("benchmark", "开始完整评测"), ("example", "无板卡示例")):
            self._button(row, text, action, action == "benchmark")
        ttk.Label(bench, text="无板卡示例（Ctrl+R）：运行3张钢球图的ONNX推理，对比历史板端结果；不代表本次实机测试。", style="Muted.TLabel", wraplength=1000).grid(row=6, column=0, columnspan=2, sticky="w", pady=12)
        bench.columnconfigure(1, weight=1)
        self._combo(prepare, "checkpoint", "可信PT权重", 0)
        self._combo(prepare, "sample", "导出验证图片", 1)
        ttk.Label(prepare, text="输入尺寸").grid(row=2, column=0, sticky="w", padx=(0, 18), pady=8)
        self.size = ttk.Entry(prepare, width=16)
        self.size.insert(0, "320")
        self.size.grid(row=2, column=1, sticky="w")
        self.trusted = tk.BooleanVar()
        ttk.Checkbutton(prepare, text="确认PT来源可信，允许加载权重中的Python对象", variable=self.trusted).grid(row=3, column=0, columnspan=2, sticky="w", pady=8)
        row = ttk.Frame(prepare)
        row.grid(row=4, column=0, columnspan=2, sticky="w", pady=6)
        self._button(row, "导出并验证ONNX", "export", True)
        self._combo(prepare, "onnx", "编译输入ONNX", 5)
        row = ttk.Frame(prepare)
        row.grid(row=6, column=0, columnspan=2, sticky="w", pady=8)
        self._button(row, "使用所选实验配置编译kmodel", "compile", True)
        ttk.Label(prepare, text="编译使用“评测”页选定配置的训练校准集、类别和输入尺寸。空白ONNX表示使用配置原模型。\n导出和编译产物分别保存到独立目录，成功后自动选入界面。", style="Muted.TLabel", wraplength=1000).grid(row=7, column=0, columnspan=2, sticky="w", pady=12)
        prepare.columnconfigure(1, weight=1)
        ttk.Label(camera, text="RTSP地址 / 本地测试视频").grid(row=0, column=0, sticky="w", pady=10)
        self.preview_source = ttk.Entry(camera, width=70)
        self.preview_source.grid(row=0, column=1, sticky="ew", padx=12)
        def choose_video():
            path = filedialog.askopenfilename(parent=self.window, title="选择离线测试视频", filetypes=[("视频", "*.avi *.mp4 *.mkv *.mov")])
            if path:
                self.preview_source.delete(0, "end")
                self.preview_source.insert(0, path)
        ttk.Button(camera, text="测试视频", command=choose_video).grid(row=0, column=2)
        ttk.Label(camera, text="模式").grid(row=1, column=0, sticky="w", pady=10)
        self.preview_mode = ttk.Combobox(camera, values=["仅图传预览", "PC ONNX检测（非KPU）"], state="readonly")
        self.preview_mode.current(0)
        self.preview_mode.grid(row=1, column=1, sticky="ew", padx=12)
        ttk.Label(camera, text="PC检测置信度").grid(row=2, column=0, sticky="w", pady=10)
        self.preview_confidence = ttk.Entry(camera, width=12)
        self.preview_confidence.insert(0, "0.25")
        self.preview_confidence.grid(row=2, column=1, sticky="w", padx=12)
        row = ttk.Frame(camera)
        row.grid(row=3, column=0, columnspan=3, sticky="w", pady=12)
        self._button(row, "开始预览", "preview", True)
        ttk.Button(row, text="停止预览", command=self.backend_stop_preview).pack(side="left", padx=10)
        ttk.Label(camera, text="先在K230上运行已有图传服务，再填写其RTSP地址；本功能不会改写main.py或自动启动摄像头。\nPC ONNX模式使用“评测”页所选配置。仅画面接收和PC检测，不能作为K230帧率或精度评测。\n更换模式/阈值后重新启动预览。窗口最多刷新5次/秒，流读取有超时保护。", style="Muted.TLabel", wraplength=1000).grid(row=4, column=0, columnspan=3, sticky="w", pady=12)
        camera.columnconfigure(1, weight=1)
        self.preview_popup = None
        self.preview_mtime = None
        self.history = ttk.Treeview(reports, columns=("name", "samples", "map", "status"), show="headings", selectmode="browse", height=7)
        for key, title, width in (("name", "实验", 420), ("samples", "板端 / 参考", 120), ("map", "板端mAP50", 120), ("status", "状态", 120)):
            self.history.heading(key, text=title)
            self.history.column(key, width=width)
        self.history.pack(fill="both", expand=True)
        self.history.bind("<Double-1>", lambda _: self.show_report())
        row = ttk.Frame(reports)
        row.pack(fill="x", pady=10)
        for text, command in (("查看指标", self.show_report), ("导出HTML报告", self.export_report), ("打开结果目录", self.open_results), ("刷新", self.refresh)):
            ttk.Button(row, text=text, command=command).pack(side="left", padx=(0, 10))
        ttk.Label(reports, text="指标在原生窗口内展示；HTML仅在主动导出时保存，不会打开浏览器。", style="Muted.TLabel").pack(anchor="w")
        self.status = ttk.Label(outer, text="准备就绪", style="Muted.TLabel")
        self.status.pack(fill="x", pady=(14, 6))
        self.progress = ttk.Progressbar(outer, mode="indeterminate")
        self.progress.pack(fill="x", pady=(0, 8))
        log_frame = ttk.Frame(outer)
        log_frame.pack(fill="both", expand=True)
        self.log = tk.Text(log_frame, height=11, background="#080f18", foreground=TEXT, insertbackground=TEXT,
                           font=("Consolas", 10), relief="flat", wrap="word", padx=14, pady=12, state="disabled")
        scrollbar = ttk.Scrollbar(log_frame, command=self.log.yview)
        self.log.configure(yscrollcommand=scrollbar.set)
        self.log.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _combo(self, parent, key, label, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 18), pady=8)
        combo = ttk.Combobox(parent, state="readonly")
        combo.grid(row=row, column=1, sticky="ew", pady=8)
        self.fields[key] = combo

    def _button(self, parent, text, action, accent=False):
        button = ttk.Button(parent, text=text, command=lambda: self.start(action), style="Accent.TButton" if accent else "TButton")
        button.pack(side="left", padx=(0, 8))
        self.actions.append(button)

    def refresh(self):
        try:
            self.catalog = self.backend.catalog()
            lists = {"config": [c["path"] for c in self.catalog["configs"]], "model": self.catalog["models"],
                     "checkpoint": self.catalog["checkpoints"], "sample": self.catalog["images"],
                     "onnx": [""] + self.catalog["onnx_models"], "port": [""] + [p["port"] for p in self.catalog["ports"]]}
            for key, values in lists.items():
                field = self.fields[key]
                old = field.get()
                field["values"] = values
                if old not in values:
                    default = "experiments/steel_ball_mini.json" if key == "config" else values[0] if values else ""
                    field.set(default if default in values else values[0] if values else "")
            self.describe_config()
            self.location.configure(text=f"项目：{self.project}    引擎：{self.engine}")
            self.reports = self.backend.history()
            self.history.delete(*self.history.get_children())
            for index, report in enumerate(self.reports):
                integrity = report["integrity"]
                metric = report["accuracy"].get("board_int8", {}).get("map50")
                self.history.insert("", "end", iid=str(index), values=(report["name"],
                    f"{integrity.get('board_samples', '—')} / {integrity.get('reference_samples', '—')}",
                    f"{metric:.2%}" if isinstance(metric, (int, float)) else "—", report["status"]))
        except Exception as exc:
            messagebox.showerror("无法读取项目", str(exc), parent=self.window)

    def describe_config(self):
        config = next((c for c in self.catalog.get("configs", []) if c["path"] == self.fields["config"].get()), None)
        if config:
            self.description.configure(text=f"{config['samples']}张 · {', '.join(config['classes'])} · {config['preprocess'].get('color')} / {config['preprocess'].get('letterbox_alignment')}\n校准集：{config['calibration_dir'] or '未设置'}（{config['calibration_count']}张）")
            if config["name"] == "steel-ball-mini":
                self.fields["model"].set("examples/steel_ball/mini/models/steel_ball.kmodel")

    def start(self, action, extra=None):
        payload = {key: field.get() for key, field in self.fields.items()}
        payload.update(action=action, ack_interrupt=self.ack.get(), ack_trusted_pt=self.trusted.get())
        payload.update(extra or {})
        try:
            if action == "export":
                payload["size"] = int(self.size.get())
            if action == "preview":
                payload.update(source=self.preview_source.get(), mode="pc" if self.preview_mode.current() == 1 else "stream",
                               confidence=float(self.preview_confidence.get()))
            job = self.backend.start(payload)
            self.last_job, self.last_status = job["id"], "running"
            self.status.configure(text=f"运行中 · {action} · {job['id']}")
            self.progress.start(12)
            for button in self.actions:
                button.state(["disabled"])
            if action == "preview":
                self.open_preview_window()
        except Exception as exc:
            messagebox.showerror("任务未启动", str(exc), parent=self.window)

    def poll(self):
        try:
            job = self.backend.snapshot()["job"]
            if job:
                state = job["status"]
                if job["action"] == "preview":
                    self.update_preview(job)
                pipeline = job.get("pipeline", {})
                self.status.configure(text=f"{ {'running':'运行中','ok':'已完成','failed':'失败'}.get(state,state)} · {job['action']} · {pipeline.get('stage', str(job['step']) + '/' + str(job['steps']))} · {job['id']}")
                text = job.get("log", "正在启动…")
                if job.get("error"):
                    text += "\n" + job["error"]
                if text != getattr(self, "last_log", None):
                    bottom = self.log.yview()[1] > .95
                    self.log.configure(state="normal")
                    self.log.delete("1.0", "end")
                    self.log.insert("end", text)
                    self.log.configure(state="disabled")
                    if bottom:
                        self.log.see("end")
                    self.last_log = text
                if self.last_status == "running" and state != "running":
                    self.progress.stop()
                    for button in self.actions:
                        button.state(["!disabled"])
                    self.refresh()
                    if state == "ok":
                        if job.get("workspace_result"):
                            result = job["workspace_result"]
                            self.fields["config"].set(result["config"])
                            self.describe_config()
                            for key in ("model", "checkpoint", "sample"):
                                if result.get(key):
                                    self.fields[key].set(result[key])
                            self.size.delete(0, "end")
                            self.size.insert(0, str(result["size"]))
                            self.status.configure(text=f"项目已创建 · {result['images']}张图 · {result['next_step']}")
                        if job.get("engine_report"):
                            self.show_engine_report(job["engine_report"])
                        if job["action"] == "export":
                            artifact = next((p for p in job.get("artifacts", []) if p.endswith(".onnx")), None)
                            if artifact:
                                self.fields["onnx"].set(artifact)
                        if job["action"] == "compile":
                            if job.get("generated_config"):
                                self.fields["config"].set(job["generated_config"])
                                self.describe_config()
                            artifact = next((p for p in job.get("artifacts", []) if p.endswith(".kmodel")), None)
                            if artifact:
                                self.fields["model"].set(artifact)
                self.last_status = state
        except Exception as exc:
            self.status.configure(text=f"状态读取失败：{exc}")
        finally:
            self.window.after(600, self.poll)

    def _selected_report(self):
        selected = self.history.selection()
        if not selected:
            raise ValueError("请先选择一条报告")
        return self.reports[int(selected[0])]

    def open_preview_window(self):
        if self.preview_popup is not None and self.preview_popup.winfo_exists():
            self.preview_popup.destroy()
        popup = tk.Toplevel(self.window)
        popup.title("实时预览 · 画面接收 / PC检测，不代表KPU推理")
        popup.geometry("800x620")
        popup.configure(background=BG)
        self.preview_popup = popup
        self.preview_mtime = None
        self.preview_info = ttk.Label(popup, text="正在连接视频源…", wraplength=760)
        self.preview_info.pack(fill="x", padx=18, pady=14)
        self.preview_picture = ttk.Label(popup, text="等待画面")
        self.preview_picture.pack(fill="both", expand=True, padx=18)
        ttk.Button(popup, text="停止预览", command=self.backend_stop_preview).pack(pady=14)
        def close():
            self.backend_stop_preview()
            popup.destroy()
        popup.protocol("WM_DELETE_WINDOW", close)

    def backend_stop_preview(self):
        self.backend.stop_preview()

    def update_preview(self, job):
        if self.preview_popup is None or not self.preview_popup.winfo_exists():
            return
        folder = self.project / job["directory"]
        try:
            state = json.loads((folder / "preview_status.json").read_text(encoding="utf-8"))
            frame = folder / "frame.ppm"
            if frame.is_file() and frame.stat().st_mtime_ns != self.preview_mtime:
                self.preview_photo = tk.PhotoImage(file=str(frame))
                self.preview_picture.configure(image=self.preview_photo, text="")
                self.preview_mtime = frame.stat().st_mtime_ns
            mode = "PC CPU ONNX检测" if state["mode"] == "pc" else "仅接收图传画面"
            source = "RTSP实时流" if state["source_kind"] == "RTSP" else "本地测试视频（非摄像头）"
            inference = f" · PC检测{state['pc_detection_ms']:.1f}ms" if state.get("pc_detection_ms") is not None else ""
            self.preview_info.configure(text=f"{source} · {mode} · {state['status']}\n接收{state['received_frames']}帧 · 窗口刷新上限5Hz{inference}\n{state.get('error', '')}")
        except (OSError, ValueError, tk.TclError):
            pass
        if job.get("error") or job["status"] == "failed":
            self.preview_info.configure(text="预览失败，请查看主窗口日志。")

    def show_report(self):
        try:
            report = self._selected_report()
            data = read_report(self.project, report["directory"])
        except Exception as exc:
            return messagebox.showinfo("选择报告", str(exc), parent=self.window)
        popup = tk.Toplevel(self.window)
        popup.title("评测指标 · " + report["name"])
        popup.geometry("940x620")
        popup.configure(background=BG)
        ttk.Label(popup, text=report["name"], style="Title.TLabel").pack(anchor="w", padx=22, pady=18)
        tree = ttk.Treeview(popup, columns=("value",), show="tree headings")
        tree.heading("#0", text="指标")
        tree.heading("value", text="数值")
        tree.column("#0", width=450)
        tree.column("value", width=350)
        tree.pack(fill="both", expand=True, padx=22, pady=(0, 20))
        def insert(parent, values):
            for key, value in values.items():
                if isinstance(value, dict):
                    node = tree.insert(parent, "end", text=key, open=True)
                    insert(node, value)
                elif not isinstance(value, list):
                    tree.insert(parent, "end", text=key, values=(f"{value:.6f}" if isinstance(value, float) else str(value),))
        insert("", {"完整性": data.get("integrity", {}), "精度": data.get("accuracy", {}), "延迟（ms）": data.get("latency", {}),
                    "预处理": data.get("preprocess", {}), "系统": data.get("system", {})})

    def export_report(self):
        try:
            report = self._selected_report()
            read_report(self.project, report["directory"])
            path = filedialog.asksaveasfilename(parent=self.window, defaultextension=".html", initialfile="report.html", filetypes=[("HTML报告", "*.html")])
            if path:
                shutil.copy2(self.project / report["report"], path)
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc), parent=self.window)

    def open_results(self):
        try:
            report = self._selected_report()
            read_report(self.project, report["directory"])
            if os.name == "nt":
                os.startfile(self.project / report["directory"])
        except Exception as exc:
            messagebox.showerror("无法打开目录", str(exc), parent=self.window)

    def settings(self):
        if self.backend.job and self.backend.job["status"] == "running":
            return messagebox.showinfo("任务运行中", "请等待当前任务完成后更换项目或引擎", parent=self.window)
        folder = filedialog.askdirectory(parent=self.window, title="选择包含experiments和device的项目目录", initialdir=self.project)
        if not folder:
            return
        project = Path(folder).resolve()
        if not (project / "experiments").is_dir() or not (project / "device/canmv").is_dir():
            return messagebox.showerror("无效项目", "需要完整kbench项目目录", parent=self.window)
        engine = filedialog.askopenfilename(parent=self.window, title="选择已安装评测依赖的python.exe", initialdir=Path(self.engine).parent, filetypes=[("Python", "python.exe"), ("所有文件", "*")])
        if not engine:
            return
        self.project, self.engine = project, str(Path(engine).resolve())
        self.backend = Dashboard(project, self.engine)
        self.last_status = None
        self.refresh()
        (project / ".kbench-desktop.json").write_text(json.dumps({"python": self.engine}, ensure_ascii=False, indent=2), encoding="utf-8")

    def close(self):
        if self.backend.job and self.backend.job["status"] == "running":
            if self.backend.job["action"] == "preview":
                self.backend_stop_preview()
                self.window.after(300, self.close)
                return
            messagebox.showinfo("任务运行中", "请等待任务结束后关闭客户端，避免中断部署或编译。", parent=self.window)
            return
        self.window.destroy()

    def project_wizard(self):
        if self.backend.job and self.backend.job["status"] == "running":
            return messagebox.showinfo("任务运行中", "请等待当前任务完成", parent=self.window)
        popup = tk.Toplevel(self.window)
        popup.title("新建YOLO项目 · 韦东山K230 / CanMV 2.9.0")
        popup.configure(background=BG)
        popup.transient(self.window)
        popup.grab_set()
        form = ttk.Frame(popup, padding=22)
        form.pack(fill="both", expand=True)
        ttk.Label(form, text="选择模型和数据，自动生成项目配置", font=("Microsoft YaHei UI", 15, "bold")).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 14))
        fields = {}
        specs = [("name", "项目名称", None), ("model", "模型（PT / ONNX）", "model"),
                 ("images", "验证图片目录", "dir"), ("labels", "YOLO标签目录", "dir"),
                 ("calibration", "训练校准图（可选）", "dir"), ("kmodel", "现有kmodel（可选）", "kmodel"),
                 ("classes", "类别，按ID顺序用逗号分隔", None), ("size", "输入尺寸（32的倍数）", None)]
        for row, (key, label, kind) in enumerate(specs, 1):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=7)
            entry = ttk.Entry(form, width=58)
            entry.grid(row=row, column=1, sticky="ew", pady=7)
            fields[key] = entry
            if kind:
                def choose(key=key, kind=kind):
                    if kind == "dir":
                        selected = filedialog.askdirectory(parent=popup)
                    else:
                        types = [("模型", "*.pt *.onnx")] if kind == "model" else [("K230模型", "*.kmodel")]
                        selected = filedialog.askopenfilename(parent=popup, filetypes=types)
                    if selected:
                        fields[key].delete(0, "end")
                        fields[key].insert(0, selected)
                ttk.Button(form, text="选择", command=choose).grid(row=row, column=2, padx=(10, 0))
        fields["size"].insert(0, "320")
        ttk.Label(form, text="当前支持固定输入的标准YOLO检测模型。图片需同尺寸；每张图对应同名txt，无目标图使用空txt。\n文件会复制到当前工作站，原始文件保留。PT只复制、不加载；后续导出需单独确认可信。\n未提供校准集时可使用已有ONNX+kmodel评测，但不能编译新模型。", style="Muted.TLabel", wraplength=740).grid(row=9, column=0, columnspan=3, sticky="w", pady=14)
        def create():
            try:
                data = {key: entry.get().strip() for key, entry in fields.items()}
                data["classes"] = [name.strip() for name in data["classes"].replace("，", ",").split(",") if name.strip()]
                data["size"] = int(data["size"])
                if not data["name"] or not data["classes"]:
                    raise ValueError("请填写项目名称和类别")
            except ValueError as exc:
                return messagebox.showerror("参数不完整", str(exc), parent=popup)
            popup.destroy()
            self.start("new_project", {"workspace": data})
        ttk.Button(form, text="校验数据并创建项目", style="Accent.TButton", command=create).grid(row=10, column=0, columnspan=3, sticky="e")

    def show_engine_report(self, report):
        popup = tk.Toplevel(self.window)
        popup.title("引擎体检 · 实际导入与运行检查")
        popup.geometry("900x620")
        popup.configure(background=BG)
        ttk.Label(popup, text=report["python"], wraplength=850).pack(anchor="w", padx=20, pady=14)
        tree = ttk.Treeview(popup, columns=("version", "status", "match"), show="headings", height=9)
        for key, title in (("#0", "依赖"), ("version", "当前版本"), ("status", "实际检查"), ("match", "与已验版本一致")):
            tree.heading(key, text=title)
        tree["show"] = "tree headings"
        for item in report["checks"]:
            tree.insert("", "end", text=item["name"], values=(item["installed"] or "未安装", item["status"], "是" if item["version_match"] else "否"))
        tree.pack(fill="x", padx=20)
        details = tk.Text(popup, background=FIELD, foreground=TEXT, wrap="word", height=10)
        summary = "\n".join(f"{key}：{'检查通过' if value else '缺依赖或初始化失败'}" for key, value in report["capabilities"].items())
        errors = "\n\n".join(f"{r['name']}（已验版本 {r['validated_version']}）：{r['detail']}" for r in report["checks"] if r["status"] != "ready" or not r["version_match"])
        details.insert("end", summary + "\n\n" + (errors or "依赖与已验版本一致，最小运行检查通过。") + "\n\n准备方式见项目docs/windows_e_drive_toolchain.md。不会自动修改现有环境。")
        details.configure(state="disabled")
        details.pack(fill="both", expand=True, padx=20, pady=14)


def launch(project, python=None):
    root = Path(project).resolve()
    saved = root / ".kbench-desktop.json"
    if not python and saved.is_file():
        try:
            python = json.loads(saved.read_text(encoding="utf-8")).get("python")
        except (OSError, ValueError):
            pass
    if not python:
        python = sys.executable if not getattr(sys, "frozen", False) else shutil.which("python")
    window = tk.Tk()
    if not (root / "experiments").is_dir():
        folder = filedialog.askdirectory(parent=window, title="选择kbench项目目录")
        if not folder:
            window.destroy()
            return
        root = Path(folder).resolve()
    if not python or not Path(python).is_file():
        python = filedialog.askopenfilename(parent=window, title="选择评测环境中的python.exe", filetypes=[("Python", "python.exe")])
        if not python:
            window.destroy()
            return
    Desktop(window, root, python)
    window.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    fallback = Path.cwd()
    if getattr(sys, "frozen", False):
        candidates = [fallback, *list(Path(sys.executable).resolve().parents)[:4]]
        fallback = next((p for p in candidates if (p / "experiments").is_dir() and (p / "device/canmv").is_dir()), fallback)
    parser.add_argument("--project", default=str(fallback))
    parser.add_argument("--python", help="Python engine with kbench dependencies installed")
    args = parser.parse_args()
    launch(args.project, args.python)


if __name__ == "__main__":
    main()
