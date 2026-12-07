"""Native front end for local YOLO training; no Torch dependency in the launcher."""
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from kbench.training import load_manifest


class TrainingPanel:
    def __init__(self, app, frame):
        self.app = app
        self.project = app.project
        self.loaded_manifest = None
        self.entries = {}
        frame.columnconfigure(1, weight=1)
        for row, (key, label) in enumerate([('dataset_report', '已检查数据集'), ('checkpoint', '可信本地PT')]):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky='w', pady=7)
            entry = ttk.Combobox(frame)
            entry.grid(row=row, column=1, sticky='ew', padx=10)
            self.entries[key] = entry
        ttk.Button(frame, text='使用数据集页当前检查', command=self.use_dataset).grid(row=0, column=2)
        ttk.Button(frame, text='选择PT', command=self.choose_checkpoint).grid(row=1, column=2)
        parameters = ttk.Frame(frame)
        parameters.grid(row=2, column=0, columnspan=3, sticky='ew', pady=5)
        for key, label, default in [('epochs', '轮数', '50'), ('imgsz', '尺寸', '320'), ('batch', 'Batch', '8')]:
            ttk.Label(parameters, text=label).pack(side='left')
            entry = ttk.Entry(parameters, width=8)
            entry.insert(0, default)
            entry.pack(side='left', padx=(6, 20))
            self.entries[key] = entry
        ttk.Label(parameters, text='设备').pack(side='left')
        device = ttk.Combobox(parameters, values=['cpu', '0'], width=8)
        device.set('cpu')
        device.pack(side='left', padx=6)
        self.entries['device'] = device
        self.trusted = tk.BooleanVar()
        ttk.Checkbutton(frame, text='确认本地PT/断点来源可信，允许加载其中的Python对象', variable=self.trusted).grid(row=3, column=0, columnspan=3, sticky='w', pady=2)
        actions = ttk.Frame(frame)
        actions.grid(row=4, column=0, columnspan=3, sticky='w', pady=4)
        button = ttk.Button(actions, text='开始新训练', command=self.start)
        button.pack(side='left')
        app.actions.append(button)
        ttk.Button(actions, text='请求停止（本轮保存后）', command=self.stop).pack(side='left', padx=10)
        ttk.Label(frame, text='独立数据副本，原数据/权重不改写；CPU或单GPU，不自动安装、下载或上传。停止等待本轮验证与保存。\n仅标准YOLOv8检测 / Ultralytics 8.4.104；续训沿用原总轮数、尺寸和Batch，只允许切换设备。', style='Muted.TLabel', wraplength=1020).grid(row=5, column=0, columnspan=3, sticky='w', pady=4)
        history = ttk.Frame(frame)
        history.grid(row=6, column=0, columnspan=3, sticky='ew', pady=4)
        ttk.Label(history, text='历史训练').pack(side='left')
        self.history = ttk.Combobox(history, state='readonly')
        self.history.pack(side='left', fill='x', expand=True, padx=10)
        ttk.Button(history, text='查看', command=self.open_history).pack(side='left')
        ttk.Button(history, text='从该断点续训', command=self.resume).pack(side='left', padx=6)
        self.progress = ttk.Label(frame, text='尚未开始训练。设备0表示CUDA GPU 0；不可用时会明确报错，不自动回退。', wraplength=1040)
        self.progress.grid(row=7, column=0, columnspan=3, sticky='w', pady=4)
        metrics_frame = ttk.Frame(frame)
        metrics_frame.grid(row=8, column=0, columnspan=3, sticky='nsew')
        metrics_frame.columnconfigure(0, weight=1)
        metrics_frame.rowconfigure(0, weight=1)
        self.metrics = ttk.Treeview(metrics_frame, columns=('value',), show='tree headings', height=4)
        self.metrics.heading('#0', text='最近一轮验证指标')
        self.metrics.heading('value', text='值')
        self.metrics.grid(row=0, column=0, sticky='nsew')
        scrollbar = ttk.Scrollbar(metrics_frame, command=self.metrics.yview)
        self.metrics.configure(yscrollcommand=scrollbar.set)
        scrollbar.grid(row=0, column=1, sticky='ns')
        frame.rowconfigure(8, weight=1)
        self.previous_metrics = None

    def refresh(self, catalog):
        if self.project != self.app.project:
            self.project = self.app.project
            self.loaded_manifest = None
            self.entries['dataset_report'].set('')
            self.entries['checkpoint'].set('')
            self.progress.configure(text='已切换项目，请重新选择数据与模型。')
        for key, values in [('dataset_report', catalog.get('dataset_reports', [])), ('checkpoint', catalog.get('checkpoints', []))]:
            entry = self.entries[key]
            old = entry.get()
            entry['values'] = values
            if not old:
                entry.set(values[0] if values else '')
        histories = catalog.get('training_manifests', [])
        old = self.history.get()
        self.history['values'] = histories
        self.history.set(old if old in histories else histories[0] if histories else '')

    def use_dataset(self):
        if self.app.dataset_panel.report_path:
            self.entries['dataset_report'].set(self.app.dataset_panel.report_path.relative_to(self.app.project).as_posix())
            self.app.notebook.select(1)

    def choose_checkpoint(self):
        path = filedialog.askopenfilename(parent=self.app.window, filetypes=[('可信PT权重', '*.pt')])
        if path:
            self.entries['checkpoint'].set(path)

    def request(self):
        return {'dataset_report': self.entries['dataset_report'].get(), 'checkpoint': self.entries['checkpoint'].get(),
                **{key: int(self.entries[key].get()) for key in ('epochs', 'imgsz', 'batch')},
                'device': self.entries['device'].get().strip(), 'trusted_pt': self.trusted.get()}

    def start(self):
        try:
            request = self.request()
        except ValueError:
            return messagebox.showerror('参数错误', '轮数、尺寸和Batch须为整数', parent=self.app.window)
        self.app.start('train', {'training': request})

    def stop(self):
        if self.app.backend.stop_training():
            self.progress.configure(text='已请求停止：等待当前epoch、验证和检查点保存；请勿强制关闭。')

    def open_history(self):
        try:
            path, manifest = load_manifest(self.app.project / self.history.get())
            if not path.is_relative_to(self.app.project / 'artifacts/training'):
                raise ValueError('历史训练不在本项目中')
            status = json.loads((path.parent / 'training_status.json').read_text(encoding='utf-8'))
            self.loaded_manifest = path
            self.update(status)
            self.progress.configure(text='历史记录（不代表当前进程仍在运行）\n' + self.progress.cget('text'))
        except Exception as exc:
            messagebox.showerror('无法读取训练记录', str(exc), parent=self.app.window)

    def resume(self):
        if not self.history.get():
            return
        try:
            path, manifest = load_manifest(self.app.project / self.history.get())
            status = json.loads((path.parent / 'training_status.json').read_text(encoding='utf-8'))
            if not status.get('resume_available'):
                raise ValueError('该记录没有未完成训练的可用断点；可使用其best.pt开始新训练')
            request = {**manifest['parameters'], 'device': self.entries['device'].get().strip(),
                       'trusted_pt': self.trusted.get(), 'resume_manifest': path.relative_to(self.app.project).as_posix()}
            self.app.start('train', {'training': request})
        except Exception as exc:
            messagebox.showerror('不能续训', str(exc), parent=self.app.window)

    def update(self, status):
        state = {'preparing': '准备中', 'running': '训练中', 'stopping': '正在停止', 'stopped': '已停止', 'completed': '已完成', 'failed': '失败'}.get(status['state'], status['state'])
        self.progress.configure(text=f"{state} · 已保存 {status['completed_epochs']}/{status['total_epochs']} 轮 · 当前轮 {status.get('epoch', 0)} · batch {status.get('batch', 0)}/{status.get('batches', 0)}\n{status.get('message', '')}\n{status.get('error', '')}")
        metrics = status.get('metrics', {})
        if metrics != self.previous_metrics:
            self.metrics.delete(*self.metrics.get_children())
            for key, value in metrics.items():
                self.metrics.insert('', 'end', text=key, values=('无有效数值' if value is None else f'{value:.5f}',))
            self.previous_metrics = metrics

    def completed(self, job):
        result = job.get('training_result')
        if not result:
            return
        self.update(result)
        self.history.set(Path(result['manifest']).relative_to(self.app.project).as_posix())
        if result.get('best'):
            self.app.fields['checkpoint'].set(Path(result['best']).relative_to(self.app.project).as_posix())
            self.app.fields['sample'].set(Path(result['sample']).relative_to(self.app.project).as_posix())
            self.app.size.delete(0, 'end')
            self.app.size.insert(0, str(result['imgsz']))
