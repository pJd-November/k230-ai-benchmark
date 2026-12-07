"""Native dataset inspection UI; decoding stays in the external Python engine."""
from pathlib import Path
import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from kbench.annotation import discover_labelimg, launch_labelimg
from kbench.dataset import load_report


class DatasetPanel:
    def __init__(self, app, frame):
        self.app, self.frame = app, frame
        self.report, self.report_path, self.photo = None, None, None
        self.original_photo, self.current_frame_index = None, None
        self.large_popup = None
        self.loaded_project = app.project
        self.annotation_process = None
        form = ttk.Frame(frame)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(5, weight=1)
        form.grid(row=0, column=0, sticky='ew')
        ttk.Label(form, text='目录 / data.yaml').grid(row=0, column=0, sticky='w')
        self.source = ttk.Entry(form)
        self.source.grid(row=0, column=1, sticky='ew', padx=8)
        ttk.Button(form, text='选目录', command=lambda: self.choose(False)).grid(row=0, column=2)
        ttk.Button(form, text='选YAML', command=lambda: self.choose(True)).grid(row=0, column=3, padx=6)
        form.columnconfigure(1, weight=1)
        names = ttk.Frame(frame)
        names.grid(row=1, column=0, sticky='ew', pady=6)
        ttk.Label(names, text='名称').pack(side='left')
        self.name = ttk.Entry(names, width=20)
        self.name.pack(side='left', padx=8)
        ttk.Label(names, text='类别（按ID顺序；可自动读取）').pack(side='left')
        self.classes = ttk.Entry(names)
        self.classes.pack(side='left', fill='x', expand=True, padx=8)
        actions = ttk.Frame(frame)
        actions.grid(row=2, column=0, sticky='ew')
        scan = ttk.Button(actions, text='检查数据集（无需模型）', command=self.scan)
        scan.pack(side='left')
        app.actions.append(scan)
        self.allow_background = tk.BooleanVar()
        ttk.Checkbutton(actions, text='允许缺失标签作为背景', variable=self.allow_background).pack(side='left', padx=8)
        for text, command in [('统计', self.statistics), ('问题清单', self.show_issues), ('用LabelImg修改', self.annotate), ('导出训练YAML', self.export)]:
            ttk.Button(actions, text=text, command=command).pack(side='left', padx=3)
        history = ttk.Frame(frame)
        history.grid(row=3, column=0, sticky='ew', pady=6)
        ttk.Label(history, text='历史检查').pack(side='left')
        self.history = ttk.Combobox(history, state='readonly')
        self.history.pack(side='left', fill='x', expand=True, padx=8)
        ttk.Button(history, text='打开', command=self.open_history).pack(side='left')
        self.filter = ttk.Combobox(history, values=['全部', 'train', 'val', '有问题'], state='readonly', width=10)
        self.filter.current(0)
        self.filter.pack(side='left', padx=8)
        self.filter.bind('<<ComboboxSelected>>', lambda _: self.populate())
        self.show_names = tk.BooleanVar(value=False)
        ttk.Checkbutton(history, text='显示类别', variable=self.show_names, command=self.redraw).pack(side='left')
        self.summary = ttk.Label(frame, text='只读检查源目录；不移动图片、不加载模型、不启动训练。', wraplength=1050)
        self.summary.grid(row=4, column=0, sticky='ew', pady=(0, 6))
        body = ttk.Panedwindow(frame, orient='horizontal')
        body.grid(row=5, column=0, sticky='nsew')
        left, right = ttk.Frame(body), ttk.Frame(body)
        body.add(left, weight=2)
        body.add(right, weight=3)
        self.images = ttk.Treeview(left, columns=('split', 'file', 'boxes', 'state'), show='headings', height=6, selectmode='browse')
        for key, label, width in [('split', '集合', 45), ('file', '图片', 160), ('boxes', '框', 35), ('state', '检查', 60)]:
            self.images.heading(key, text=label)
            self.images.column(key, width=width, minwidth=30)
        scroll = ttk.Scrollbar(left, command=self.images.yview)
        self.images.configure(yscrollcommand=scroll.set)
        self.images.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')
        self.images.tag_configure('error', foreground='#ff9292')
        self.images.tag_configure('warning', foreground='#f0cc77')
        self.images.bind('<<TreeviewSelect>>', lambda _: self.app.window.after(60, self.render_selected))
        self.canvas = tk.Canvas(right, width=560, height=160, background='#080f18', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=(8, 0))
        self.canvas.bind('<Double-1>', lambda _: self.open_large())
        self.canvas.bind('<Configure>', lambda _: self.redraw())
        self.caption = ttk.Label(frame, text='选择图片查看标注框，双击画面查看大图；错误定位到具体文件和行号。', wraplength=1050)
        self.caption.grid(row=6, column=0, sticky='ew', pady=(6, 0))

    def busy(self):
        return bool(self.app.backend.job and self.app.backend.job['status'] == 'running')

    def choose(self, yaml_file):
        selected = filedialog.askopenfilename(parent=self.app.window, filetypes=[('数据配置', '*.yaml *.yml')]) if yaml_file else filedialog.askdirectory(parent=self.app.window)
        if selected:
            self.source.delete(0, 'end')
            self.source.insert(0, selected)
            self.classes.delete(0, 'end')

    def scan(self):
        request = {'source': self.source.get().strip(), 'name': self.name.get().strip(),
                   'classes': [x.strip() for x in self.classes.get().replace('，', ',').split(',') if x.strip()],
                   'missing_labels': 'background' if self.allow_background.get() else 'error'}
        self.app.start('dataset_scan', {'dataset': request})

    def refresh_reports(self, catalog):
        if self.loaded_project != self.app.project:
            self.loaded_project = self.app.project
            self.report = self.report_path = self.photo = None
            self.original_photo = None
            self.current_frame_index = None
            self.images.delete(*self.images.get_children())
            self.canvas.delete('all')
            if self.large_popup is not None and self.large_popup.winfo_exists():
                self.large_popup.destroy()
            self.summary.configure(text='已更换项目，请打开或重新检查数据集。')
        paths = catalog.get('dataset_reports', [])
        old = self.history.get()
        self.history['values'] = paths
        self.history.set(old if old in paths else paths[0] if paths else '')

    def open_history(self):
        if self.busy():
            return
        try:
            self.open_report(self.app.project / self.history.get())
        except Exception as exc:
            messagebox.showerror('无法打开检查报告', str(exc), parent=self.app.window)

    def open_report(self, path):
        path = Path(path).resolve()
        if not path.is_relative_to(self.app.project / 'runs'):
            raise ValueError('检查报告必须位于当前项目runs目录')
        report = load_report(path)
        self.report, self.report_path = report, path
        self.history.set(path.relative_to(self.app.project).as_posix())
        for entry, value in [(self.source, report['request']['source']), (self.name, report['spec']['name']),
                             (self.classes, ', '.join(report['spec']['classes']))]:
            entry.delete(0, 'end')
            entry.insert(0, value)
        self.allow_background.set(report['spec']['missing_labels'] == 'background')
        counts = ' · '.join(f'{split} {value["images"]}张/{value["boxes"]}框' for split, value in report['summary'].items())
        self.summary.configure(text=f'{counts} · 错误{report["error_count"]} · 警告{report["warning_count"]} · ' +
                               ('可导出训练配置（不代表已完成训练）' if report['ready_for_training'] else '修正错误并重新检查后才能导出'))
        self.populate()

    def populate(self):
        self.images.delete(*self.images.get_children())
        self.canvas.delete('all')
        self.photo = self.original_photo = None
        self.current_frame_index = None
        if not self.report:
            return
        for index, record in enumerate(self.report['images']):
            problems = [self.report['issues'][i] for i in record['issue_indices']]
            severity = 'error' if any(p['severity'] == 'error' for p in problems) else 'warning' if problems else 'ok'
            selected_filter = self.filter.get()
            if selected_filter in ('train', 'val') and record['split'] != selected_filter:
                continue
            if selected_filter == '有问题' and not problems:
                continue
            self.images.insert('', 'end', iid=str(index), values=(record['split'], record['relative'], len(record['boxes']),
                              {'error': '错误', 'warning': '警告', 'ok': '通过'}[severity]), tags=(severity,))
        children = self.images.get_children()
        if children:
            self.images.selection_set(children[0])

    def selected_index(self):
        selection = self.images.selection()
        return int(selection[0]) if selection else None

    def render_selected(self):
        index = self.selected_index()
        if self.busy() or index is None or not self.report:
            return
        record = self.report['images'][index]
        self.canvas.delete('all')
        self.original_photo = None
        self.canvas.create_text(15, 20, text='正在读取图片…', fill='#edf4fc', anchor='nw')
        problems = [self.report['issues'][i] for i in record['issue_indices']]
        problem_text = '；'.join(f'行{p["line"]}：{p["message"]}' if p['line'] else p['message'] for p in problems)
        self.caption.configure(text=record['path'] + ('\n' + problem_text if problem_text else '\n标签：' + record['label']))
        self.app.start('dataset_preview', {'dataset_report': self.report_path.relative_to(self.app.project).as_posix(), 'image_index': index})

    def show_frame(self, result):
        if not self.report or result['index'] != self.selected_index():
            self.app.window.after(50, self.render_selected)
            return
        frame = Path(result['frame']).resolve()
        if not frame.is_relative_to(self.app.project / 'runs'):
            raise ValueError('预览帧位置异常')
        self.original_photo = tk.PhotoImage(file=str(frame))
        self.current_frame_index = result['index']
        self.redraw()

    def draw_canvas(self, canvas):
        if not self.original_photo or self.current_frame_index is None:
            return None
        ratio = max(1, math.ceil(self.original_photo.width()/max(1, canvas.winfo_width())),
                    math.ceil(self.original_photo.height()/max(1, canvas.winfo_height())))
        photo = self.original_photo.subsample(ratio, ratio) if ratio > 1 else self.original_photo
        canvas.delete('all')
        canvas.create_image(0, 0, image=photo, anchor='nw')
        w, h = photo.width(), photo.height()
        for box in self.report['images'][self.current_frame_index]['boxes']:
            x, y, bw, bh = box['xywh']
            x1, y1, x2, y2 = (x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h
            canvas.create_rectangle(x1, y1, x2, y2, outline='#62e2bc', width=2, tags='annotation_box')
            label = f'{box["class_id"]}: {self.report["spec"]["classes"][box["class_id"]]}'
            if self.show_names.get():
                canvas.create_text(max(0, x1), max(0, y1-15), text=label, fill='#62e2bc', anchor='nw')
        return photo

    def redraw(self):
        if self.original_photo:
            self.photo = self.draw_canvas(self.canvas)
            if self.large_popup is not None and self.large_popup.winfo_exists():
                self.large_photo = self.draw_canvas(self.large_canvas)

    def open_large(self):
        if not self.original_photo:
            return
        if self.large_popup is not None and self.large_popup.winfo_exists():
            self.large_popup.lift()
            return
        self.large_popup = tk.Toplevel(self.app.window)
        self.large_popup.title('标注大图 · 勾选主窗口“显示类别”可查看类别名称')
        self.large_popup.geometry('1000x650')
        self.large_canvas = tk.Canvas(self.large_popup, background='#080f18', highlightthickness=0)
        self.large_canvas.pack(fill='both', expand=True)
        self.large_canvas.bind('<Configure>', lambda _: self.redraw())

    def statistics(self):
        if not self.report:
            return
        popup = tk.Toplevel(self.app.window)
        popup.title('数据集统计 · ' + self.report['spec']['name'])
        text = tk.Text(popup, width=85, height=22)
        text.pack(fill='both', expand=True)
        for split, summary in self.report['summary'].items():
            text.insert('end', f'{split}：{summary["images"]}张，{summary["boxes"]}个有效框，缺失标签{summary["missing_labels"]}张\n尺寸：{summary["dimensions"]}\n')
            for cid, name in enumerate(self.report['spec']['classes']):
                text.insert('end', f'  {cid} {name}：{summary["class_boxes"][cid]}框 / {summary["class_images"][cid]}张\n')
        text.insert('end', '\n' + self.report['validation_scope'] + '\n原始数据未改写；当前板端批量评测仍要求同尺寸图片，数据模块没有此限制。')
        text.configure(state='disabled')

    def show_issues(self):
        if not self.report:
            return
        popup = tk.Toplevel(self.app.window)
        popup.title('问题清单 · 双击定位图片；外部修改后需重新检查')
        popup.geometry('1100x480')
        tree = ttk.Treeview(popup, columns=('level', 'file', 'line', 'message'), show='headings')
        for key, title, width in [('level', '级别', 60), ('file', '文件', 250), ('line', '行号', 45), ('message', '原因', 700)]:
            tree.heading(key, text=title)
            tree.column(key, width=width)
        scroll = ttk.Scrollbar(popup, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')
        for index, issue in enumerate(self.report['issues']):
            tree.insert('', 'end', iid=str(index), values=(issue['severity'], issue['image'] or issue['label'], issue['line'] or '', issue['code'] + ': ' + issue['message']))
        def locate(_):
            if not tree.selection():
                return
            issue = self.report['issues'][int(tree.selection()[0])]
            if self.locate_issue(int(tree.selection()[0])):
                popup.destroy()
            else:
                messagebox.showinfo('关联文件', issue['label'] or issue['message'], parent=popup)
        tree.bind('<Double-1>', locate)

    def locate_issue(self, index):
        issue = self.report['issues'][index]
        match = next((i for i, r in enumerate(self.report['images']) if r['path'] == issue['image']), None)
        if match is None:
            return False
        self.filter.current(0)
        self.populate()
        self.images.selection_set(str(match))
        self.images.see(str(match))
        return True

    def export(self):
        if not self.report or self.busy():
            return
        if self.report['error_count']:
            return messagebox.showinfo('不能导出', '请修正问题清单中的错误并重新检查；不会修改或自动修复源标签。', parent=self.app.window)
        if self.annotation_process and self.annotation_process.poll() is None:
            return messagebox.showinfo('标注工具尚未关闭', '请保存并关闭本次打开的LabelImg，再重新检查数据后导出。', parent=self.app.window)
        self.app.start('dataset_export', {'dataset_report': self.report_path.relative_to(self.app.project).as_posix()})

    def annotate(self):
        index = self.selected_index()
        if index is None or self.busy():
            return
        candidates = discover_labelimg()
        executable = candidates[0] if len(candidates) == 1 else filedialog.askopenfilename(parent=self.app.window, title='选择已有LabelImg程序', filetypes=[('LabelImg', 'labelImg.exe'), ('程序', '*')])
        if not executable:
            return
        if not messagebox.askyesno('打开外部标注工具', 'LabelImg中保存会修改原始标签。请确认使用YOLO格式，避免改变类别顺序；保存退出后必须重新检查数据集。\n是否打开？', parent=self.app.window):
            return
        try:
            record = self.report['images'][index]
            self.annotation_process = launch_labelimg(executable, record['path'], self.report_path.parent / 'labelimg_classes.txt', record['label'] and Path(record['label']).parent)
            self.summary.configure(text='已打开LabelImg；源数据可能被外部修改，保存退出后请重新检查。没有自动转换或保存标签。')
        except Exception as exc:
            messagebox.showerror('无法打开LabelImg', str(exc), parent=self.app.window)

    def completed(self, job):
        if job['action'] == 'dataset_scan':
            self.open_report(self.app.project / job['directory'] / 'dataset_report.json')
        elif job.get('dataset_frame_result'):
            self.show_frame(job['dataset_frame_result'])
        elif job.get('dataset_export_result'):
            result = job['dataset_export_result']
            self.summary.configure(text='已导出：' + result['yaml'] + '\n' + result['message'])

    def failed(self, job):
        if job['action'] == 'dataset_preview':
            self.canvas.delete('all')
            self.canvas.create_text(15, 20, text='无法显示图片；请查看问题清单及下方日志。\n若已修改源数据，请重新检查。', fill='#ff9292', anchor='nw')
