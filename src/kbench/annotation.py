"""Locate and explicitly launch a user's existing external LabelImg installation."""
from pathlib import Path
import os
import subprocess
import sys


def discover_labelimg():
    registry = Path.home() / '.conda/environments.txt'
    candidates = []
    if registry.is_file():
        for line in registry.read_text(encoding='utf-8', errors='replace').splitlines():
            if line.strip():
                executable = Path(line.strip()) / 'Scripts/labelImg.exe'
                if executable.is_file():
                    candidates.append(str(executable))
    return candidates


def labelimg_command(executable, image, classes, labels):
    executable, image, classes, labels = map(Path, (executable, image, classes, labels))
    if not executable.is_file() or executable.name.casefold() not in {'labelimg.exe', 'labelimg'}:
        raise ValueError('请选择已有LabelImg程序，不会自动安装')
    if not image.is_file() or not classes.is_file() or not labels.is_dir():
        raise ValueError('图片、类别文件或标签目录不存在；请核对数据源')
    return [str(executable.resolve()), str(image.resolve()), str(classes.resolve()), str(labels.resolve())]


def launch_labelimg(executable, image, classes, labels):
    command = labelimg_command(executable, image, classes, labels)
    env = {k: v for k, v in os.environ.items() if not k.startswith('_PYI_') and k != '_MEIPASS2'}
    # Do not leak frozen launcher DLL lookup paths into the external Qt application.
    frozen = sys.platform == 'win32' and getattr(sys, 'frozen', False)
    if frozen:
        import ctypes
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    try:
        return subprocess.Popen(command, env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    finally:
        if frozen:
            ctypes.windll.kernel32.SetDllDirectoryW(sys._MEIPASS)
