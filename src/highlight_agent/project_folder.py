"""Let the Windows user choose a local folder. Browser commands carry only a session ticket."""
import base64
import os
import re
import subprocess
import threading
import uuid

from .agent.project_store import _directory


_PICKER = '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
_dialog_lock = threading.Lock()
# A fixed script, with the initial directory supplied as data on stdin. No shell interpolation.
_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
$start = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String([Console]::ReadLine()))
$d = New-Object System.Windows.Forms.FolderBrowserDialog
try {
  $d.RootFolder = [Environment+SpecialFolder]::Desktop
  $d.SelectedPath = $start
  $d.ShowNewFolderButton = $true
  $d.Description = '选择视频、EDL 或项目所在的文件夹'
  # A transparent, active owner keeps only this picker above ordinary windows.
  $owner = New-Object System.Windows.Forms.Form
  try {
    $owner.ShowInTaskbar = $false
    $owner.FormBorderStyle = 'None'
    $owner.StartPosition = 'CenterScreen'
    $owner.Width = 1
    $owner.Height = 1
    $owner.Opacity = 0
    $owner.TopMost = $true
    $owner.Show()
    $owner.Activate()
    $result = $d.ShowDialog($owner)
  } finally { $owner.Dispose() }
  if ($result -eq [System.Windows.Forms.DialogResult]::OK) {
    [Console]::WriteLine([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($d.SelectedPath)))
  } else { [Console]::WriteLine('CANCEL') }
} finally { $d.Dispose() }
"""


def display(root):
    if re.match(r'^/mnt/[a-z](?:/|$)', root):
        return root[5].upper() + ':\\' + root[7:].replace('/', '\\')
    return root


def _select(initial):
    if not _dialog_lock.acquire(blocking=False):
        raise ValueError('请先完成已有的文件夹选择。')
    try:
        encoded = base64.b64encode(_SCRIPT.encode('utf-16le')).decode('ascii')
        command = [_PICKER, '-NoProfile', '-NonInteractive', '-STA', '-WindowStyle', 'Hidden', '-EncodedCommand', encoded]
        env = {k: os.environ[k] for k in ('PATH', 'WSL_INTEROP', 'WSL_DISTRO_NAME', 'LANG') if k in os.environ}
        data = subprocess.run(command, input=base64.b64encode(display(initial).encode()) + b'\n',
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
                              timeout=240, env=env).stdout.strip()
        if data == b'CANCEL':
            return None
        if not data or len(data) > 65536:
            raise ValueError
        return base64.b64decode(data, validate=True).decode('utf-8')
    except (OSError, ValueError, subprocess.SubprocessError):
        raise ValueError('无法打开系统文件夹窗口，请在本机重试。') from None
    finally:
        _dialog_lock.release()


def _local(path):
    if not isinstance(path, str) or not re.fullmatch(r'[a-zA-Z]:\\[^\x00-\x1f:/*?"<>|]*', path):
        raise ValueError('请使用本机磁盘上的文件夹。')
    drive = '/mnt/' + path[0].lower()
    parts = path[3:].rstrip('\\').split('\\') if path[3:].rstrip('\\') else []
    if not os.path.ismount(drive) or any(not p or p in ('.', '..') or p.endswith((' ', '.')) for p in parts):
        raise ValueError('请使用已挂载的本地文件夹。')
    return os.path.join(drive, *parts)


def _identity(root):
    try:
        with _directory(root) as fd:
            st = os.fstat(fd)
            return st.st_dev, st.st_ino
    except (OSError, ValueError):
        raise ValueError('文件夹无效或不可用，请重新选择。') from None


def choose(initial):
    path = _select(initial)
    if path is None:
        return None
    root = _local(path)
    return dict(token=uuid.uuid4().hex, root=root, identity=_identity(root))


def resolve(chosen, token, default):
    if token == '' and not chosen:
        return default
    if (not chosen or not isinstance(token, str) or token != chosen['token']
            or chosen['identity'] != _identity(chosen['root'])):
        raise ValueError('所选位置已失效，请重新选择。')
    return chosen['root']
