"""Only the system picker grants access. Browser commands carry a session ticket."""
import base64
import ntpath
import os
import re
import subprocess
import sys
import threading
import uuid

from .agent.project_store import _directory, _identity as _directory_identity


_PICKER = '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
_dialog_lock = threading.Lock()
# A fixed script, with the initial directory supplied as data on stdin. No shell interpolation.
_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
$start = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String([Console]::ReadLine()))
$file = $start -eq ''
if ($file) {
  $d = New-Object System.Windows.Forms.OpenFileDialog
  $d.Title = '选择 WeMM LoRA 文件'
  $d.Filter = 'LoRA (*.safetensors)|*.safetensors'
  $d.Multiselect = $false
  $d.DereferenceLinks = $false
  $d.RestoreDirectory = $true
} else {
  $d = New-Object System.Windows.Forms.FolderBrowserDialog
  $d.RootFolder = [Environment+SpecialFolder]::Desktop
  $d.SelectedPath = $start
  $d.ShowNewFolderButton = $true
  $d.Description = '选择视频、剪辑表或项目所在的文件夹'
}
try {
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
    $selected = if ($file) { $d.FileName } else { $d.SelectedPath }
    [Console]::WriteLine([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($selected)))
  } else { [Console]::WriteLine('CANCEL') }
} finally { $d.Dispose() }
"""
# The macOS script has no parameters, including the initial directory. Never
# interpret browser input or even a previously selected name as AppleScript.
_MAC_SCRIPT = """
try
    activate
    set selectedFolder to choose folder with prompt "选择视频、剪辑表或项目所在的文件夹"
    return "OK:" & (POSIX path of selectedFolder)
on error number -128
    return "CANCEL"
end try
"""


_MAC_LORA = """
try
    activate
    set selectedFile to choose file with prompt "选择 WeMM LoRA 文件"
    return "OK:" & (POSIX path of selectedFile)
on error number -128
    return "CANCEL"
end try
"""


class _SelectedRoot(str):
    """Bind the server-side grant to the directory opened by project_store."""


def display(root):
    if sys.platform == 'linux' and re.match(r'^/mnt/[a-z](?:/|$)', root):
        return root[5].upper() + ':\\' + root[7:].replace('/', '\\')
    return root


def _linux_lora():
    if os.path.isfile('/usr/bin/zenity'):
        cmd = ['/usr/bin/zenity', '--file-selection', '--title=选择 WeMM LoRA 文件',
               '--file-filter=LoRA | *.safetensors']
    else:
        cmd = ['/usr/bin/kdialog', '--getopenfilename', '.', '*.safetensors|LoRA', '--title', '选择 WeMM LoRA 文件']
    keys = ('HOME', 'USER', 'LANG', 'LC_CTYPE', 'DISPLAY', 'XAUTHORITY', 'WAYLAND_DISPLAY',
            'DBUS_SESSION_BUS_ADDRESS', 'XDG_RUNTIME_DIR', 'XDG_CURRENT_DESKTOP', 'TMPDIR')
    env = {k: os.environ[k] for k in keys if k in os.environ}
    result = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, timeout=240, env=env)
    if result.returncode == 1 and not result.stdout:
        return None
    result.check_returncode()
    return result.stdout.removesuffix(b'\n').decode('utf-8')


def _select(initial, *, lora=False):
    if not _dialog_lock.acquire(blocking=False):
        raise ValueError('请先完成已有的文件选择。')
    try:
        if lora and sys.platform == 'linux' and not os.path.isfile(_PICKER):
            return _linux_lora()
        if sys.platform == 'darwin':
            env = {k: os.environ[k] for k in ('HOME', 'TMPDIR', 'USER', 'LANG', 'LC_CTYPE') if k in os.environ}
            output = subprocess.run(['/usr/bin/osascript', '-e', _MAC_LORA if lora else _MAC_SCRIPT],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, check=True, timeout=240, env=env).stdout
            data = output.removesuffix(b'\n')
            if data == b'CANCEL':
                return None
            if len(data) > 65536 or not data.startswith(b'OK:/'):
                raise ValueError
            return data[3:].decode('utf-8')
        encoded = base64.b64encode(_SCRIPT.encode('utf-16le')).decode('ascii')
        if sys.platform == 'win32':
            picker = ntpath.join(os.environ['SystemRoot'], 'System32', 'WindowsPowerShell',
                                 'v1.0', 'powershell.exe')
            keys = ('SystemRoot', 'SystemDrive', 'WINDIR', 'USERPROFILE', 'TEMP', 'TMP', 'PATH')
        else:
            picker = _PICKER
            keys = ('PATH', 'WSL_INTEROP', 'WSL_DISTRO_NAME', 'LANG')
        command = [picker, '-NoProfile', '-NonInteractive', '-STA', '-WindowStyle', 'Hidden', '-EncodedCommand', encoded]
        env = {k: os.environ[k] for k in keys if k in os.environ}
        start = b'' if lora else display(initial).encode()
        if not lora and not start:
            raise ValueError
        data = subprocess.run(command, input=base64.b64encode(start) + b'\n',
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
                              timeout=240, env=env).stdout.strip()
        if data == b'CANCEL':
            return None
        if not data or len(data) > 65536:
            raise ValueError
        return base64.b64decode(data, validate=True).decode('utf-8')
    except (OSError, KeyError, ValueError, subprocess.SubprocessError):
        raise ValueError('无法打开系统文件选择窗口，请在本机重试。') from None
    finally:
        _dialog_lock.release()


def _local(path):
    if sys.platform == 'darwin':
        if (not isinstance(path, str) or not path.startswith('/') or path.startswith('//')
                or re.search(r'[\x00-\x1f\x7f]', path)
                or any(p in ('', '.', '..') for p in path.removesuffix('/').split('/')[1:])):
            raise ValueError('请使用本机磁盘上的文件夹。')
        return path.removesuffix('/') or '/'
    if not isinstance(path, str) or not re.fullmatch(r'[a-zA-Z]:\\[^\x00-\x1f:/*?"<>|]*', path):
        raise ValueError('请使用本机磁盘上的文件夹。')
    parts = path[3:].rstrip('\\').split('\\') if path[3:].rstrip('\\') else []
    if any(not p or p in ('.', '..') or p.endswith((' ', '.')) for p in parts):
        raise ValueError('请使用本机磁盘上的文件夹。')
    if sys.platform == 'win32':
        # _directory checks the drive and pins every component before granting access.
        return ntpath.join(path[:3], *parts)
    drive = '/mnt/' + path[0].lower()
    if not os.path.ismount(drive):
        raise ValueError('请使用已挂载的本地文件夹。')
    return os.path.join(drive, *parts)


def _identity(root):
    try:
        with _directory(root) as fd:
            return _directory_identity(fd)
    except (OSError, ValueError):
        raise ValueError('文件夹无效或不可用，请重新选择。') from None


def choose_lora():
    path = _select(None, lora=True)
    if path is None or (sys.platform == 'linux' and path.startswith('/')):
        return path
    return _local(path)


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
    if sys.platform in ('darwin', 'win32'):
        root = _SelectedRoot(chosen['root'])
        root.folder_identity = chosen['identity']
        return root
    return chosen['root']
