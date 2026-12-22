"""Worker discovery, device choice and locked side-by-side replacement."""
from contextlib import ExitStack
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from . import bootstrap as boot
from .media_tools import StartupError


def transnet_python():
    """Detect the isolated worker without executing its Python or importing torch."""
    if os.getenv('HIGHLIGHT_PORTABLE') == '1':
        return None
    if boot._apple_silicon():
        # Only a verified native environment can supply this bundled wheel.
        if 'HIGHLIGHT_WEMM_PYTHON' in os.environ:
            return None
        try:
            home = boot._active_home(boot.data_root())
            boot._verified_mode(home)
            return boot._wemm_at(home)
        except (OSError, RuntimeError, ValueError, StartupError):
            return None
    if sys.platform in ('win32', 'darwin'):
        if 'HIGHLIGHT_WEMM_PYTHON' in os.environ:
            return None
        from . import native_bundle as native
        try:
            home, _ = native._roots()
            return native.smart_python(boot._active_home(home))
        except (OSError, RuntimeError, ValueError, StartupError):
            return None
    if sys.platform != 'linux':
        return None
    home = boot._active_home(boot.data_root())
    managed = boot._managed_linux()
    if not managed and ('HIGHLIGHT_RUNTIME_ROOT' in os.environ or 'HIGHLIGHT_WEMM_PYTHON' in os.environ):
        return None
    if not managed or boot.needs_worker_python():
        # An inferred root or different editor ABI requires a verified pair.
        try:
            boot._verified_mode(home)
        except (OSError, RuntimeError, ValueError, StartupError):
            return None
    return boot._transnet_at(home)


def transnet_at(home):
    from importlib.machinery import PathFinder
    try:
        root = boot._safe(home / '.venv-transnet')
        python = boot._safe(root / 'bin') / 'python'  # venv symlink; do not resolve it
        site = boot._safe(root / 'lib/python3.12/site-packages')
        if (not python.is_file() or not os.access(python, os.X_OK) or not python.stat().st_size
                or not boot._safe(root / 'pyvenv.cfg').is_file() or os.path.lexists(root / '.installing')):
            return None
        for name in ('torch', 'transnetv2_pytorch', 'ffmpeg', 'numpy', 'tqdm'):
            spec = PathFinder.find_spec(name, [str(site)])
            if not spec or not spec.origin or not boot._safe(Path(spec.origin)).is_file():
                return None
        return python
    except (OSError, ImportError, ValueError):
        pass
    return None


def linked_worker(python):
    cfg = boot._safe(python.parents[1] / 'pyvenv.cfg')
    try:
        with cfg.open('rb') as f:
            raw = f.read(65537)
        if len(raw) > 65536:
            return False
        values = {}
        for line in raw.decode('utf-8').splitlines():
            key, _, value = line.partition(' = ')
            if key in ('version', 'executable', 'home'):
                if key in values:
                    return False
                values[key] = value
        exe = Path(values['executable'])
        home = Path(values['home'])
        return (bool(re.fullmatch(r'3\.12\.\d+', values['version']))
                and exe.is_absolute() and home.is_absolute() and exe.name == 'python3.12'
                and python.samefile(boot._safe(exe)) and python.samefile(home / 'python3.12'))
    except (OSError, ValueError, KeyError):
        return False


def cuda_available(env):
    if env.get('CUDA_VISIBLE_DEVICES') in ('', '-1'):
        return False
    # Driver metadata only. Bound slow/unresponsive drivers in a child.
    probe = '''
import ctypes as c, sys
from pathlib import Path
wsl = Path('/usr/lib/wsl/lib/libcuda.so.1')
if sys.platform == 'win32':
    drv = c.WinDLL('nvcuda.dll', winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
else:
    drv = c.CDLL(str(wsl) if wsl.is_file() else 'libcuda.so.1')
version, count, dev, major = (c.c_int() for _ in range(4))
if (drv.cuInit(0) or drv.cuDriverGetVersion(c.byref(version)) or version.value < (12080 if sys.platform == 'win32' else 12090)
        or drv.cuDeviceGetCount(c.byref(count))):
    sys.exit(1)
for i in range(count.value):
    if (not drv.cuDeviceGet(c.byref(dev), i)
            and not drv.cuDeviceGetAttribute(c.byref(major), 75, dev) and major.value >= 8):
        sys.exit(0)
sys.exit(1)
'''
    try:
        return subprocess.run([sys.executable, '-ISB', '-c', probe], env=env, timeout=8,
                              stderr=subprocess.DEVNULL, cwd=env['TMPDIR']).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _new_slot(base, name, safe):
    for candidate in boot._slots(name):
        slot = safe(base / candidate)
        if not os.path.lexists(slot):
            slot.mkdir(mode=0o700)
            return slot
        if not slot.is_dir():
            raise boot.InstallError('verify')
    raise boot.InstallError('exists')


def _discard_slot(slot, original, mac_lock, safe):
    try:
        if not os.path.samestat(original, safe(slot).lstat()):
            return
        lock = slot / '.wemm-lock'
        if mac_lock is not None and os.path.samestat(mac_lock, lock.lstat()):
            with boot._ai_lock(slot):
                lock.unlink()
        slot.rmdir()  # Never recurse into a slot left behind by a child.
    except (OSError, RuntimeError, ValueError, StartupError):
        pass


def publish_worker(base, name, mode, offline, cache, progress):
    # The parent holds the install lock. Only a verified child may publish a slot.
    from . import native_bundle as native
    safe = native._safe
    receipt = safe(base / (name + '-ready'))
    boot._require_new(receipt)
    slot = _new_slot(base, name, safe)
    original = slot.lstat()
    mac_lock = None
    try:
        with ExitStack() as pins:
            native._directory(pins, slot, create=False)
            if sys.platform == 'darwin':
                # Own the persistent flock file so an interrupted slot can be released.
                with (slot / '.wemm-lock').open('xb') as out:
                    mac_lock = os.fstat(out.fileno())
            result = boot._isolated(mode, offline, cache, progress, target_home=slot)
            if (result != mode or not os.path.samestat(original, safe(slot).lstat())
                    or os.path.lexists(slot / '.wemm-installing') or boot._verified_mode(slot) != mode
                    or (name == '.ai-cuda' and boot._verified_mode(base) != 'cpu')):
                raise boot.InstallError('verify')
            marker = safe(slot / '.venv-wemm/.highlight-verified')
            if marker.lstat().st_nlink != 1:
                raise boot.InstallError('verify')
            os.link(marker, safe(receipt))
    except BaseException:
        _discard_slot(slot, original, mac_lock, safe)
        raise
    return mode


def _automatic_mode(home, offline, native):
    if sys.platform == 'darwin':
        return 'cpu'
    with tempfile.TemporaryDirectory(dir=home, prefix='.bootstrap-') as tmp:
        env = native._env(Path(tmp)) if sys.platform == 'win32' else boot._env(Path(tmp), offline)
        return 'cuda' if boot._cuda(env) else 'cpu'


def reuse_or_upgrade(home, *, offline, bundle, requested='auto', progress=None):
    from . import native_bundle as native
    safe = native._safe
    runtime = safe(Path(os.environ.get('HIGHLIGHT_RUNTIME_ROOT', home)))
    cache = safe(Path(bundle).expanduser().absolute() if bundle is not None else home / 'offline')
    boot._outside_workers(home, runtime, cache)
    with ExitStack() as stack:
        native._directory(stack, home, create=True)
        stack.enter_context(native._install_lock(home))
        active = boot._active_home(home)
        state, current = boot._inspect_worker(active)
        if current is None:
            if requested != 'repair' and not (requested == 'auto' and state == 'legacy'):
                raise boot.InstallError(state if state in ('existing', 'legacy') else 'incomplete') from None
            boot._require_worker_python()
            requested = 'auto'
            (progress or boot._print_stage)('正在另建独立 PyTorch 环境，保留原目录。')
        if requested == 'repair':
            return current
        if requested != 'auto':
            if current != requested:
                boot._require_worker_python()
                raise boot.InstallError('conflict')
            return current
        if current == 'cuda':
            return 'cuda'  # The locked CUDA wheel also supports CPU inference.
        if boot._apple_silicon() and current == 'cpu':
            return current
        if boot.needs_worker_python():
            (progress or boot._print_stage)('复用已校验的 CPU 运行库。升级到 CUDA 请在 CPython 3.12 环境中运行 '
                                       'python -m highlight_agent.bootstrap --auto。')
            return current
        mode = _automatic_mode(home, offline, native)
        if current == mode:
            return 'cpu'
        name = '.ai-repair' if current is None else '.ai-cuda'
        return boot._publish_worker(active, name, mode, offline, cache, progress or boot._print_stage)


def ensure_ai(mode, *, offline, bundle, progress=None):
    """Install if missing. Inspect and publish replacements under the home lock."""
    from . import native_bundle as native
    if os.getenv('HIGHLIGHT_PORTABLE') == '1' or 'HIGHLIGHT_WEMM_PYTHON' in os.environ:
        raise boot.InstallError('external')
    if sys.platform == 'linux':
        boot._platform(editor=True)  # Reuse doesn't require the creating interpreter.
        home = native._safe(boot.data_root())
    else:
        home, _ = native._roots()
    if boot.ai_busy():
        raise boot.InstallError('busy')
    if (not os.path.lexists(home / '.venv-wemm') and not os.path.lexists(home / '.ai-repair-ready')
            and not (sys.platform == 'linux' and os.path.lexists(home / '.venv-transnet'))):
        boot._require_worker_python()
        return boot.install_ai('auto' if mode == 'repair' else mode, offline=offline, bundle=bundle, progress=progress)
    return boot._reuse_or_upgrade(home, offline=offline or boot.offline_requested(), bundle=bundle,
                                  requested=mode, progress=progress)
