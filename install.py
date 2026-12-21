"""Optional CPython-only source bootstrap. Normal installations use pip."""
import os
import sys

if __name__ == '__main__':
    if sys.version_info[:2] < (3, 12):
        raise SystemExit('此离线安装器需要 CPython 3.12+。Python 3.11 可在虚拟环境中用 python -m pip install --only-binary=:all: . 安装编辑器。')
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        if sys.platform == 'win32':
            # Windows execv neither quotes argv nor waits for the new process.
            sys.dont_write_bytecode = True
            sys.path[:] = [os.path.join(sys.base_prefix, d) for d in ('Lib', 'DLLs')]
            import subprocess
            keys = ('SystemRoot', 'WINDIR', 'LOCALAPPDATA', 'USERPROFILE', 'PROCESSOR_ARCHITECTURE',
                    'HIGHLIGHT_HOME', 'HIGHLIGHT_RUNTIME_ROOT', 'HIGHLIGHT_WEMM_PYTHON',
                    'HIGHLIGHT_PORTABLE', 'HIGHLIGHT_AUTO_RUNTIME', 'HIGHLIGHT_OFFLINE',
                    'HF_HUB_OFFLINE', 'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER')
            env = {k: os.environ[k] for k in keys if k in os.environ}
            raise SystemExit(subprocess.call([sys._base_executable, '-ISB', '-X', 'utf8', *sys.argv], env=env))
        os.execv(sys.executable, [sys.executable, '-ISB', __file__, *sys.argv[1:]])
    from pathlib import Path

    if sys.platform == 'win32':
        import stat
        root = Path(__file__).parent
        package = root / 'src/highlight_agent'
        # Check before resolving or importing through a redirected source path.
        modules = ('__init__ windows_install bootstrap editor_wheels paths media_tools win_media '
                   'native_bundle native_bundle_lock')
        try:
            if ('..' in Path(sys.argv[0]).parts or len(root.drive) != 2 or
                    any(p.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                        for p in (*reversed(package.parents), package, Path(__file__),
                                  *(package / (m + '.py') for m in modules.split())))):
                raise ValueError
        except (ValueError, OSError):
            raise SystemExit('请在完整解压、无重解析点的本地源码目录运行 python install.py。')
        sys.path.append(str(package.parent))
        from highlight_agent.windows_install import main

        raise SystemExit(main(source=root))

    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / 'src'))
    from highlight_agent.bootstrap import main

    raise SystemExit(main(source=root))
