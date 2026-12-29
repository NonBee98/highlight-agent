"""一次性命令行入口。无 GUI、无项目历史；仅发布用户明确指定的文件。"""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from fractions import Fraction
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid


class CLIError(Exception):
    """只放可直接公开的固定消息，不转发文件路径或上游异常。"""


def _write(stream, text):
    if hasattr(stream, 'buffer'):
        stream.buffer.write(text.encode('utf-8'))
        stream.buffer.flush()
    else:
        stream.write(text)


class Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, add_help=False, allow_abbrev=False, **kwargs)
        self._positionals.title = '位置参数'
        self._optionals.title = '选项'
        self.add_argument('-h', '--help', action='help', help='显示帮助并退出')

    def print_help(self, file=None):
        _write(file or sys.stdout, self.format_help().replace('usage:', '用法:', 1))

    def error(self, message):
        # argparse 的默认错误会原样回显参数，包括意外传入的密钥。
        raise CLIError(f'参数缺失或冲突，请查看 {self.prog} --help。')


def _target_clips(text):
    if not re.fullmatch(r'0*[0-9]{1,4}', text):
        raise CLIError('--target-clips 必须是 0 到 9999 之间的整数。')
    return int(text.lstrip('0') or '0')


def _merge_threshold(text):
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 <= value <= 1:
        raise CLIError('--merge-threshold 必须是 0 到 1 之间的有限数。')
    return value


def _parser():
    default_encoder = 'mobilenet' if os.getenv('HIGHLIGHT_PORTABLE') == '1' else 'viclip'
    p = Parser(prog='highlight', description='本地视频剪辑。时间单位为秒，输出文件必须不存在。')
    commands = p.add_subparsers(dest='command', required=True, title='命令', metavar='命令')
    commands.add_parser('devices', description='查看可用加速设备及 --device 选项', help='列出可用加速设备')
    weights = commands.add_parser('weights', help='离线检查本地 AI 权重，指定 --install 才下载')
    weights.add_argument('model', choices=('wemm', 'viclip'), help='选择 WeMM 或 ViCLIP')
    weights.add_argument('--install', action='store_true', help='校验并从官方来源补齐所选权重，不安装运行库')
    for name, description in (
        ('probe', '读取本地视频时长、分辨率、帧率和音轨信息'),
        ('preprocess', '按场景变换切片，过滤黑屏、静止和模糊，导出净片'),
        ('render', '按有序、无重叠的时间区间渲染；含起点，不含终点'),
        ('auto', '预处理后按四维场景高光选片并渲染；无入选片段不生成视频'),
    ):
        cmd = commands.add_parser(name, description=description, help=description)
        cmd.add_argument('video', metavar='VIDEO', help='本地视频文件')
        if name != 'probe':
            cmd.add_argument('--device', metavar='DEVICE', default='auto',
                             help='auto（默认，GPU 优先）、cpu 或 highlight devices 列出的显卡标记')
            cmd.add_argument('-o', '--output', metavar='OUT.mp4', required=True,
                             help='输出到已有目录，相对路径以当前工作目录为准')
        if name in ('preprocess', 'auto'):
            cmd.add_argument('--merge-encoder', choices=('mobilenet', 'viclip', 'none'), default=default_encoder,
                             help='相邻切片合并：viclip（精细 · CPUBone-Nano + ViCLIP）、mobilenet（极速 · CPUBone-Nano）'
                                  '或 none（不合并，保留短片段并忽略 --target-clips），默认 %(default)s')
            cmd.add_argument('--merge-threshold', metavar='T', type=_merge_threshold,
                             help='合并相似度 0–1；极速默认 0.991，精细默认 0.930。按目标数合并时不使用。')
            cmd.add_argument('--target-clips', metavar='N', type=_target_clips, default=0,
                             help='预处理目标切片数，1–9999 按视觉相似度合并，不跨剔除接缝；0（默认）按阈值合并。不是高光片数。')
            cmd.add_argument('--merge-continuity', action='store_true',
                             help='用多帧复核相邻切片的边界，默认关闭。仅在启用合并且 --target-clips 为 0 时生效。')
        if name == 'preprocess':
            cmd.add_argument('--edl', metavar='CUTS.json', help='另存净片时间轴；请配合净片渲染，不要套用到原片')
        if name == 'render':
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument('--range', action='append', metavar='START:END', help='可重复，如 --range 0:1.5 --range 3:4')
            source.add_argument('--edl', metavar='CUTS.json', help='读取含 start、end 的数组或含 clips 数组的对象')
        if name == 'auto':
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument('--allow-cloud', action='store_true', help='明确同意把采样画面和文本发送给所选云服务商，可能产生费用')
            mode.add_argument('--wemm', action='store_true', help='仅使用本地 WeMM（默认），按需补齐权重，不回退云端')
            cmd.add_argument('--lora', metavar='FILE.safetensors', help='本地 WeMM：使用同目录 adapter_config.json，加载时合并')
            cmd.add_argument('--provider', metavar='NAME', help='volcengine（默认）、kimi、dashscope、zhipu、openrouter，使用对应的服务商大写名_API_KEY 环境变量')
            cmd.add_argument('--key-stdin', action='store_true', help='改从标准输入管道读取一行密钥，不接受命令行明文')
    return p


@contextmanager
def _quiet():
    # 旧预处理会 print，客户端调试日志可能包含请求正文。只让本入口写标准流。
    previous = logging.root.manager.disable
    report = os.environ.pop('FFREPORT', None)  # 禁止 FFmpeg 在调用目录额外写日志
    try:
        logging.disable(logging.CRITICAL)
        with open(os.devnull, 'w', encoding='utf-8') as sink, redirect_stdout(sink), redirect_stderr(sink):
            yield
    finally:
        logging.disable(previous)
        if report is not None:
            os.environ['FFREPORT'] = report


@contextmanager
def _route(args, *, defer_local=False):
    if args.command != 'auto':
        yield None, None
        return
    if args.allow_cloud and getattr(args, 'lora', None) is not None:
        raise CLIError('--lora 仅适用于本地 WeMM，不能与 --allow-cloud 一起使用。')
    if not args.allow_cloud:
        if args.provider is not None or args.key_stdin:
            if args.wemm:
                raise CLIError('--wemm 不能与 --provider 或 --key-stdin 一起使用。')
            raise CLIError('--provider 或 --key-stdin 需要显式指定 --allow-cloud。')
        root = os.environ.get('HIGHLIGHT_RUNTIME_ROOT')
        if root is not None and (not Path(root).is_absolute() or '..' in Path(root).parts):
            raise CLIError('HIGHLIGHT_RUNTIME_ROOT 必须是绝对路径，且不能包含 ..')
        if os.environ.get('HIGHLIGHT_PORTABLE') == '1':
            raise CLIError('此便携版不含 WeMM 独立运行环境，不会自动转云。')
        if sys.platform in ('darwin', 'win32'):
            if not defer_local:
                from .agent.model_devices import native_ai_issue
                if issue := native_ai_issue('wemm'):
                    raise CLIError(issue)
        else:
            if sys.platform != 'linux' or (root is None and 'microsoft' not in os.uname().release.lower()):
                raise CLIError('--wemm 需要 WSL 或已设置 HIGHLIGHT_RUNTIME_ROOT 的 Linux 独立运行环境。')
            if not defer_local:
                from .agent.wemm_runtime import _PYTHON, _WORKER
                if not _PYTHON.is_file() or not _WORKER.is_file():
                    raise CLIError('未安装 WeMM 独立运行环境。')
        yield 'wemm', None
        return
    from .agent import config
    provider = args.provider if args.provider is not None else config.DEFAULT_PROVIDER
    if provider not in config.PROVIDERS:
        raise CLIError('未知云服务商，请查看 highlight auto --help。')
    spec = config.PROVIDERS[provider]
    key_name = spec['key_env']
    if args.key_stdin:
        if sys.stdin is None or sys.stdin.isatty():
            raise CLIError('--key-stdin 仅接受管道输入，不能在终端明文输入密钥。')
        key = sys.stdin.readline(8193).strip()
    else:
        key = os.environ.get(key_name, '').strip()
    if not key or key.upper() == 'EMPTY' or len(key) > 8192:
        raise CLIError(f'缺少有效云端密钥，请设置 {key_name} 或使用 --key-stdin。')
    # 便携配置不继承 .env。只把显式选择的密钥放入本进程配置，不使用通用密钥、
    # 跨服务商兜底或独立文本服务。执行外部媒体工具前移除该环境变量。
    previous = config.current_provider()
    keys = (key_name,) if config.PORTABLE else ('VLM_PROVIDER', 'VLM_API_KEY', 'DEEPSEEK_API_KEY')
    old = {k: os.environ.get(k) for k in keys}
    try:
        config.set_provider(provider)
        if config.PORTABLE:
            os.environ.pop(key_name, None)
            config.set_api_key(provider, key)
        else:
            os.environ['VLM_API_KEY'] = key
            os.environ.pop('DEEPSEEK_API_KEY', None)
        if (config.get_base_url().rstrip('/') != spec['base_url'].rstrip('/')
                or config.current_provider() != provider or config.get_api_key() != key):
            raise CLIError('云服务商或端点配置不一致，未发送请求。')
        snapshot = config.portable_cloud(provider, config.get_model()) if config.PORTABLE else None
        yield 'cloud', snapshot
    finally:
        if config.PORTABLE:
            config.set_api_key(provider, '')
            config.set_provider(previous)
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _probe(video):
    # 和轨道渲染器共用本地协议、封装白名单；先拒绝播放清单，后续才可做预处理。
    from .agent.track_video import _INPUT
    try:
        raw = subprocess.run([
            'ffprobe', '-v', 'error', *_INPUT, '-of', 'json', '-show_entries',
            'format=duration:stream=codec_type,width,height,r_frame_rate', str(video)],
            check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=90)
        info = json.loads(raw.stdout)
        v = next(s for s in info['streams'] if s['codec_type'] == 'video')
        duration = float(info['format']['duration'])
        if not math.isfinite(duration) or duration <= 0 or min(v['width'], v['height']) <= 0:
            raise ValueError
        rate = v.get('r_frame_rate', '0/1')
        return dict(duration=duration, width=v['width'], height=v['height'],
                    fps=round(float(Fraction(rate)), 6) if rate != '0/0' else 0,
                    has_audio=any(s['codec_type'] == 'audio' for s in info['streams']))
    except FileNotFoundError:
        raise CLIError('找不到 ffprobe，请检查安装。') from None
    except Exception:
        raise CLIError('无法读取本地视频，请检查格式、时长和视频流。') from None


def _cuts(args, duration):
    try:
        if args.range:
            rows = []
            for spec in args.range:
                a, b = spec.split(':')
                if not all(re.fullmatch(r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)', x) for x in (a, b)):
                    raise ValueError
                rows.append(dict(start=float(a), end=float(b)))
        else:
            data = json.loads(Path(args.edl).read_text(encoding='utf-8-sig'))
            rows = data['clips'] if isinstance(data, dict) else data
        if not isinstance(rows, list) or not rows:
            raise ValueError
        result = []
        last = 0
        for row in rows:
            a, b = row['start'], row['end']
            if (any(type(x) not in (int, float) or not math.isfinite(x) for x in (a, b))
                    or not last <= a < b <= duration):
                raise ValueError
            # EDL 只授权时间区间，不能指定媒体、文件路径或内部尾点豁免。
            result.append(dict(start=a, end=b))
            last = b
        return result
    except (ValueError, OSError, TypeError, KeyError, OverflowError):
        raise CLIError('剪点或 EDL 无效：请用秒，按时间顺序给出片内非空、不重叠的区间。') from None


def _destination(name, suffix):
    path = Path(name).absolute()
    if path.suffix.lower() != suffix or not path.parent.is_dir():
        raise CLIError(f'输出须为 {suffix} 文件，且上级目录必须存在。')
    if os.path.lexists(path):
        raise CLIError('输出已存在，请另选文件名。')
    return path


def _publish(files):
    # 工作区和用户目录可能跨磁盘。独占创建，不以 rename/replace 覆盖；失败撤回本次新建文件。
    created = []
    try:
        for source, target in files:
            with source.open('rb') as src, target.open('xb') as dst:
                created.append((target, os.fstat(dst.fileno())))
                shutil.copyfileobj(src, dst, 1024 * 1024)
    except BaseException:
        for target, original in reversed(created):
            if os.path.lexists(target) and os.path.samestat(target.lstat(), original):
                target.unlink()
        raise


def _select(stats, mode, root, cancel, settings):
    from .advanced.scene_backend import analyze
    from .advanced import scene_ui
    prepared = scene_ui.measure_final(stats, cancel)
    receipts = []
    result = analyze(prepared['video'], copy.deepcopy(prepared['clips']), mode=mode,
                     **({'on_verified': receipts.append} if mode == 'wemm' else {}),
                     run_dir=root / 'scene', seams=prepared['seams'], cancel_event=cancel,
                     **({'cloud_settings': settings} if settings is not None else {}))
    edl = scene_ui.checked_edl(result, prepared)
    if mode == 'wemm':
        from .advanced.scene_anchor import require_receipt, validate_selection
        bounds = {c['idx']: (c['start'], c['end']) for c in prepared['clips']}
        try:
            require_receipt(receipts, result, prepared['clips'], prepared['seams'])
            validate_selection(result, bounds, prepared['seams'], checked=edl)
        except ValueError as exc:
            raise CLIError('WeMM 主片校验失败，未生成视频。') from exc
    return edl, len(result['scenes'])


def _bind_cli_models(cancel, session):
    """已通过输入、输出、视频和设备校验的本地命令；同次调用共用一个会话。"""
    from .agent import acceleration as accel, device_ui
    from .preprocessing.preprocess import ModelPreparationError
    started = False

    def ensure(key):
        nonlocal started
        if cancel.is_set():
            raise InterruptedError
        try:
            from . import model_fetch
            if key in ('wemm', 'viclip') and not started:
                from . import runtime_setup
                runtime_setup.start()
                started = True
            error = model_fetch.ensure(key, cancel, lambda *_: None, session=session)
        except (KeyboardInterrupt, InterruptedError):
            cancel.set()
            raise
        except accel.DeviceError:
            raise
        except Exception as exc:
            if device_ui.device_error(exc):
                raise accel.DeviceError from None
            error = '本地模型准备失败，请检查独立运行库和模型安装。'
        if cancel.is_set():
            raise InterruptedError
        if error:
            cancel.model_issue = error  # 仅记录 ensure 的安全回执，不转发底层异常。
            raise ModelPreparationError(error)

    cancel.ensure_model = ensure


def _process(args, video, info, output, sidecar, mode, root, settings, *, session=None):
    from .agent import acceleration as accel
    from .agent import device_ui
    from .agent.track_video import render_track
    cancel = threading.Event()
    if getattr(args, 'lora', None) is not None:
        from .agent import wemm_lora
        if mode != 'wemm':
            raise CLIError('--lora 仅适用于本地 WeMM。')
        try:
            cancel._highlight_lora = wemm_lora.select(Path(args.lora).absolute())
        except wemm_lora.LoRAError as exc:
            raise CLIError(str(exc)) from None
    viclip = getattr(args, 'merge_encoder', None) == 'viclip'
    try:
        # Explicit even for the default: never inherit or mutate a GUI preference.
        accel.bind(cancel, getattr(args, 'device', device_ui.DEFAULT_DEVICE))
        device_ui.check_device(cancel, model=mode == 'wemm' or viclip)
    except accel.DeviceError:
        raise CLIError(device_ui.CLI_NOT_READY) from None
    result = dict(command=args.command)
    exports = []
    if args.command == 'render':
        clips = _cuts(args, info['duration'])
    else:
        from .preprocessing.preprocess import ModelPreparationError, preprocess_video
        if session:
            _bind_cli_models(cancel, session)
        target = 0 if args.merge_encoder == 'none' else getattr(args, 'target_clips', 0)
        options = {'target_clips': target} if target else {}
        if getattr(args, 'merge_threshold', None) is not None:
            options['merge_threshold'] = args.merge_threshold
        if args.merge_encoder != 'none' and not target and getattr(args, 'merge_continuity', False) is True:
            options['merge_continuity'] = True
        try:
            stats = preprocess_video(str(video), run_dir=str(root), strategy=device_ui.DEFAULT_STRATEGY,
                                     merge_encoder=args.merge_encoder, cancel_event=cancel, scene_only=True, **options)
        except InterruptedError:
            raise
        except Exception as exc:
            if device_ui.device_error(exc):
                raise CLIError(device_ui.CLI_NOT_READY) from None
            raise CLIError('预处理失败，请检查视频、质量筛选后是否有可用画面以及 FFmpeg 安装。') from None
        video = Path(stats['proxy'])
        merge = stats['merge']
        result.update(strategy=stats['strategy'], removed_seconds=stats['removed_total'],
                      segments=stats['n_segments'], merge_encoder=merge['encoder'],
                      merge_fallback=bool(merge.get('fallback')))
        if merge.get('disabled'):
            result['merge_disabled'] = True
        if merge.get('fallback'):
            stage = {'sidecar': '旁路抽帧', 'mobile': 'CPUBone-Nano 视觉特征提取',
                     'viclip': 'ViCLIP 精细合并', 'merge': '视觉聚类'}.get(merge.get('fallback_stage'), '视觉合并')
            result['merge_note'] = f'{stage}未完成，仅校正片长。' + getattr(cancel, 'model_issue', '')
        if target:
            # 仅返回固定的中文说明，不公开异常详情、路径或其他模型日志。
            result.update(target_clips=merge['target_clips'], target_note=merge['target_note'])
        if args.command == 'preprocess':
            info = _probe(video)
            if sidecar is not None:
                from .advanced.scene_ui import prepared_clips
                rows = prepared_clips(stats)
                cuts = [dict(start=c['start'], end=c['end']) for c in rows]
                # 原片探测取百分秒；净片的实际容器时长可能略短。
                cuts[-1]['end'] = min(cuts[-1]['end'], info['duration'])
                if cuts[-1]['end'] <= cuts[-1]['start']:
                    raise CLIError('净片尾段无效，未导出。')
                path = root / 'cuts.json'
                path.write_text(json.dumps(dict(timebase='cleaned', clips=cuts), allow_nan=False), encoding='utf-8')
                exports.append((path, sidecar))
            device_ui.add_report(result, cancel)
            _publish([(video, output), *exports])
            return dict(result, **info, edl=sidecar is not None)
        try:
            if session and mode == 'wemm':
                if not stats['n_segments']:
                    raise CLIError('预处理没有可分析的切片。')
                cancel.ensure_model('wemm')
                from .agent.model_devices import native_ai_issue
                if issue := native_ai_issue('wemm'):
                    raise CLIError(issue)
            clips, scenes = _select(stats, mode, root, cancel, settings)
        except ModelPreparationError as exc:
            raise CLIError(f'{exc} 不会自动转云。') from None
        except (CLIError, InterruptedError):
            raise
        except Exception as exc:
            if device_ui.device_error(exc):
                raise CLIError(device_ui.CLI_NOT_READY) from None
            raise CLIError('场景分析或剪点校验失败，请检查模型配置和视频内容。') from None
        if not clips:
            raise CLIError('没有入选的高光片段，未生成视频。')
        result.update(mode=mode, scenes=scenes)
    rendered = root / 'out.mp4'
    try:
        render_track(str(video), clips, str(rendered), cancel)
    except Exception as exc:
        if device_ui.device_error(exc):
            raise CLIError(device_ui.CLI_NOT_READY) from None
        raise CLIError('渲染失败，请检查区间内是否有可用画面和 FFmpeg 版本。') from None
    result.update(_probe(rendered), clips=len(clips))
    device_ui.add_report(result, cancel)
    _publish([(rendered, output)])
    return result


def _weights(args):
    from . import weight_manager
    if args.install:
        # 快查只看清单和文件大小，不能把同大小的损坏文件当成校验成功。
        verified = False

        def progress(fraction, _text):
            nonlocal verified
            verified = fraction == 1.

        try:
            message = weight_manager.install(args.model, progress, threading.Event())
        except weight_manager.WeightError:
            raise CLIError('权重安装失败，请检查网络、磁盘空间及已有文件。') from None
    status = weight_manager.status(args.model)
    if args.install and (not verified or '已就位' not in status):
        raise CLIError('权重安装未通过校验：' + message)
    return dict(command='weights', model=args.model, status=status)


def _run(args):
    if args.command == 'weights' or getattr(args, 'merge_encoder', None) == 'viclip':
        if os.environ.get('HIGHLIGHT_PORTABLE') == '1':
            raise CLIError('此便携版不含 WeMM 和 ViCLIP。')
        if args.command == 'weights':
            return _weights(args)
    if args.command == 'devices' or getattr(args, 'device', 'auto') not in ('auto', 'cpu'):
        from .agent import device_ui
        choices, kinds = device_ui.device_options(refresh=args.command == 'devices')
        if args.command == 'devices':
            return dict(command='devices', devices=[dict(label=label, key=key) for label, key in choices])
        if args.device not in kinds:
            raise CLIError(device_ui.CLI_NOT_READY)
    # Windows 的 UNC 路径仅做 stat 就可能触发网络登录，必须先于文件操作拒绝。
    for name in (args.video, getattr(args, 'edl', None), getattr(args, 'output', None), getattr(args, 'lora', None)):
        if name and ('://' in name or name.replace('\\', '/').startswith('//')):
            raise CLIError('仅接受本地文件路径。')
    video = Path(args.video).absolute()
    # 单独调用 _route 和输入不存在时仍做原有的离线预检。云端命令不授予下载权。
    local = ((args.command == 'preprocess' and args.merge_encoder != 'none')
             or (args.command == 'auto' and not args.allow_cloud))
    automatic = local and not any(os.getenv(k) == '1' for k in (
        'HIGHLIGHT_PORTABLE', 'HF_HUB_OFFLINE', 'HIGHLIGHT_OFFLINE'))
    route = (_route(args, defer_local=True) if automatic and args.command == 'auto' and video.is_file()
             else _route(args))
    with route as (mode, settings):
        if not video.is_file():
            raise CLIError('输入视频不存在或不是本地文件。')
        if args.command == 'probe':
            return dict(command='probe', **_probe(video))
        output = _destination(args.output, '.mp4')
        sidecar = None
        if args.command == 'preprocess' and args.edl is not None:
            sidecar = _destination(args.edl, '.json')
        info = _probe(video)
        from .agent.config import RUNS_DIR
        Path(RUNS_DIR).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='cli-', dir=RUNS_DIR) as tmp:
            return _process(args, video, info, output, sidecar, mode, Path(tmp).absolute(), settings,
                            session='cli-' + uuid.uuid4().hex if automatic else None)


def main(argv: list[str]) -> int:
    try:
        args = _parser().parse_args(argv)
        with _quiet():
            result = _run(args)
        _write(sys.stdout, json.dumps(dict(ok=True, **result), ensure_ascii=False, allow_nan=False) + '\n')
        return 0
    except SystemExit as exc:
        return int(exc.code or 0)
    except CLIError as exc:
        message = str(exc)
    except (KeyboardInterrupt, InterruptedError):
        message = '操作已取消。'
    except FileExistsError:
        message = '目标文件已存在，未覆盖。'
    except ImportError:
        message = '缺少运行依赖，请检查安装。'
    except Exception:
        message = '处理失败，请检查文件权限、磁盘空间和运行环境。'
    _write(sys.stderr, json.dumps(dict(ok=False, error=message), ensure_ascii=False) + '\n')
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
