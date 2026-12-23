"""Per-download progress and receipts for the local model settings panel."""
from html import escape
import re

from .. import model_fetch, model_guide

_NETWORK_STAGES = ('等待网络', '正在重试', '已恢复下载')


def _problem(text, fallback='下载失败，请检查网络后重试'):
    if '证书' in text or 'TLS' in text:
        return '证书校验失败，请检查系统时间和网络'
    if '代理' in text:
        return '无法使用本机代理，请检查代理端口或关闭下载代理'
    if '下载源' in text:
        return '下载源设置有误，请检查 HIGHLIGHT_MODEL_SOURCE'
    status = re.search(r'HTTP ([45][0-9]{2})\b', text)
    if status:
        return f'下载服务器返回 HTTP {status[1]}，请稍后重试'
    if '超时' in text:
        return '网络超时'
    if '中断' in text or '断开' in text:
        return '网络连接中断'
    if '空间不足' in text:
        return '磁盘空间不足，请先清理空间'
    if '原版 vendor' in text:
        return '缺少 AI 组件，请先修复安装'
    if '未找到已校验' in text:
        return '安装失败，未找到模型文件'
    if any(s in text for s in ('校验失败', '不符', '损坏', '不完整')):
        return '文件校验失败，请先移走损坏的文件'
    if any(s in text for s in ('权限', '路径', '目录')):
        return '保存失败，请检查文件夹权限'
    return fallback


def _message(text):
    return f'<div class="weight-message">{escape(text)}</div>'


def _meter(name, stage, percent=None):
    value = '' if percent is None else f' value="{percent}"'
    number = '' if percent is None else f'<strong>{percent}%</strong>'
    return (f'<div class="weight-stage"><span>{name} · {escape(stage)}</span>{number}</div>'
            f'<progress aria-label="{name} 总进度" max="100"{value}></progress>')


def _notice(box, text):
    # Several messages can arrive before the browser’s first tick.
    messages = box.setdefault('messages', [])
    messages.append((messages[-1][0] + 1 if messages else 1, '本地模型 · ' + text))
    del messages[:-32]


class TransferProgress:
    def __init__(self, key, name, box, progress, guard):
        self.key = key
        self.name = name
        self.box = box
        self.progress = progress
        self.guard = guard
        self.verified = False
        self.downloading = False
        self.network_stage = None
        self.last_percent = 0

    def report(self, fraction, text):
        if self.progress is not None:
            self.progress(fraction, desc=escape(text))
        # Only model_fetch's post-publication check can declare success.
        self.verified = fraction == 1
        if self.verified:
            return
        stage = re.sub(r'\s*·\s*[\d.]+%$', '', text.removeprefix(self.name + ' · '))
        network = next((s for s in _NETWORK_STAGES if stage.startswith(s)), None)
        # Keep the recovery label if the next block beats the browser tick.
        if self.network_stage == '已恢复下载' and stage.startswith('下载 '):
            network = self.network_stage
            stage = network + stage.removeprefix('下载')
        if fraction is not None:
            self.last_percent = min(99, max(0, int(fraction * 100)))
        percent = self.last_percent if network or fraction is not None else None
        label = re.sub(r'\s+(?:[\w.-]+\.(?:json|py|bin|pth|onnx|safetensors|jinja)|SHA256SUMS)'
                       r'(?:\s*·.*)?$', '', stage)
        with self.guard:
            self.box['meter'] = _meter(self.name, label, percent)
            if network and network != self.network_stage:
                _notice(self.box, f'{self.name}：{stage}')
            self.network_stage = network
            if not self.downloading and stage.startswith('下载'):
                _notice(self.box, f'{self.name}：开始下载')
                self.downloading = True

    def install(self, event):
        try:
            return model_fetch.install(self.key, self.report, event)
        except TimeoutError:
            result = '下载超时，请检查网络后重试。'
        except (ConnectionError, InterruptedError):
            result = '下载中断，请检查网络后重试。'
        except Exception:
            result = '下载失败，请检查磁盘空间和目录权限。'
        self.verified = False
        return result

    def _receipt(self, result, event):
        if self.verified:
            stage = '下载完成' if self.downloading else '无需下载' if '无需下载' in result else '检查通过'
            self.box['meter'] = _meter(self.name, stage, 100)
            return result, ''
        self.box['meter'] = ''
        if event.is_set():
            result = '已取消下载。'
            return result, _message(result)
        if '已取消下载' in result:
            result = '下载中断，请检查网络后重试。'
        self.box['retry'] = self.key
        link = model_guide.official_link(self.key, '官网手动下载')
        note = (f'<div class="weight-error" role="alert">{escape(_problem(result))}。'
                f'{link}，放好文件后点「{model_guide.RETRY}」。</div>')
        return result, note

    def finish(self, result, event, statuses):
        with self.guard:
            result, note = self._receipt(result, event)
            failed = self.box.get('retry') == self.key
            message = result if result.startswith(self.name) else f'{self.name}：{result}'
            _notice(self.box, message + (' 手动下载：设置 → 通用 → 本地模型。' if failed else ''))
            self.box.update(statuses=statuses, result_key=self.key, result_note=note)
            selected = self.box['selected']
        return escape(statuses[selected]), note if selected == self.key else ''
