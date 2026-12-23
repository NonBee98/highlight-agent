"""净片上的视觉合并、片长校正与降级回执。模型依赖只在需要时导入。"""
import os
import time

from ..agent import acceleration as accel
from .preprocess_media import MERGE_THRESHOLDS, _RAW_FRAME_BYTES, _check_cancel


class ModelPreparationError(RuntimeError):
    """仅传递安装器可公开的提示，不包含底层请求、文件路径或异常原文。"""


def _prepare_model(cancel_event, key):
    # 只有发起作业的入口能授予下载权限；普通调用和预读始终只用本地文件。
    _check_cancel(cancel_event)
    ensure = getattr(cancel_event, 'ensure_model', None)
    if ensure is not None:
        ensure(key)
        _check_cancel(cancel_event)


def _continuity_options(enabled, encoder, target, threshold):
    # 只有显式启用的阈值合并才传新参数；其余调用保留原接口和统计字段。
    if enabled is True and encoder != "none" and target == 0 and 0 < threshold < 1:
        return {"merge_continuity": True}
    return {}


def _partition(clips, features, minimum, maximum, seams, *,
               merge_threshold=None, centers=None, candidate_centers=None,
               merge_continuity=False):
    from .shot_merge import partition

    options = {} if centers is None else {"centers": centers}
    if candidate_centers is not None:
        options["candidate_centers"] = candidate_centers
    if merge_threshold is None:
        merge_threshold = MERGE_THRESHOLDS["viclip" if options else "mobilenet"]
    if merge_continuity is True:
        options["merge_continuity"] = True
    result = partition([dict(c) for c in clips], features, minimum, maximum,
                       seams=seams, threshold=merge_threshold, **options)
    return _checked_partition(clips, result)


def _checked_partition(clips, result, seams=()):
    # 聚类只许动剪点。拒绝净片上的空洞、重叠和首尾丢失。
    pos = 0.0
    for i, clip in enumerate(result, 1):
        if clip["idx"] != i or clip["start"] != pos or not clip["end"] > pos:
            raise ValueError("合并后的净片时间轴不连续")
        pos = clip["end"]
    if not result or pos != clips[-1]["end"]:
        raise ValueError("合并改变了净片总时长")
    if seams and not set(seams).issubset({0.0, *(c["end"] for c in result)}):
        raise ValueError("目标合并跨越了剔除接缝")
    return result


def _needs_visual_merge(clips, seams, maximum, target_clips, features=None, *, minimum=0):
    """目标模式不设余弦门槛；没有可合并的相邻对时也不必加载模型。"""
    if len(clips) <= max(1, target_clips):
        return False
    joins = set(seams)
    upper = max(1, round(maximum * 1000)) if maximum > 0 else 0
    if not target_clips:
        from .shot_merge import _VISUAL_SPAN_MS
        # 短段必须校正时，partition 还要用首尾特征判定向哪一侧合并。
        if any(round(c['end'] - c['start'], 9) < minimum for c in clips):
            return True
        upper = min(upper or _VISUAL_SPAN_MS, _VISUAL_SPAN_MS)
    for i in range(1, len(clips)):
        if clips[i]["start"] in joins:
            continue
        if upper and round(clips[i]["end"] * 1000) - round(clips[i - 1]["start"] * 1000) > upper:
            continue
        if features is None or (features[i - 1] is not None and features[i] is not None):
            return True
    return False


def _repair_target_lengths(clips, minimum, maximum, seams):
    # 原 partition 把保留接缝当作偏好。目标模式即使遇到孤立短段也不能跨缝。
    from .shot_merge import partition

    joins = set(seams)
    result = []
    start = 0
    for i, clip in enumerate(clips, 1):
        if i == len(clips) or clip["end"] in joins:
            for row in partition(clips[start:i], None, minimum, maximum):
                result.append(dict(row, idx=len(result) + 1))
            start = i
    return _checked_partition(clips, result, seams)


class VisualMerge:
    """一次合并的状态。失败阶段取决于实际执行到的模型，而非请求的编码器。"""

    def __init__(self, cleaned_path, seams, minimum, maximum, *, merge_threshold,
                 merge_encoder, target_clips, report, cancel_event, merge_continuity=False):
        self.path = cleaned_path
        self.seams = seams
        self.minimum = minimum
        self.maximum = maximum
        self.threshold = MERGE_THRESHOLDS[merge_encoder] if merge_threshold is None else merge_threshold
        self.requested = merge_encoder
        self.target = target_clips
        self.continuity = _continuity_options(merge_continuity, merge_encoder, target_clips, self.threshold)
        self.report = report
        self.cancel_event = cancel_event
        self.reporting = False
        self.encoder = None
        self.stage = 'sidecar'
        self.fallback = ''

    def _notify(self, frac, desc):
        # 报告进度时抛出的异常不能按模型问题降级。
        self.reporting = True
        self.report(frac, desc)
        self.reporting = False

    def features(self, clips, raw_path, check_pairs):
        try:
            size = os.path.getsize(raw_path) if os.path.isfile(raw_path) else 0
            if not size or size % _RAW_FRAME_BYTES:
                raise ValueError("旁路无完整样帧")
            self.stage = 'mobile'
            from .shot_features import extract
            _prepare_model(self.cancel_event, 'mobile')
            self._notify(.90, "正在用 CPUBone-Nano 分析相邻切片的画面")
            features = extract(raw_path, [dict(c) for c in clips])
            if len(features) != len(clips) or sum(f is not None for f in features) < 2:
                raise ValueError("可供比较的片段特征不足")
            if self.target and not check_pairs(clips, self.seams, self.maximum, self.target, features):
                raise ValueError("可合并的相邻片段缺少视觉特征")
            if self.cancel_event is not None:
                accel.note(self.cancel_event, "mobile", accel.Device("cpu", "CPU", "cpu", -1))
            return features
        except Exception as exc:
            if self.reporting or isinstance(exc, (InterruptedError, accel.DeviceError)):
                raise
            if self.stage == 'sidecar':
                self.fallback = "旁路抽帧失败，未取得足够的画面来比较切片。"
            elif isinstance(exc, ModelPreparationError):
                self.fallback = str(exc) if str(exc).startswith('CPUBone-Nano') else f"CPUBone-Nano 准备失败：{exc}"
            elif isinstance(exc, FileNotFoundError):
                self.fallback = "未找到 CPUBone-Nano 模型文件，请在「设置 → 通用 → 本地模型」检查。"
            else:
                self.fallback = "CPUBone-Nano 无法比较这些画面。请检查模型文件和切片长度。"
            return None

    def _centers(self, clips, indices):
        _check_cancel(self.cancel_event)
        self.stage = 'viclip'
        from ..agent.viclip_runtime import extract_centers
        _prepare_model(self.cancel_event, 'viclip')
        self._notify(.93, "正在用 ViCLIP 仔细比较相似的切片")
        # 仍交给解码器全部原始窗口，不能因某段不参与视觉比较而漏检空段。
        subset = {} if len(indices) == len(clips) else {"indices": indices}
        centers = extract_centers(self.path, [dict(c) for c in clips],
                                  cancel_event=self.cancel_event, **subset)
        _check_cancel(self.cancel_event)
        if centers is None:
            raise ValueError("ViCLIP 未返回中心特征")
        self.encoder = "viclip"
        self.stage = 'merge'
        return centers

    def _visual_partition(self, clips, features):
        self.stage = 'merge'
        if self.requested == "mobilenet":
            self._notify(.92, "正在用 CPUBone-Nano 合并相似的切片")
            self.encoder = "mobilenet"
        use_centers = self.requested == "viclip"
        if self.target:
            from .target_merge import merge_to_target
            centers = self._centers(clips, range(len(clips))) if use_centers else None
            final = merge_to_target([dict(c) for c in clips], features, self.minimum, self.maximum,
                                    seams=self.seams, target_clips=self.target, centers=centers)
            return _checked_partition(clips, final, self.seams)

        def load_centers(indices):
            return self._centers(clips, indices)

        return _partition(clips, features, self.minimum, self.maximum, self.seams,
                          merge_threshold=self.threshold,
                          candidate_centers=load_centers if use_centers else None, **self.continuity)

    def apply(self, clips, features, native_issue):
        _check_cancel(self.cancel_event)
        final = clips
        if features is not None:
            try:
                final = self._visual_partition(clips, features)
            except Exception as exc:
                if self.reporting or isinstance(exc, (InterruptedError, accel.DeviceError)):
                    raise
                if self.stage == 'viclip':
                    issue = str(exc) if isinstance(exc, ModelPreparationError) else native_issue('viclip')
                    self.fallback = (issue if issue and issue.startswith('ViCLIP')
                                     else f"ViCLIP 比较画面失败：{issue or type(exc).__name__}")
                else:
                    self.fallback = "未能按画面相似度合并切片。"
        _check_cancel(self.cancel_event)
        if self.fallback:
            self.encoder = None
        if self.target and (self.fallback or features is None):
            return _repair_target_lengths(clips, self.minimum, self.maximum, self.seams)
        if self.fallback:
            return _partition(clips, [None] * len(clips), self.minimum, self.maximum, self.seams,
                              merge_threshold=self.threshold)
        return final

    def _target_reason(self, clips, final, features):
        if self.fallback:
            return {
                'sidecar': "旁路抽帧失败，仅校正片长",
                'mobile': "CPUBone-Nano 未能比较画面，仅校正片长",
                'viclip': "ViCLIP 未能比较画面，仅校正片长",
            }.get(self.stage, "未按画面合并，仅校正片长")
        if len(clips) < self.target:
            return "初切片数不足，不为凑数拆分切片"
        if len(final) < self.target:
            return "最短片长校正后切片数不足"
        if len(self.seams) + 1 > self.target:
            return "中间有画面被去掉，接缝两侧不能合并"
        if self.maximum > 0 and (features is None or all(f is not None for f in features)):
            return "受最长片长限制，无法继续合并"
        return "没有既能比较画面、又符合时长要求的相邻切片可继续合并"

    def result(self, clips, final, features, transcode_s, started):
        disabled = self.requested == "none"
        merge = {
            "before": len(clips),
            "after": len(final),
            "target_clips": self.target,
            "target_note": "",
            "visual": self.encoder is not None,
            "encoder": self.encoder,
            "prefilter": "cpubone_nano" if not disabled and features is not None else None,
            "transcode_ms": round(transcode_s * 1000, 2),
            "elapsed_ms": 0.0 if disabled else round((time.perf_counter() - started) * 1000, 2),
        }
        if disabled:
            merge["disabled"] = True
            return clips, final, merge, ""
        notes = []
        if self.fallback:
            merge["fallback"] = self.fallback
            merge["fallback_stage"] = self.stage
            notes.append(f"未按画面合并，仅校正片长：{self.fallback}")
        if self.target and (self.fallback or len(final) != self.target):
            reason = self._target_reason(clips, final, features)
            merge["target_note"] = f"目标 {self.target} 段，实际 {len(final)} 段：{reason}"
            notes.append(merge["target_note"])
        lengths = [round(c["end"] - c["start"], 9) for c in final]
        if min(lengths) < self.minimum:
            notes.append(f"最短片段只有 {min(lengths):g} 秒，不足 {self.minimum:g} 秒，已保留这段画面")
        if self.maximum > 0 and max(lengths) > self.maximum:
            notes.append(f"最长片段 {max(lengths):g} 秒超过 {self.maximum:g} 秒，优先满足最短片长")
        return clips, final, merge, "；".join(notes)