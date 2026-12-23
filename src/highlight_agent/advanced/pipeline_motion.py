"""路线 E：运动增强 Agent（客观运镜数据 + 结构化镜头标签）。

在路线 D 的叙事管线上叠加两个外部脚本的整合（均通过 core.py 的
复用钩子实现，基类行为不变）：

- preprocessing/motion.py：逐段客观运镜证据注入角色1.5 叙事分析与角色2 精评，
  精评/编导抽帧的中间帧替换为运动峰值帧（看到动作顶点而非均匀盲点）。
- advanced/shot_tags.py：角色1 除客观描述外输出三层受控词表标签，清洗后
  随证据行注入叙事分析与场景化精评。

运动采样来源优先级：预处理「运动分析切」落盘的 motion.json
（已是 cleaned 时间轴）→ 现场对当前渲染视频分析。分析失败静默降级
为纯视觉（与路线 D 行为一致），不阻断主流程。
"""
import json
import os

from ..preprocessing import motion as M
from . import shot_tags as ST
from ..agent.core import HighlightAgent
from ..agent.trace import diagnostics_enabled


class MotionAgent(HighlightAgent):
    """运动 + 标签增强的高光 Agent。用法与 HighlightAgent 完全一致。"""

    DIRECTOR_MAX_TOKENS = 8000

    # ---------- 阶段 0：运动采样 ----------

    def _load_extra_ctx(self):
        c = self.ctx
        c["motion_samples"] = []
        c["seg_tags"] = {}
        c["_speech_role_candidates"] = set()
        c["_ev_cache"] = {}
        mp = c.get("motion_path")
        try:
            if mp and os.path.exists(mp):
                with open(mp, encoding="utf-8") as f:
                    rows = json.load(f)
                c["motion_samples"] = [M.Motion(**r) for r in rows]
                print(f"[motion-agent] 载入预处理运动采样 {len(rows)} 条",
                      flush=True)
            else:
                result = M.analyze(c["render_video"])
                c["motion_samples"] = result["samples"]
                if diagnostics_enabled():
                    out = os.path.join(self.run_dir, "motion.json")
                    with open(out, "w", encoding="utf-8") as f:
                        json.dump([m.to_dict() for m in result["samples"]], f)
                    c["motion_path"] = out
                print("[motion-agent] 现场运动分析完成", flush=True)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as e:
            print(f"[motion-agent] 运动分析降级（纯视觉继续）：{type(e).__name__}",
                  flush=True)
            c["motion_samples"] = []

    def _evidence(self, seg):
        """分段运镜证据（带缓存；无运动数据返回 None）。"""
        idx = seg["idx"]
        cache = self.ctx["_ev_cache"]
        if idx not in cache:
            samples = self.ctx.get("motion_samples") or []
            cache[idx] = M.seg_evidence(samples, seg["start"], seg["end"]) \
                if samples else None
        return cache[idx]

    # ---------- 钩子：抽帧 / prompt / 证据行 ----------

    def _frame_times(self, seg, n):
        """离峰值最近的采样帧替换为运动峰值帧（其余保持均匀），
        替换后必须仍严格递增且间隔 ≥0.15s，否则退回均匀。"""
        times = super()._frame_times(seg, n)
        ev = self._evidence(seg)
        if not ev or "peak_t" not in ev or n < 2:
            return times
        peak = min(max(ev["peak_t"], seg["start"] + 0.02),
                   seg["end"] - 0.02)
        j = min(range(n), key=lambda i: abs(times[i] - peak))
        candidate = list(times)
        candidate[j] = peak
        if any(candidate[i + 1] - candidate[i] < 0.15
               for i in range(n - 1)):
            return times
        return candidate

    def _director_prompt(self, batch, listing):
        base = super()._director_prompt(batch, listing)
        return (base + "\n\n" + ST.PROMPT_SNIPPET + "\n"
                '输出格式改为：{"segments": [{"idx": <分段编号>, '
                '"desc": "<客观描述>", "tags": {<上述字段>}}]}')

    def _director_extra(self, item, idx):
        clean, issues = ST.clean_tags(item.get("tags"))
        clean.pop("speech_role", None)
        if clean:
            self.ctx["seg_tags"][idx] = clean
        if issues:
            print(f"[motion-agent] 分段#{idx} 标签字段被丢弃：{issues}",
                  flush=True)

    def _seg_context_line(self, s, speech=""):
        line = super()._seg_context_line(s, speech)
        idx = s["idx"]
        tag_data = self.ctx["seg_tags"].get(idx)
        if tag_data and tag_data.get("scene_type") == "人物":
            candidates = self.ctx.setdefault("_speech_role_candidates", set())
            if speech:
                candidates.add(idx)
                tag_data.pop("speech_role", None)
            else:
                candidates.discard(idx)
                tag_data["speech_role"] = "无发言"
        ev_text = M.evidence_text(self._evidence(s))
        if ev_text:
            line += f" ｜ {ev_text}（客观测量）"
        tags = ST.tags_summary(self.ctx["seg_tags"].get(idx, {}))
        if tags:
            line += f" ｜ 标签：{tags}"
        return line

    def _narrative_prompt_suffix(self):
        candidates = self.ctx.get("_speech_role_candidates") or set()
        if not candidates:
            return ""
        return ("\n\n仅对标签场景=人物且附发言的分段，在顶层增加 "
                "speech_roles 映射，键为分段 idx，值只能为关键信息、情绪表达或过渡；"
                "无发言或其他场景不填。不要根据画面猜测台词，发言作用不是入选配额。"
                "保留原有 arc、picks、reason 输出。")

    def _narrative_extra(self, data):
        roles = data.get("speech_roles") if isinstance(data, dict) else None
        if not isinstance(roles, dict):
            return
        candidates = self.ctx.get("_speech_role_candidates") or set()
        for raw_idx, role in roles.items():
            try:
                idx = int(raw_idx)
                tags = self.ctx["seg_tags"].get(idx)
                if idx not in candidates or not tags \
                        or tags.get("scene_type") != "人物":
                    continue
                canonical = ST.canonical_tag(
                    "speech_role", role, "关键信息 情绪表达 过渡 无发言")
                if canonical != "无发言":
                    tags["speech_role"] = canonical
            except (KeyError, TypeError, ValueError):
                continue

    # ---------- 标签挂到最终镜头（build82：片段信息表数据源） ----------

    def _attach_tags(self, edl, reviews):
        """按正长度交集匹配成员，段内精剪后仍保留首末段标签和编号。"""
        for clip in edl or []:
            members = sorted((r for r in reviews
                              if r["start"] < clip["end"] and r["end"] > clip["start"]),
                             key=lambda r: r["idx"])
            if not members:
                continue
            clip["seg_ids"] = [r["idx"] for r in members]
            merged = {}
            for r in members:          # 首段优先，后续段只补缺字段
                for k, v in (self.ctx["seg_tags"].get(r["idx"]) or {}).items():
                    merged.setdefault(k, v)
            first, _ = ST.clean_tags(
                self.ctx["seg_tags"].get(members[0]["idx"]) or {})
            if first.get("scene_type"):
                merged["scene_type"] = first["scene_type"]
            else:
                merged.pop("scene_type", None)
            clean, _ = ST.clean_tags(merged)
            if clean:
                clip["tags"] = clean
            else:
                clip.pop("tags", None)
        return edl

    def _segments_to_edl(self, arr, segs, reviews):
        return self._attach_tags(
            super()._segments_to_edl(arr, segs, reviews), reviews)

    def _review_prompt(self, seg, n_frames):
        base = super()._review_prompt(seg, n_frames)
        extras = []
        ev_text = M.evidence_text(self._evidence(seg))
        if ev_text:
            extras.append(f"该分段的客观运镜测量：{ev_text}。")
        clean, _ = ST.clean_tags(self.ctx["seg_tags"].get(seg["idx"], {}))
        tags = ST.tags_summary(clean)
        if tags:
            extras.append(f"素材整理标签：{tags}。")
        scene = clean.get("scene_type", "通用")
        criteria = {
            "运动": "动作类型明确、动感线索清楚且动作可见更重要。",
            "美食": "食物突出、细节清楚更重要。",
            "人物": "可见行为和 ASR 发言作用更重要，不因静止扣分。",
            "风景": "空间层次与视觉中心更重要。",
            "活动": "现场活动与可见观众参与更重要。",
            "产品": "产品突出、细节可见更重要，持握和调整以可见为准。",
            "通用": "主体行为与主体突出度更重要。",
        }
        extras.append(f"观察提示（仅供参考）：{criteria[scene]}")
        return (base + "\n\n补充证据：\n" + "\n".join(extras)
                + "\n运镜峰值不等于主体动作高光，标签不决定选片。注意区别有信息的"
                  "运动和找主体、抖动、对焦；局部无效时标明可裁的头尾。")
