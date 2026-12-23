"""诊断只通过测试进程环境开启，不加载模型、不访问网络。"""
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from highlight_agent.agent import memory, routes, tools, trace, wemm_runtime, wemm_windows_pool
from highlight_agent.preprocessing import motion
from highlight_agent.advanced.clip_assessment import AssessmentError
from highlight_agent.agent.core import HighlightAgent
from highlight_agent.advanced import pipeline_local
from highlight_agent.advanced.pipeline_motion import MotionAgent
from highlight_agent.advanced.pipeline_wemm import WeMMAgent


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop('HIGHLIGHT_DIAGNOSTICS', None)

    def test_default_events_still_flow_and_only_one_explicit_value_enables_writes(self):
        agent = HighlightAgent(run_id='daily', runs_dir=self.root)
        folder = Path(agent.run_dir)
        seen = []
        agent.trace.add_listener(seen.append)
        for flag in (None, '', 'true', '0', ' 1', '1', '0'):
            if flag is not None:
                os.environ['HIGHLIGHT_DIAGNOSTICS'] = flag
            with self.subTest(flag=flag):
                self.assertEqual(trace.diagnostics_enabled(), flag == '1')
                before = {p: p.read_bytes() for p in folder.rglob('*') if p.is_file()}
                event = agent.trace.emit(dict(type='progress', done=2, total=3, args='private-arg', message='private'))
                self.assertIs(event, seen[-1])
                self.assertEqual(event['message'], 'private')
                memory.save_params(folder, dict(target_clips=2, api_key='private', headers={'x': 'private'}))
                agent._dump_llm('answer', '问题', '正文', reasoning='private', model='test')
                if flag != '1':
                    self.assertEqual(before, {p: p.read_bytes() for p in folder.rglob('*') if p.is_file()})
                else:
                    self.assertFalse(before)
                    data = memory.load_run('daily', self.root)
                    self.assertEqual(data['params'], {'target_clips': 2})
                    row, = data['trace_lines']
                    self.assertEqual(json.loads(row)['done'], 2)
                    self.assertEqual((folder / 'llm/answer_prompt.md').read_text(encoding='utf8'), '问题')
                    self.assertNotIn('private', ''.join(p.read_text(encoding='utf8')
                                                       for p in folder.rglob('*') if p.is_file()))

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_sensitive_answer_or_prompt_not_persisted(self):
        agent = HighlightAgent(run_id='private', runs_dir=self.root)
        for text in ('Authorization: Bearer ***', '{"reasoning_content":"private"}', '<think>private</think>'):
            agent._dump_llm('question', text, '正文', model='test')
            agent._dump_llm('answer', '问题', text, model='test')
        agent._dump_llm('../unsafe', '问题', '正文', model='test')
        self.assertEqual(list(Path(agent.run_dir).iterdir()), [])
        response = NS(choices=[NS(message=NS(content=r'private\u002dmarker'))])
        with self.assertRaises(AssessmentError):
            tools.checked_reply(NS(api_key='private-marker'), response)

    def test_manual_export_and_motion_evidence_without_diagnostics(self):
        edl = [dict(start=0, end=2, description='保留我的备注')]
        out = self.root / 'requested.json'
        tools.export_edl(edl, out)
        self.assertEqual(json.loads(out.read_bytes()), edl)
        samples = [motion.Motion(0, 1, .5, 1, 0, 0, 0, 0, 10, 10)]
        for cls in (MotionAgent, WeMMAgent):
            agent = cls(run_id=cls.__name__, runs_dir=self.root)
            agent.ctx.update(motion_path=None, render_video='offline')
            with patch.object(motion, 'analyze', return_value=dict(samples=samples)):
                if cls is WeMMAgent:
                    list(agent._load_motion())
                else:
                    agent._load_extra_ctx()
            self.assertIs(agent.ctx['motion_samples'], samples)
            self.assertIsNone(agent.ctx['motion_path'])
            self.assertEqual(list(Path(agent.run_dir).iterdir()), [])

    def test_local_video_path_rejects_network_and_scheme_before_file_io(self):
        with patch.object(Path, 'is_file', side_effect=AssertionError('unexpected file access')):
            for invalid in ('https://example.invalid/video.mp4', 'file:///video.mp4',
                            '//host/share/video.mp4', r'\\host\share\video.mp4', 'x://video', 'C:video'):
                with self.subTest(path=invalid), self.assertRaises(ValueError):
                    pipeline_local._local(invalid)

    def test_local_scores_stay_in_memory_for_confirmation(self):
        source = self.root / 'input.mp4'
        source.touch()
        edl = [dict(start=0., end=1.)]

        def candidates(*args):
            yield from ()
            return [dict(idx=0, cuts=[0., 1.])], [b'image'], [], [], []

        for diagnostics in ('0', '1'):
            os.environ['HIGHLIGHT_DIAGNOSTICS'] = diagnostics
            agent = pipeline_local.LocalVisualAgent(pipeline_local.QWEN, runs_dir=self.root)
            with patch.object(agent, '_extract_candidates', candidates), patch.object(agent, '_score', return_value=[1.]), \
                    patch.object(pipeline_local.visual, 'edit', return_value=edl):
                events = list(agent.run(str(source)))
            self.assertEqual(events[-1]['type'], 'awaiting_confirmation')
            self.assertEqual(agent.ctx['edl'], edl)
            self.assertEqual(agent.ctx['scores'], [dict(idx=0)])
            files = {p.name for p in Path(agent.run_dir).iterdir()}
            expected = {'local_scores.json', 'trace.jsonl', 'params.json'} if diagnostics == '1' else set()
            self.assertEqual(files, expected)

    def test_transcription_chunks_are_temporary_and_segments_stay_in_memory(self):
        def extract(video, tmp, duration):
            chunk = Path(tmp) / 'chunk.mp3'
            chunk.touch()
            return [(str(chunk), 0)]

        rows = [dict(start=0, end=2, text='测试')]
        with patch.object(routes, 'extract_audio_chunks', extract), patch.object(routes, 'get_asr_model', return_value='asr'), \
                patch.object(tools, 'probe_video', return_value={'duration': 2}), patch.object(routes, 'asr_chunk', return_value=rows):
            self.assertEqual(routes.transcribe('offline', self.root)['segments'], rows)
            self.assertEqual(list(self.root.iterdir()), [])
            os.environ['HIGHLIGHT_DIAGNOSTICS'] = '1'
            self.assertEqual(routes.transcribe('offline', self.root)['segments'], rows)
            self.assertEqual({p.name for p in self.root.iterdir()}, {'transcript.txt', 'transcript_segments.json'})

    def test_cold_and_warm_metrics_without_raw_worker_output(self):
        data = dict(calls=3, text='private', gpu='private', token='private', pts=[0., 1.])
        cold = wemm_runtime.WeMMRuntime(self.root / 'cold')
        cold.run_dir.mkdir()
        cold.pid = 123
        slot = NS(pid=123, _lock=threading.Lock(), generation=1, prefetched=True,
                  _worker=cold._worker, info=data, _wemm_device=None)
        warm = wemm_windows_pool._Client(slot, self.root / 'warm', 0., 0., 0., {})
        cold._record_metrics(data)
        self.assertFalse(list(self.root.rglob('*.log')))
        self.assertEqual(warm.info['calls'], 3)
        os.environ['HIGHLIGHT_DIAGNOSTICS'] = '1'
        cold._record_metrics(data)
        warm._record(data)
        for path in (cold.run_dir, warm.run_dir):
            log, = path.glob('*.log')
            text = log.read_text(encoding='utf8')
            self.assertNotIn('private', text)
            self.assertEqual(json.loads(text)['calls'], 3)
