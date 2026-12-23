"""Exercise real export/preprocessing dispatch. Only the Apple device and child processes are doubled."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from highlight_agent.media_tools import media_path
from highlight_agent.agent import (
    acceleration as accel,
    hardware_video as hw,
    native_runtime,
    tools,
    track_video,
)
from highlight_agent.preprocessing import preprocess


VT = accel.Device(accel._key('videotoolbox', 'Apple M5'), 'Apple M5', 'videotoolbox', 0)
FAILED = b'[h264 @ 0x123] Failed setup for format videotoolbox_vld: hwaccel initialisation returned error.\n'


class SoftwareControl(unittest.TestCase):
    def test_real_ffmpeg_cannot_pass_software_frames_as_hardware(self):
        # Verified offline FFmpeg only. Even on a Mac this test must never open a GPU.
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(media_path(root))
        source, output = (str(root / name) for name in ('原片.mp4', 'out.mp4'))
        subprocess.run(['ffmpeg', '-v', 'error', '-n', '-nostdin',
                        '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=24:duration=2',
                        '-f', 'lavfi', '-i', 'sine=frequency=440:duration=2',
                        '-c:v', 'libx264', '-threads:v', '1', '-c:a', 'aac', source],
                       check=True, timeout=30)
        cancel = threading.Event()
        accel.bind(cancel, 'cpu')
        with patch.object(accel, 'inventory', side_effect=AssertionError):
            track_video.render_track(source, [dict(start=0, end=.5), dict(start=1, end=1.5)], output, cancel)
            self.assertTrue(tools.probe_video(output)['has_audio'])
            self.assertEqual(tools.probe_video(output)['duration'], 1)
            self.assertIn('libx264', accel.report(cancel)['encode'])
        with patch.object(accel, 'apple_silicon', return_value=True), \
                patch.object(hw, '_VT_INPUT', ('-hwaccel', 'none')), \
                patch.object(hw, '_lease', return_value=nullcontext()), \
                patch.object(accel, 'inventory', return_value=(VT,)):
            cancel = threading.Event()
            accel.bind(cancel, 'auto')
            self.assertTrue(hw.can_decode(track_video.probe_streams(source, cancel)))
            with patch.object(hw, '_clean_attempt', wraps=hw._clean_attempt) as attempt:
                stats = preprocess.preprocess_video(source, str(root / 'run'), strategy='keyframe_cut',
                                                    use_black=False, use_freeze=False, use_blur=False,
                                                    use_motion=False, repeat_strength=0, merge_encoder='none',
                                                    cancel_event=cancel)
            self.assertEqual([c.args[-1] for c in attempt.call_args_list], [True, False])
            self.assertTrue(accel.report(cancel)['decode'].startswith('CPU'))
            self.assertTrue(tools.probe_video(stats['proxy'])['has_audio'])
            self.assertTrue(stats['audio_exported'])
            self.assertEqual(stats['clean_duration'], 2)


class VideoToolbox(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        self.root = Path(enter(tempfile.TemporaryDirectory())).resolve()
        self.video = str(self.root / 'source.mp4')
        Path(self.video).touch()
        self.out = self.root / 'out.mp4'
        self.stream = dict(codec_type='video', codec_name='h264', pix_fmt='yuv420p',
                           field_order='progressive', width=320, height=180, time_base='1/12000')
        self.streams = [self.stream, dict(codec_type='audio', sample_rate='48000')]
        self.calls, self.graphs = [], []
        self.failure = b''
        self.cancel = threading.Event()
        accel.bind(self.cancel, 'auto')
        enter(patch.object(sys, 'platform', 'darwin'))
        self.machine = enter(patch.object(platform, 'machine', return_value='arm64'))
        self.cards = enter(patch.object(accel, 'inventory', return_value=(VT,)))
        self.lease = enter(patch.object(native_runtime, 'acquire_mps', side_effect=self.acquire))
        self.launch = enter(patch.object(subprocess, 'Popen', side_effect=self.process))

    def acquire(self, root, parent, timeout):
        self.assertEqual(parent, os.getppid())
        self.fd = os.open(self.video, os.O_RDONLY)
        return self.fd

    def process(self, cmd, **options):
        proc = MagicMock(returncode=0)
        proc.__enter__.return_value = proc
        proc.poll.return_value = 0
        data, err = b'', b''
        if cmd[0] == 'ffprobe':
            if '-select_streams' in cmd and 'packet=' in ' '.join(cmd):
                options['stdout'].write(b'packet,0,0,500000\npacket,500000,500000,500000\n'
                                        b'stream,h264,0,1/1000000\n')
            else:
                data = json.dumps({'format': {'duration': '2'}, 'streams': self.streams}).encode()
        else:
            self.calls.append(cmd)
            if '-/filter_complex' in cmd:
                self.graphs.append(Path(cmd[cmd.index('-/filter_complex') + 1]).read_text('ascii'))
            if '-stats_enc_pre:v' in cmd:
                Path(cmd[cmd.index('-stats_enc_pre:v') + 1]).write_bytes(b'0 1/1000000\n500000 1/1000000\n')
            if self.failure and len(self.calls) == 1:
                proc.returncode = 1
                err = self.failure
                if options['stderr'] != subprocess.PIPE:
                    options['stderr'].write(err)
            if cmd[-1] != '-':
                Path(cmd[-1]).write_bytes(b'bad' if err else b'ok')
            if 'rawvideo' in cmd:
                Path(cmd[cmd.index('-f') + 2]).write_bytes(b'bad' if err else b'rgb')
        proc.communicate.return_value = (data, err)
        return proc

    def render(self):
        track_video.render_track(self.video, [{'start': .1, 'end': .6}, {'start': 1, 'end': 1.5}],
                                 str(self.out), self.cancel)

    def select(self, key):
        self.cancel = threading.Event()
        accel.bind(self.cancel, key)

    def assert_vt_input(self, cmd):
        before = cmd[:cmd.index('-i')]
        self.assertEqual(before[before.index('-hwaccel') + 1], 'videotoolbox')
        self.assertEqual(before[before.index('-hwaccel_output_format') + 1], 'videotoolbox_vld')
        self.assertIn('-xerror', before)
        self.assertIn('-max_pixels:v', before)

    def test_export_double_dispatch_verified_timing_and_no_overwrite(self):
        self.render()
        cmd, = self.calls
        self.assert_vt_input(cmd)
        self.assertIn('h264_videotoolbox', cmd)
        self.assertEqual(cmd[cmd.index('-allow_sw') + 1], '0')
        self.assertIn('hwdownload,format=nv12,format=yuv420p,', self.graphs[0])
        for token in ('-copyts', '1:1000000', '-n', '-stats_enc_pre:v', 'aac', '[a]'):
            self.assertIn(token, cmd)
        self.assertEqual(set(accel.report(self.cancel)), {'decode', 'encode'})
        self.assertIn('VideoToolbox', accel.report(self.cancel)['decode'])
        self.lease.assert_called_once()
        self.assertIn(self.fd, self.launch.call_args_list[1].kwargs['pass_fds'])
        with self.assertRaises(OSError):
            os.fstat(self.fd)
        with self.assertRaises(FileExistsError):
            self.render()
        self.assertEqual(self.out.read_bytes(), b'ok')
        self.assertEqual(len(self.calls), 1)

    def test_only_auto_retries_from_untouched_graph(self):
        self.failure = FAILED
        self.render()
        first, second = self.calls
        self.assert_vt_input(first)
        self.assertNotEqual(first[-1], second[-1])
        self.assertIn('libx264', second)
        self.assertIn('none', second)
        self.assertEqual(self.graphs[0].replace('hwdownload,format=nv12,format=yuv420p,', ''), self.graphs[1])
        self.assertEqual(self.out.read_bytes(), b'ok')
        self.assertTrue(accel.report(self.cancel)['decode'].startswith('CPU'))
        self.assertTrue(accel.report(self.cancel)['encode'].startswith('CPU'))

    def test_forced_card_cannot_retry(self):
        self.select(VT.key)
        self.failure = FAILED
        with self.assertRaises(accel.DeviceError):
            self.render()
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(self.out.exists())
        self.assertFalse(accel.report(self.cancel))

    def test_lock_validation_is_not_a_hardware_error(self):
        self.lease.side_effect = RuntimeError('unsafe lock')
        with self.assertRaises(RuntimeError):
            self.render()
        self.assertFalse(self.calls)
        self.assertFalse(self.out.exists())

    def test_cancel_waiting_for_card_cannot_retry(self):
        def stop(*args, **kw):
            self.cancel.set()
            raise TimeoutError

        self.lease.side_effect = stop
        with self.assertRaises(InterruptedError):
            self.render()
        self.assertFalse(self.calls)
        self.assertFalse(self.out.exists())

    def test_cancel_during_transcode_kills_before_unlock(self):
        proc = MagicMock()
        proc.__enter__.return_value = proc
        proc.poll.return_value = None

        def timeout(**kwargs):
            self.cancel.set()
            raise subprocess.TimeoutExpired('ffmpeg', .1)

        proc.communicate.side_effect = timeout
        proc.wait.side_effect = lambda: os.fstat(self.fd)
        self.launch.side_effect = lambda cmd, **kw: self.process(cmd, **kw) if cmd[0] == 'ffprobe' else proc
        with self.assertRaises(InterruptedError):
            self.cleaned()
        proc.kill.assert_called_once()
        proc.wait.assert_called_once()
        self.assertFalse(self.out.exists())
        self.assertFalse(accel.report(self.cancel))
        with self.assertRaises(OSError):
            os.fstat(self.fd)

    def test_auto_encoder_session_failure_restarts_software(self):
        self.failure = b'[h264_videotoolbox @ 0x1] Error: cannot create compression session: -12908'
        self.render()
        first, second = self.calls
        self.assertIn('h264_videotoolbox', first)
        self.assertIn('libx264', second)
        self.assertIn('none', second)
        self.assertTrue(accel.report(self.cancel)['encode'].startswith('CPU'))

    def test_input_disk_and_verification_errors_never_retried(self):
        for msg in (b'Invalid data found when processing input', b'No space left on device',
                    b'[aac @ 0x3] Error', b'[h264 @ 0x1] Invalid NAL unit size'):
            with self.subTest(msg=msg):
                self.calls.clear()
                self.failure = FAILED + msg
                with self.assertRaises(RuntimeError):
                    self.render()
                self.assertEqual(len(self.calls), 1)
                self.assertFalse(self.out.exists())
        self.calls.clear()
        self.failure = b''
        with patch.object(track_video, '_verify', side_effect=ValueError), self.assertRaises(RuntimeError):
            self.render()
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(accel.report(self.cancel))
        self.assertFalse(self.out.exists())

    def test_cpu_and_intel_do_not_enable_decode(self):
        self.select('cpu')
        self.render()
        self.cards.assert_not_called()
        self.lease.assert_not_called()
        self.assertIn('libx264', self.calls[0])
        self.out.unlink()
        self.machine.return_value = 'x86_64'
        self.select('auto')
        self.render()
        self.assertIn('h264_videotoolbox', self.calls[-1])
        self.assertIn('none', self.calls[-1])
        self.assertNotIn('hwdownload', ''.join(self.graphs))

    def test_unsupported_decode_never_claims_vt(self):
        for bad in (dict(codec_name='hevc'), dict(pix_fmt='yuv420p10le'), dict(field_order='tt'),
                    dict(side_data_list=[dict(rotation=90)]), dict(width=8000)):
            with self.subTest(bad=bad), patch.dict(self.stream, bad):
                self.render()
                self.out.unlink()
                self.assertIn('none', self.calls[-1])
                self.assertNotIn('hwdownload', self.graphs[-1])
                self.assertNotIn('VideoToolbox', accel.report(self.cancel).get('decode', ''))

    def cleaned(self):
        raw = str(self.root / 'samples.rgb')
        # Exercise the same device snapshot and _media_run call as preprocess_video.
        @preprocess._exclusive_run
        def prepare(video, run_dir, *, cancel_event):
            preprocess._render_cleaned(self.video, str(self.out), [(0, .4), (1, 1.6)], True, raw)

        prepare(self.video, self.root, cancel_event=self.cancel)
        self.assertEqual(Path(raw).read_bytes(), b'rgb')
        self.assertEqual(self.out.read_bytes(), b'ok')

    def test_cleaned_preserves_keyframe_encoder_and_sound(self):
        self.cleaned()
        cmd, = self.calls
        self.assert_vt_input(cmd)
        graph = cmd[cmd.index('-filter_complex') + 1]
        self.assertIn('hwdownload,format=nv12,format=yuv420p', graph)
        self.assertIn('format=rgb24[small]', graph)
        self.assertIn('atrim=start=1:end=1.6,asetpts=PTS-STARTPTS', graph)
        self.assertIn('libx264', cmd)
        self.assertIn('aac', cmd)
        self.assertIn('VideoToolbox', accel.report(self.cancel)['decode'])

    def test_cleaned_retry_discards_both_partial_outputs(self):
        self.failure = FAILED
        self.cleaned()
        first, second = self.calls
        self.assertNotEqual(first[-1], second[-1])
        self.assertNotEqual(first[first.index('-f') + 2], second[second.index('-f') + 2])
        self.assertIn('none', second)
        self.assertNotIn('hwdownload', second[second.index('-filter_complex') + 1])
        self.assertTrue(accel.report(self.cancel)['decode'].startswith('CPU'))

    def test_cancelled_before_probe(self):
        self.cancel.set()
        with self.assertRaises(InterruptedError):
            self.cleaned()
        self.launch.assert_not_called()

    def test_explicit_cleaned_failure_and_existing_outputs(self):
        self.select(VT.key)
        self.failure = FAILED
        with self.assertRaises(accel.DeviceError):
            self.cleaned()
        self.assertFalse(self.out.exists())
        self.assertFalse((self.root / 'samples.rgb').exists())
        self.assertFalse(accel.report(self.cancel))
        self.out.write_bytes(b'previous')
        with self.assertRaises(FileExistsError):
            self.cleaned()
        self.assertEqual(self.out.read_bytes(), b'previous')
        self.assertEqual(len(self.calls), 1)

    def test_unknown_graph_not_claimed_as_hardware(self):
        cmd = ['ffmpeg', '-y', '-hwaccel', 'none', '-i', self.video, '-filter_complex',
               '[0:v]trim=start=0:end=1[v]', '-map', '[v]', '-an', '-c:v', 'libx264',
               '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', str(self.out)]
        with patch.object(subprocess, 'run', return_value='original'):
            self.assertEqual(tools._run(cmd, cancel_event=self.cancel), 'original')
        self.lease.assert_not_called()
        self.assertFalse(accel.report(self.cancel))

    def test_unbound_and_audio_only_unchanged(self):
        cmd = ['ffmpeg', '-y', '-hwaccel', 'none', '-i', self.video, '-vn', '-ac', '1', str(self.out)]
        with patch.object(subprocess, 'run', return_value='original') as run:
            self.assertEqual(tools._run(cmd), 'original')
            self.assertEqual(tools._run(cmd, cancel_event=self.cancel), 'original')
            self.assertEqual(run.call_count, 2)
        self.cards.assert_not_called()
        self.lease.assert_not_called()
