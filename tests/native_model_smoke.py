"""Opt-in native AI acceptance using only generated video and the installed package.

Run with a dedicated, disposable HIGHLIGHT_HOME. No user footage or cloud API.
The explicit --prepare flag additionally fetches several GB of dependencies and weights.
"""
import argparse
from importlib import metadata
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time


def run():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--prepare', action='store_true')
    args.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='cpu')
    args.add_argument('--model', choices=('viclip', 'wemm', 'both'), default='both')
    options = args.parse_args()
    if not __debug__ or not os.environ.get('HIGHLIGHT_HOME') or sys.platform not in ('win32', 'darwin'):
        raise SystemExit('Use a dedicated native test environment.')
    from highlight_agent.entrypoints import _prepare_data
    from highlight_agent.media_tools import media_path
    from highlight_agent.paths import wemm_python
    root = _prepare_data()
    assert root.resolve() == Path(os.environ['HIGHLIGHT_RUNTIME_ROOT']).resolve()
    assert not (root / '.env').exists() and not list(root.glob('*.hproj'))
    if options.prepare:
        from highlight_agent import bootstrap, weight_manager
        assert bootstrap.can_install_ai()
        print('Installed runtime:', bootstrap.install_ai(mode=options.device), flush=True)
        for key in ('viclip', 'wemm') if options.model == 'both' else (options.model,):
            weight_manager.install(key, lambda *_: None, threading.Event())
            print('Verified files:', key, flush=True)
    assert wemm_python().is_file()
    from highlight_agent.agent import acceleration as accel
    from highlight_agent.agent import viclip_runtime as vision
    from highlight_agent.agent.wemm_runtime import WeMMRuntime
    import numpy as np
    from PIL import Image
    device = options.device
    if device == 'cuda':
        device = next(x.key for x in accel.inventory(refresh=True) if x.kind == 'cuda')
    accel.select(device)
    print(sys.platform, metadata.version('highlight-agent'), options.device, flush=True)
    with media_path(root), tempfile.TemporaryDirectory(dir=root, prefix='smoke-') as tmp:
        sample = Path(tmp) / 'fixture.mp4'
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-f', 'lavfi', '-i',
                        'testsrc2=size=320x180:rate=24:duration=2', '-f', 'lavfi', '-i',
                        'sine=frequency=440:duration=2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        '-threads:v', '1', '-c:a', 'aac', str(sample)], check=True, timeout=60)
        if options.model != 'wemm':
            start = time.monotonic()
            vectors = vision.extract_centers(sample, [{'start': 0., 'end': 1.}, {'start': 1., 'end': 2.}],
                                             cancel_event=threading.Event())
            stats = vision.last_stats()
            assert vectors.shape == (2, 512) and np.isfinite(vectors).all()
            assert np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=.002)
            assert options.device == 'auto' or stats['device'].split(':')[0] == options.device
            print('ViCLIP', stats['device'], vectors.shape, 'elapsed', round(time.monotonic()-start, 2),
                  'peak_reserved', stats.get('peak_reserved'), flush=True)
        if options.model != 'viclip':
            start = time.monotonic()
            with WeMMRuntime(Path(tmp), threading.Event()) as client:
                ready = time.monotonic()
                assert options.device == 'auto' or client.info['device'].split(':')[0] == options.device
                print('WeMM ready', client.info['device'], client.info['dtype'], round(ready-start, 2), flush=True)
                text = client.ask('Describe this clip in a few words.', video=sample, start=0., end=1.8,
                                  audio=True, max_frames=4, max_new_tokens=16)
                assert text.strip() and client.last_stats['audio_tokens'] > 0 and client.last_stats['pts']
                timing = {k: client.last_stats.get(k) for k in ('audio_tokens', 'output_tokens', 'elapsed_s', 'peak_reserved_mib')}
                print('WeMM video_audio', json.dumps(timing), flush=True)
                panel = Image.new('RGB', (672, 544), 'red')
                panel.paste('blue', (0, 284, 672, 544))
                image = io.BytesIO()
                panel.save(image, format='PNG')
                margin = client.compare_pair(image.getvalue(), 'Which panel is red? A: top. B: bottom. Answer A or B.')
                assert math.isfinite(margin)
                print('WeMM pair: finite margin, elapsed', round(time.monotonic()-start, 2), flush=True)
            assert client.returncode is not None
    assert 'torch' not in sys.modules
    print('Native model smoke passed.', flush=True)


if __name__ == '__main__':
    run()
