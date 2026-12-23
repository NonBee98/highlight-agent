"""Temporary recovery: no browser-supplied file names, roots or media paths."""
import copy
import hashlib
import json
import re
import secrets
import threading
import time
from contextlib import suppress

from .agent import project_store
from .agent.project_state import pack
from .timeline_state import _active, _cur_task, _local_stamp
from .workspace_store import TTL, Tree


def slot_name(secret):
    if type(secret) is not str or not re.fullmatch('[0-9a-f]{64}', secret):
        raise ValueError
    return 'draft-' + hashlib.sha256(secret.encode('ascii')).hexdigest()[:32]


def _media_stamp(sources):
    result = {key: (path, _local_stamp(path)) for key, path in sources.items()}
    if any(not stamp for _, stamp in result.values()):
        raise ValueError('项目素材已失效。')
    return result


def content_stamp(document):
    # Playing, selecting and switching existing tracks are not unsaved edits.
    tasks = []
    for task in document['tasks']:
        values = {key: value for key, value in task.items() if key != 'active_track'}
        if 'timelines' in values:
            # 切轨只调换顶层和停放区的位置。按轨号比较，仍保留各轨剪点、时基和概述变化。
            keys = ('duration', 'fps', 'kept_pts', 'scene_timing', 'global_description')
            current = {key: values.pop(key) for key in keys if key in values}
            values['timelines'] = {**values['timelines'], task['active_track']: current}
            values.pop('media_kind')  # 多轨的 source / clean 已由是否有 scene_timing 唯一确定。
        values['tracks'] = [{k: v for k, v in row.items() if k not in ('sel', 'selSet')}
                            for row in task['tracks']]
        tasks.append(values)
    # pack() has validated and encoded both stacks, including inactive and
    # removed tracks. Ignore per-track clocks and empty entries born on focus.
    history = {key: (entry['undo'], entry['redo']) for key, entry in document['view']['mem'].items()
               if entry['undo'] or entry['redo']}
    return hashlib.sha256(json.dumps([tasks, history], sort_keys=True, ensure_ascii=False).encode()).digest()


class Draft:
    def __init__(self, home, name):
        self.tree = Tree(home, name)
        self.lock = threading.RLock()
        self.watermark = 0
        self.baseline = None
        self.cached = None
        self.ticket = None
        self.expires = 0
        if self.tree.acquire():
            try:
                filename, stamp = self.tree.latest()
                if not filename:
                    self.tree.release(remove=True)
                else:
                    self.expires = stamp + TTL
                    self.ticket = secrets.token_hex(24)
            except Exception:
                self.tree.release()
                raise

    def offer(self):
        if self.ticket:
            return dict(ticket=self.ticket, expires=int(self.expires), saved=int(self.expires - TTL))

    def valid(self, ticket):
        return bool(self.ticket and ticket == self.ticket and time.time() < self.expires)

    def load(self, ticket):
        with self.lock:
            if not self.valid(ticket):
                raise ValueError('暂存已过期或失效。')
            name, stamp = self.tree.latest()
            if not name or stamp + TTL != self.expires:
                raise ValueError('暂存已过期或失效。')
            return project_store.load_project(self.tree.path, name)

    def commit(self, ticket, seq):
        # Called only at the existing commit point. No disk work under the job lock.
        if not self.valid(ticket):
            raise ValueError('暂存已过期或失效。')
        self.ticket = None
        self.watermark = max(seq, self.watermark)

    def clear(self, seq, *, ticket=None, baseline=None):
        with self.lock:
            if self.ticket != ticket or seq <= self.watermark:
                return False
            if self.tree.stream is not None:
                self.tree.trim(None)  # Revoke before removing possibly locked media.
            self.watermark = seq
            self.baseline = baseline
            self.ticket = None
            self.cached = None
            self.expires = 0
            self.tree.release(remove=True)
            return True

    def snapshot(self, ui, live, command):
        if (set(command) != {'n', 'edl', 'kf', 'view'} or type(command['n']) is not int
                or not 0 < command['n'] < 2**53):
            raise ValueError
        with self.lock:
            if self.ticket or command['n'] <= self.watermark:
                return False
            with ui._job_lock:
                task = _cur_task(live)
                if not task or live.get('_source', {}).get('expired'):
                    return False
                view = command['view']
                if type(view) is not dict:
                    raise ValueError
                # 复制的轨道可以有完全相同的剪点；旧视图只需等待新轨挂载后再试。
                if (view.get('task_id') != task['id'] or view.get('track_id') != task['active_track']
                        or _active(task)['clips'] != command['edl'] or (task.get('kept_pts') or []) != command['kf']
                        or live['active_task'] != task['id']):
                    return False
                state = copy.deepcopy(live)
            document, sources = pack(state, command['view'])
            if self.baseline and self.baseline == content_stamp(document):
                return self.clear(command['n'], baseline=self.baseline)
            stamps = _media_stamp(sources)
            if self.tree.stream is None:
                self.tree.acquire(create=True)
            previous, _ = self.tree.latest()
            name = 'snapshot-' + str(time.time_ns()) + '.hproj'
            if previous and self.cached == stamps:
                # Rewriting annotations or history must not copy/hash a large video again.
                saved = project_store.save_revision(self.tree.path, previous, name, document)
            else:
                saved = project_store.save_project(self.tree.path, name, document, sources)
            if saved != name:
                raise ValueError
            self.cached = stamps
            self.watermark = command['n']
            self.expires = int(name[9:-6]) / 10**9 + TTL
            with suppress(OSError, ValueError):
                self.tree.trim(saved)
            return True

    def expire(self):
        if self.expires and time.time() >= self.expires and self.lock.acquire(blocking=False):
            try:
                if self.expires and time.time() >= self.expires:
                    self.clear(self.watermark + 1, ticket=self.ticket)
            finally:
                self.lock.release()

    def close(self):
        with self.lock:
            self.tree.release(remove=not self.expires)
