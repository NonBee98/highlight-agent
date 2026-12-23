"""Temporary recovery: no browser-supplied file names, roots or media paths."""
import copy
import hashlib
import json
import os
import re
import secrets
import threading
from contextlib import suppress
from dataclasses import dataclass, field

from .agent import project_store
from .agent.project_state import pack, unpack
from .frontend.timeline_state import _active, _cur_task
from .workspace_store import Tree


def slot_name(secret):
    if type(secret) is not str or not re.fullmatch('[0-9a-f]{64}', secret):
        raise ValueError
    return 'draft-' + hashlib.sha256(secret.encode('ascii')).hexdigest()[:32]


def _change_time(fd, info):
    if os.name != 'nt':
        return info.st_ctime_ns
    # On Windows st_ctime is creation time, not ChangeTime. A rewrite can
    # preserve the name, file ID, length and even the last-write timestamp.
    import ctypes
    import msvcrt
    basic = (ctypes.c_int64 * 5)()  # FILE_BASIC_INFO: four file times + attributes/padding
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(fd))
    if not ctypes.windll.kernel32.GetFileInformationByHandleEx(
            handle, 0, ctypes.byref(basic), ctypes.sizeof(basic)):
        raise ctypes.WinError()
    return basic[3]


def _media_stamp(sources):
    # Open with the same local-only, no-link checks as the project store. These
    # metadata keys only cache verified digests; they never enter the project.
    seen = {}
    for path in set(sources.values()):
        with project_store._source(path) as (stream, size, _):
            fd = stream.fileno()
            info = os.fstat(fd)
            seen[path] = (path, info.st_dev, info.st_ino, size, info.st_mtime_ns, _change_time(fd, info))
    return {key: seen[path] for key, path in sources.items()}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).digest()


_TIMELINE_KEYS = ('duration', 'fps', 'kept_pts', 'scene_timing', 'global_description')


def _timelines(task):
    current = {key: task[key] for key in _TIMELINE_KEYS if key in task}
    parked = task.get('timelines')
    if parked:
        return {**parked, task['active_track']: current}
    # Older projects implicitly share the active timeline, including the source row.
    return {row['id']: current for row in task['tracks']}


def _document_stamp(document):
    tasks = []
    for task in document['tasks']:
        values = {key: value for key, value in task.items() if key != 'active_track'}
        if task.get('media_kind') in ('source', 'clean'):
            for key in ('media_kind', *_TIMELINE_KEYS):
                values.pop(key, None)
            # Do not expand a large shared keyframe list once per track.
            timelines = _timelines(task)
            if task.get('timelines'):
                values['timelines'] = {owner: _digest(row).hex() for owner, row in timelines.items()}
            else:
                shared = _digest(timelines[task['active_track']]).hex()
                values['timelines'] = dict.fromkeys(timelines, shared)
        values['tracks'] = [{k: v for k, v in row.items() if k not in ('sel', 'selSet')}
                            for row in task['tracks']]
        tasks.append(values)
    history = {key: (entry['undo'], entry['redo']) for key, entry in document['view']['mem'].items()
               if entry['undo'] or entry['redo']}
    return _digest([tasks, history])


def _media_slots(document, hashes):
    # pack() uses the task ID for the active video; a focus change renames both
    # it and the original. Recut revisions already have stable task/track/token keys.
    slots = {key: value for key, value in hashes.items() if key.startswith('recut_')}
    for task in document['tasks']:
        if task['media_kind'] == 'empty':
            continue
        tid = task['id']
        current = hashes[tid]
        original = hashes['original_' + tid] if task['media_kind'] in ('clean', 'proxy') else current
        slots['original_' + tid] = original
        for owner, timeline in _timelines(task).items():
            key = f'track_{tid}_{owner}'
            if owner == task['active_track'] or not task.get('timelines'):
                slots[key] = current
            else:
                slots[key] = hashes[key] if 'scene_timing' in timeline else original
    return _digest(slots)


@dataclass(frozen=True)
class _Baseline:
    document: bytes
    media: bytes
    verified: dict = field(compare=False, repr=False)


def _bound_stamp(document, sources, stamps, doc_digest, known):
    verified = {}
    for path_id in set(stamps.values()):
        digest = known.get(path_id)
        if digest is None:
            with project_store._source(path_id[0]) as (stream, size, name):
                digest = project_store._digest(stream, size, project_store._suffix(name))
        verified[path_id] = digest
    if stamps != _media_stamp(sources):
        raise ValueError('核对过程中素材已变化。')
    hashes = {key: verified[path_id] for key, path_id in stamps.items()}
    return _Baseline(doc_digest, _media_slots(document, hashes), verified)


def content_stamp(document, sources=None):
    # Document-only comparisons are useful for inspection, never for clearing a draft.
    doc_digest = _document_stamp(document)
    if sources is None:
        return doc_digest
    return _bound_stamp(document, sources, _media_stamp(sources), doc_digest, {})


def save_with_baseline(root, name, document, sources):
    stamps = _media_stamp(sources)
    hashes = {}
    saved = project_store.save_project(root, name, document, sources, digests=hashes)
    # Reuse the bytes just verified by the store, not a path or a directory name.
    verified = {stamps[key]: digest for key, digest in hashes.items()}
    try:
        baseline = _bound_stamp(document, sources, stamps, _document_stamp(document), verified)
    except (OSError, ValueError):
        # The permanent save was published. Do not erase the previous recovery point.
        return saved, None
    return saved, baseline


def _in_progress(ui, live, page):
    source = (live or {}).get('_source', {})
    if source.get('expired') or source.get('uploading') or source.get('thumb_target'):
        return True
    return page is not None and (page.transfer is not None or any(
        getattr(job, 'owner', None) is page for job in ui._TASK_JOBS.values()))


class Draft:
    def __init__(self, home, name):
        self.tree = Tree(home, name)
        self.lock = threading.RLock()
        self.watermark = 0
        self.baseline = None
        self.cached = None
        self._verified = {}
        self.ticket = None
        self.saved = False
        self._offered = None
        if self.tree.acquire():
            try:
                filename, stamp = self.tree.latest()
                if not filename or self._empty_document(filename):
                    self.tree.trim(None)
                    self.tree.release(remove=True)
                else:
                    self.saved = True
                    self._offered = self._identity(filename)
                    self.saved_at = int(stamp)
                    self.ticket = secrets.token_hex(24)
            except Exception:
                self.tree.release()
                raise

    def _empty_document(self, filename):
        # Legacy snapshots also recorded blank tabs. Never erase malformed data
        # on the strength of a missing media key or a browser-provided flag.
        try:
            with project_store._directory(self.tree.path, 'read') as directory:
                document, manifest = project_store._read_project(directory, filename)
            if manifest:
                return False
            unpack(document, {}, lambda state: f"task{state['task_seq'] + 1}")
            return True
        except (KeyError, TypeError, ValueError, RecursionError):
            return False  # Offer recovery/discard as usual; load still validates.

    def _identity(self, name):
        with project_store._directory(self.tree.path) as directory:
            info = project_store._stat(directory, name)
            return name, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    def offer(self):
        if self.ticket:
            return dict(ticket=self.ticket, saved=self.saved_at)

    def valid(self, ticket):
        return bool(self.ticket and ticket == self.ticket)

    def _matches_offer(self):
        name, _ = self.tree.latest()
        return bool(name and self._identity(name) == self._offered)

    def load(self, ticket):
        with self.lock:
            if not self.valid(ticket) or not self._matches_offer():
                raise ValueError('暂存已失效。')
            return project_store.load_project(self.tree.path, self._offered[0])

    def commit(self, ticket, seq):
        # Called only at the existing commit point. No disk work under the job lock.
        if not self.valid(ticket):
            raise ValueError('暂存已失效。')
        self.ticket = None
        self.watermark = max(seq, self.watermark)

    def clear(self, seq, *, ticket=None, baseline=None):
        with self.lock:
            if self.ticket != ticket or seq <= self.watermark:
                return False
            if ticket and not self._matches_offer():
                return False
            if self.tree.stream is not None:
                self.tree.trim(None)  # Revoke before removing possibly locked media.
            self.watermark = seq
            self.baseline = baseline
            self.ticket = None
            self.cached = None
            self._verified = {}
            self.saved = False
            self.tree.release(remove=True)
            return True

    def empty(self, ui, page, seq):
        with self.lock:
            with ui._job_lock:
                live = page.live(ui)
                if (page.state is None or _in_progress(ui, live, page)
                        or (live is not None and (live.get('tasks') != [] or live.get('active_task')))):
                    raise ValueError
            return self.clear(seq)

    def snapshot(self, ui, live, command, *, page=None):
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
            if not sources:
                with ui._job_lock:
                    if (live != state or _in_progress(ui, live, page)
                            or (page and page.live(ui) is not live)):
                        return False
                return self.clear(command['n'])
            stamps = _media_stamp(sources)
            baseline = self.baseline
            if isinstance(baseline, _Baseline) and baseline.document == _document_stamp(document):
                known = {**baseline.verified, **self._verified}
                current = _bound_stamp(document, sources, stamps, baseline.document, known)
                if current == baseline:
                    return self.clear(command['n'], baseline=current)
            if self.tree.stream is None:
                self.tree.acquire(create=True)
            prior = {stamp: key for key, stamp in (self.cached or {}).items()}
            keys = None
            if self.cached is not None and all(s in prior for s in stamps.values()):
                # Even a track switch can rename active, original and parked manifest keys.
                keys = {key: (prior[stamp], self._verified[stamp]) for key, stamp in stamps.items()}
            hashes, retired = project_store.save_draft(self.tree.path, document, sources, media_keys=keys)
            self.cached = stamps
            self._verified = {stamps[key]: digest for key, digest in hashes.items()}
            self.watermark = command['n']
            self.saved = True
            with suppress(OSError, ValueError):
                self.tree.trim(project_store._DRAFT, retired)
            return True

    def close(self):
        with self.lock:
            self.tree.release(remove=not self.saved)
