"""剪辑快照的数据边界。只处理内存对象，不探测媒体、不读写文件。"""

import json
import re
from html import unescape
from sys import float_info
from urllib.parse import unquote


_VERSION = 2
_MAX_SEQ = 999_999_999
_MAX_CLIPS = 50_000
_MAX_PINS = 4096
_MAX_STACK = 100  # 工程每个栈的硬上限；浏览器的保留条数不入档。
_MAX_SNAP = 8 * 1024 * 1024
_MAX_HISTORY = 32 * 1024 * 1024
_TASK_ID = re.compile(r"task([1-9][0-9]{0,8})")
_TRACK_ID = re.compile(r"t([1-9][0-9]{0,8})")
# 描述和理由可来自多行文本框。其余字段连换行也不接受。
_UNSAFE = re.compile(
    r"[\x00-\x09\x0b-\x1f\x7f-\x9f\ud800-\udfff\u2028-\u202e\u2066-\u2069]"
    r"|<[/!?a-z]|(?:javascript|vbscript)\s*:|\bon[a-z]+\s*="
    r"|\\|[a-z]:/|(?:^|[\s=:：'\"(（])(?:\.{0,2}|~)/[^\s]|//|(?:^|/)\.\./"
    r"|/(?:mnt|tmp|home|var|etc|root|Users)/|\b(?:runs|gradio|thumb_cache)/",
    re.IGNORECASE,
)
# 先排除带用户信息的地址，再按中文标点划分主机边界。只识别紧随主机的 /home/。
_WEB_PREFIX = re.compile(
    r"(?ai:(?<![\w+.-])(?P<scheme>https?:))//(?![^\s/?#]*@)"
    r"(?P<authority>[^\s/?#，。！？；、（）“”‘’\"']+)(?P<home>(?ai:/home)(?=/))?"
)
_HOST_LABEL = re.compile(r"[^\W_](?:[^\W_]|-){0,62}(?<!-)")
_WEB_CREDENTIAL = re.compile(
    r"(?<![a-z0-9])(?:api[_-]?key|(?:access|refresh)?token|(?:client)?secret|password|"
    r"passwd|pwd|auth(?:orization)?|cookie|credentials?)\s*[:=]", re.IGNORECASE,
)
_FIELD = re.compile(r"[\w][\w.-]{0,63}")
_RESERVED = re.compile(
    r"^__|^(?:prototype|constructor)$|(?:^|[_.-])(?:api_?key|token|secret|password|"
    r"authorization|cookie|credential[s]?|settings?|logs?|path|dir|video|thumbs|"
    r"compilation|task_id|track_id)(?:$|[_.-])", re.IGNORECASE,
)
_CLIP = ('start', 'end', 'title', 'score', 'description', 'source', 'reason', 'scores', 'tags',
         'seg_ids', 'physical', 'grades', 'views', 'auto_lines', 'main_id')
_TRACK = {'id', 'kind', 'name', 'clips'}
_TASK = {'id', 'name', 'duration', 'fps', 'tracks', 'active_track'}
_VIEW = {'task_id', 'track_id', 't', 'zoom', 'scroll', 'rate', 'loop', 'sel', 'selSet', 'kfSel', 'mem'}
SCENE_GRADES = ('综合', '完整性', '主体可辨度', '信息价值', '画面表现')
STORED_SCENE_GRADES = frozenset((*SCENE_GRADES, '动作张力', '笑点', '特写表现'))
SCENE_LEVELS = ('差', '比较差', '中等', '良好', '非常好')


def _require(ok, message="项目快照结构无效"):
    if not ok:
        raise ValueError(message)


def _fields(obj, required, optional=(), *, server=False):
    # 只有 tl_state 可含未列出的运行时字段；构造输出时绝不整包复制它。
    _require(type(obj) is dict and required <= obj.keys())
    if not server:
        _require(obj.keys() <= required.union(optional), "项目快照含未知字段")


def _list(value, limit):
    _require(type(value) is list and len(value) <= limit, "项目列表类型或长度无效")
    return value


def _number(value, low, high, *, integer=False):
    # 同时拒绝 bool、NaN、Infinity 及超大整数；不把字符串转为数字。
    _require((type(value) is int or (not integer and type(value) is float))
             and low <= value <= high, "项目数值无效或越界")
    return value


def _checked_web_prefix(match):
    raw = match['authority']
    authority = raw.rstrip(',;!)')
    host, sep, port = authority.removesuffix('.').partition(':')
    # 限定为域名形式，不接受 user:password@host、空主机或非法端口。
    _require('.' in host and len(host) <= 253 and all(_HOST_LABEL.fullmatch(s) for s in host.split('.'))
             and (not sep or (re.fullmatch(r'[0-9]{1,5}', port) and 0 < int(port) <= 65535)),
             "项目含不安全文本")
    # 仅在检查副本去掉协议的 //，遮蔽合法首段 home。保留两侧斜杠，
    # 不吞掉紧接的 /../、//、/mnt/ 等，也不豁免标点后的本地路径。
    home = match['home'] or ''
    return match['scheme'] + raw + ('/web' if home and raw == authority else home)


def _text(value, limit, *, multiline=False):
    _require(type(value) is str and len(value) <= limit, "项目文本类型或长度无效")
    clean = value
    if multiline and '://' in value:
        clean = _WEB_PREFIX.sub(_checked_web_prefix, value)
        # 额外检查编码后的内容和紧跟标点的路径，不替换原文或跳过网址后面的文字。
        decoded = re.sub(r'[，。！？；、,;]', ' ', unescape(unquote(clean)))
        _require('../' not in decoded and not _WEB_CREDENTIAL.search(decoded)
                 and not _UNSAFE.search(decoded), "项目含不安全文本")
    if '&' in clean:
        clean = unescape(clean)
    _require(not _UNSAFE.search(clean) and (multiline or '\n' not in clean), "项目含不安全文本")
    return value


def _name(value):
    _require(_text(value, 128).strip(), "项目或轨道名称为空")
    return value


def _index(value, pattern):
    match = type(value) is str and pattern.fullmatch(value)
    _require(match, "项目或轨道标识无效")
    return int(match[1])


def _track_number(value):
    return 0 if value == 'source' else _index(value, _TRACK_ID)


def _points(values, duration):
    pts = [_number(p, 0, duration + .001) for p in _list(values, 500_000)]
    _require(all(a < b for a, b in zip(pts, pts[1:])), "关键帧未按时间递增")
    return pts


def _selection(data, count):
    sel = _number(data.get('sel', -1), -1, count - 1, integer=True)
    indices = [_number(i, 0, count - 1, integer=True)
               for i in _list(data.get('selSet', []), count)]
    _require(len(indices) == len(set(indices)), "选区含重复切片")
    # 框选单片也可能是 sel=-1；旧的服务端快照则可能只有 sel。
    _require(sel == -1 or not indices or sel in indices, "选区与当前切片不符")
    return {'sel': sel, 'selSet': indices}


def _annotations(values, *, scores):
    # 保留自定义标签及旧评分键，但不接受嵌套对象、任意属性名或运行时字段。
    _require(type(values) is dict and len(values) <= 128, "切片标注无效")
    for key, value in values.items():
        _require(type(key) is str and _FIELD.fullmatch(key) and not _RESERVED.search(key),
                 "切片标注键无效")
        if scores:
            _number(value, 0, 10)
        else:
            _text(value, 1024)
    return {key: values[key] for key in sorted(values)}


def _scene_labels(values, *, physical):
    if physical:
        _fields(values, {'blur', 'motion', 'shake'})
        levels = ('低', '中', '高', '未知')
    else:
        # 快照也包含未评完的状态。保留缺项和显式空档，不补分、不转为旧四维分。
        _fields(values, set(), STORED_SCENE_GRADES)
        levels = ('', *SCENE_LEVELS)
    _require(all(type(k) is str and type(v) is str and v in levels for k, v in values.items()),
             "切片物理标签或场景等级无效")
    return values.copy()


def _segment(value, *, scene):
    # 场景切片使用从 1 开始的原始 idx；旧轨仍可含字符串或零起始编号。
    if not scene and type(value) is str:
        _require(_FIELD.fullmatch(value) and not _RESERVED.search(value), "来源分段编号无效")
        return value
    return _number(value, 1 if scene else 0, 2**53 - 1, integer=True)


def checked_main_id(clip):
    """仅保存选片来源，不据此恢复下一轮的审核授权。"""
    ids, main = clip.get('seg_ids'), clip['main_id']
    _require(clip.get('source') == 'scene' and type(main) is int and main > 0
             and type(ids) is list and 1 <= len(ids) <= 3 and main in ids
             and all(type(i) is int and i > 0 and abs(i - main) <= 1 for i in ids)
             and all(a + 1 == b for a, b in zip(ids, ids[1:])), '扩展片段的主片或成员无效')
    return main


def checked_line_ids(values):
    items = _list(values, 128)
    _require(all(type(v) is str and re.fullmatch(r'[0-9a-f]{64}', v) for v in items), '描述记录无效')
    return list(items)


def _clips(values, duration, *, server=False):
    result = []
    last = 0
    for raw in _list(values, _MAX_CLIPS):
        _fields(raw, {'start', 'end'}, _CLIP, server=server)
        c = {key: raw[key] for key in _CLIP if key in raw}
        start = _number(c['start'], last, duration)
        last = _number(c['end'], start, duration + .001)
        _require(start < last, "切片起止时间无效")
        for key in ('title', 'description', 'reason', 'source'):
            if c.get(key) is not None:
                multiline = key in ('description', 'reason')
                _text(c[key], 65536 if multiline else 1024, multiline=multiline)
        if c.get('score') is not None:
            _number(c['score'], 0, 10)
        if c.get('scores') is not None:
            c['scores'] = _annotations(c['scores'], scores=True)
        if 'tags' in c:
            c['tags'] = _annotations(c['tags'], scores=False)
        if 'physical' in c:
            c['physical'] = _scene_labels(c['physical'], physical=True)
        if 'grades' in c:
            c['grades'] = _scene_labels(c['grades'], physical=False)
        if 'auto_lines' in c:
            c['auto_lines'] = checked_line_ids(c['auto_lines'])
        if 'views' in c:
            _number(c['views'], 1, 2**53 - 1, integer=True)
        if 'seg_ids' in c:
            scene = bool(c.get('physical') or c.get('grades') or c.get('source') == 'scene')
            c['seg_ids'] = [_segment(i, scene=scene) for i in _list(c['seg_ids'], _MAX_CLIPS)]
        if 'main_id' in c:
            checked_main_id(c)
        result.append(c)
    return result


def _pins(values, duration):
    pins = [_number(t, 0, duration) for t in _list(values, _MAX_PINS)]
    _require(len(pins) == len(set(pins)) and all(t < duration for t in pins), '图钉重复或越界')
    return pins


def _tracks(rows, active, duration, *, server=False, bridge=False, lengths=None, delta=None):
    tracks = []
    ids, names = set(), set()
    optional = {'sel', 'selSet', 'history_limit', 'frame_pins'}
    if bridge:
        # _tracks_undo_msg 携带只写不读的旧 Python undo_stack。真正的双栈在 mem，
        # 不转存这个冗余、未经验证的 JSON 字符串列表。
        optional.add('undo_stack')
    for row in _list(rows, 256):
        _fields(row, _TRACK, optional, server=server)
        tid, name = row['id'], _name(row['name'])
        number = _track_number(tid)
        _require((number == 0) == (not tracks) and row['kind'] == ('edit' if number else 'source'),
                 "首轨必须是唯一的源轨")
        _require(tid not in ids and name not in names and '|' not in name, "轨道名或标识无效")
        ids.add(tid)
        names.add(name)
        bound = (lengths or {}).get(tid, duration)
        # 增删历史只回放变更行。旁轨的旧占位行可能来自已被裁剪的另一时间基。
        if delta is not None and tid != delta and number:
            bound = 10_000_000
        clips = _clips(row['clips'], bound, server=server)
        _require(number or not clips, "源轨不能有切片")
        track = {'id': tid, 'name': name, 'kind': row['kind'], 'clips': clips,
                 **_selection(row, len(clips))}
        if 'frame_pins' in row:
            track['frame_pins'] = _pins(row['frame_pins'], bound)
        limit = _number(row.get('history_limit', 0), 0, _MAX_CLIPS, integer=True)
        if limit or len(clips) > 500:
            track['history_limit'] = max(limit, len(clips))
        tracks.append(track)
    _require(type(active) is str and active in ids, "激活轨道不存在")
    return tracks


def scene_timing(raw, duration):
    """仅保留净片与原片的时间关系，不含路径、任务引用、测量结果或分析凭据。"""
    _fields(raw, {'orig_duration', 'clean_duration', 'good_intervals', 'seams', 'end'})
    orig = _number(raw['orig_duration'], .000001, 10_000_000)
    clean = _number(raw['clean_duration'], .000001, orig)
    end = _number(raw['end'], .000001, duration + .001)
    seams = _points(raw['seams'], end)
    _require(not seams or (0 < seams[0] and seams[-1] < end))
    good, total = [], 0.
    for pair in _list(raw['good_intervals'], _MAX_CLIPS):
        _require(len(_list(pair, 2)) == 2)
        start = _number(pair[0], 0, orig)
        stop = _number(pair[1], start, orig)
        _require(start < stop and (not good or good[-1][1] < start))
        if count := len(good):
            # 原片端点和接缝各自舍入到毫秒；只给内部一致性检查留舍入量。
            _require(len(seams) >= count and abs(seams[count - 1] - total) <= .001 * count + .000501)
        good.append([start, stop])
        total += stop - start
    _require(good and (len(seams) == len(good) - 1 or good == [[0, orig]]))
    _require(abs(total - end) <= .001 * len(good) + .000501 and abs(clean - end) <= .005001)
    return dict(orig_duration=orig, clean_duration=clean, good_intervals=good, seams=seams, end=end)


def _media_kind(row):
    video = row.get('video_path')
    original = row.get('input_path', row.get('_scene_input') or video)
    if video is None and original is None and 'input_path' in row and 'video_path' in row:
        _require('_scene_input' not in row and '_scene_timing' not in row, "空白项目包含素材")
        return 'empty'
    _path(video)
    _path(original)
    if '_scene_timing' in row:
        _require(original == _path(row.get('_scene_input')), "原片与净片的绑定不一致")
        return 'clean'
    if original != video:
        return 'proxy'
    # 原片身份不明的旧项目另存后也不能恢复重切资格。
    return 'legacy' if '_scene_input' in row else 'source'


def _timeline(data, saving, row):
    _fields(data, {'duration', 'fps'}, {'kept_pts', 'scene_timing', 'global_description'}, server=saving)
    length = _number(data['duration'], .000001, 10_000_000)
    entry = dict(duration=length, fps=_number(data['fps'], .000001, 100_000),
                 kept_pts=_points(data.get('kept_pts', []), length))
    timing_key = '_scene_timing' if saving else 'scene_timing'
    if timing_key in data:
        entry['scene_timing'] = scene_timing(data[timing_key], length)
    if 'global_description' in data:
        entry['global_description'] = _text(data['global_description'], 300)
    if saving:
        original = _path(row.get('input_path', row.get('_scene_input') or row.get('video_path')))
        _require(_path(data.get('_scene_input') if timing_key in data else data.get('video_path')) == original,
                 '轨道不属于同一原片')
    return entry


def _timelines(row, saving, active, kind):
    raw = row.get('_track_media' if saving else 'timelines', {})
    _require(type(raw) is dict and len(raw) <= 4096 and (not raw or kind in ('source', 'clean')),
             '轨道媒体表无效')
    result = {}
    for key, data in raw.items():
        _require(key != active and _track_number(key) <= _MAX_SEQ, '轨道媒体归属错误')
        result[key] = _timeline(data, saving, row)
    return result


def _lengths(task):
    return {k:v['duration'] for k,v in task.get('timelines', {}).items()}


def _tasks(data, saving):
    tasks = {}
    multi = saving or data['version'] == _VERSION
    required = _TASK | {'media_kind'} if multi and not saving else _TASK
    for row in _list(data['tasks'], 128):
        _fields(row, required, {'track_seq', 'kept_pts', 'scene_timing', 'frame_pins', 'global_description', 'timelines'}, server=saving)
        kind = _media_kind(row) if saving else row.get('media_kind')
        if multi:
            _require(kind in ('source', 'clean', 'proxy', 'legacy', 'empty'), "项目素材类型无效")
        tid = row['id']
        _index(tid, _TASK_ID)
        _require(tid not in tasks, "项目标识重复")
        duration = (_number(row['duration'], 0, 0) if kind == 'empty'
                    else _number(row['duration'], .000001, 10_000_000))
        fps = _number(row['fps'], .000001, 100_000)
        active = row['active_track']
        bank = _timelines(row, saving, active, kind)
        tracks = _tracks(row['tracks'], active, duration, server=saving,
                         lengths={key:info['duration'] for key,info in bank.items()})
        high = max(_track_number(t['id']) for t in tracks)
        seq = _number(row.get('track_seq', 0), 0, _MAX_SEQ, integer=True)
        _require(saving or (seq >= high and 'track_seq' in row and 'kept_pts' in row),
                 "项目轨道序号或关键帧缺失")
        tasks[tid] = {'id': tid, 'name': _name(row['name']), 'duration': duration, 'fps': fps,
                      'kept_pts': _points(row.get('kept_pts', []), duration), 'tracks': tracks,
                      'active_track': active, 'track_seq': max(seq, high)}
        if bank:
            _require(multi and all(_track_number(k) <= max(seq, high) for k in bank))
            _require(all(t['id'] == active or t['id'] in bank for t in tracks), '缺少非活动轨的时间轴')
            tasks[tid]['timelines'] = bank
        if 'global_description' in row:
            _require(kind != 'empty', '空白项目不能包含全局描述')
            tasks[tid]['global_description'] = _text(row['global_description'], 300)
        if 'frame_pins' in row:
            _require(not any('frame_pins' in t for t in tracks), '图钉归属冲突')
            tasks[tid]['frame_pins'] = _pins(row['frame_pins'], duration)
        key = '_scene_timing' if saving else 'scene_timing'
        if key in row:
            tasks[tid]['scene_timing'] = scene_timing(row[key], duration)
        if multi:
            _require((kind == 'clean') == (key in row), "素材类型与时间基不一致")
            tasks[tid]['media_kind'] = kind
        if kind == 'empty':
            _require(len(tracks) == 1 and not seq and not tasks[tid]['kept_pts']
                     and not tracks[0].get('history_limit') and 'frame_pins' not in tracks[0]
                     and 'frame_pins' not in row,
                     "空白项目不能包含剪辑或图钉")
    _require(type(data['active_task']) is str and data['active_task'] in tasks, "当前项目不存在")
    high = max(_index(tid, _TASK_ID) for tid in tasks)
    seq = _number(data.get('task_seq', 0), 0, _MAX_SEQ, integer=True)
    _require(saving or seq >= high, "项目序号无效")
    _require(max(seq, high) + len(tasks) <= _MAX_SEQ, "项目序号已超出分配范围")
    return tasks, max(seq, high)


def _unique_object(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "操作历史含重复字段")
    return obj


def _track_action(snap, task, owner, stack, saving, bound):
    lengths = {**_lengths(task), owner: bound}
    _fields(snap, {'kind', 'task_id', 'track_id', 'before', 'after'})
    for side in ('before', 'after'):
        target = snap[side]
        _fields(target, {'task_id', 'track_id', 'changed_id', 'active_track', 'tracks'},
                {'removed'} if saving else ())
        _require(target['task_id'] == task['id'], "轨道历史跨项目")
        target['tracks'] = _tracks(target['tracks'], target['active_track'], task['duration'],
                                   bridge=saving, lengths=lengths, delta=target['changed_id'])
        _require(all(_track_number(t['id']) <= task['track_seq'] for t in target['tracks']),
                 "轨道历史编号越界")
    before, after = snap['before'], snap['after']
    changed = before['changed_id']
    _index(changed, _TRACK_ID)
    _require(changed == after['changed_id'], "轨道历史变更标识不一致")
    old, new = before['tracks'], after['tracks']
    if len(new) > len(old):
        _require(new[-1]['id'] == changed == after['active_track'] and new[:-1] == old,
                 "新增轨道历史无效")
    else:
        destination = 'source' if before['active_track'] == changed else before['active_track']
        _require(len(old) == len(new) + 1 and after['active_track'] == destination
                 and new == [t for t in old if t['id'] != changed], "删除轨道历史无效")
    # 兼容曾经重复发送删除条件的桥，校验后只保留原始配对格式，重开也不展开。
    missing, present = (before, after) if len(new) > len(old) else (after, before)
    _require('removed' not in present, '轨道删除条件无效')
    if 'removed' in missing:
        supplied = missing.pop('removed')
        _require(type(supplied) is dict and supplied.get('id') == changed, '轨道删除条件无效')
        checked = _tracks([present['tracks'][0], supplied], changed, task['duration'], bridge=True, lengths=lengths)
        row = next(t for t in present['tracks'] if t['id'] == changed)
        _require(checked[-1] == row, '轨道删除条件不一致')
    # 顶层 track_id 永远是 after 的激活轨。撤销后同一条记录会移到
    # before 激活轨的 redo 栈，不能简单按顶层 track_id 过滤。
    _require(snap['track_id'] == before['track_id'] == after['active_track']
             and after['track_id'] == before['active_track']
             and owner == (before if stack == 'undo' else after)['track_id'], "轨道历史归属无效")


def _recut_key(tid, owner, token):
    return f'recut_{tid}_{owner}_{token}'


def _recut_snapshot(snap, task, owner, stack, live, media, offset):
    saving = live is not None
    fields = {'kind', 'task_id', 'track_id', 'token'}
    if not saving:
        fields.update(('timeline', 'track'))
    _fields(snap, fields, {'t'})
    token = snap['token']
    _require(task.get('media_kind') in ('source', 'clean') and owner != 'source'
             and snap['track_id'] == owner and type(token) is str and re.fullmatch('[0-9a-f]{32}', token),
             '重切历史归属错误')
    if saving:
        # 只从同项目同轨服务端栈顶依次取回，浏览器不能指定路径、时间基或替换切片。
        entries = live.get('_recuts', {}).get(owner, {}).get(stack, [])
        _require(offset < len(entries) and entries[-1-offset]['token'] == token, '重切历史已变化')
        entry = entries[-1-offset]
        raw, row = entry['media'], entry['track']
    else:
        raw, row = snap.pop('timeline'), snap.pop('track')
    timeline = _timeline(raw, saving, live)
    duration = timeline['duration']
    source = dict(id='source', kind='source', name='默认', clips=[])
    track = _tracks([source, row], owner, duration, server=saving)[1]
    if 't' in snap:
        _number(snap['t'], 0, duration + .001)
    if saving:
        snap.update(timeline=timeline, track=track)
        if 'scene_timing' in timeline:
            media[_recut_key(task['id'], owner, token)] = _path(raw['video_path'])
    else:
        stacks = task.setdefault('_recuts', {}).setdefault(owner, dict(undo=[], redo=[]))
        _require(sum(map(len, stacks.values())) < _MAX_STACK and all(
            e['token'] != token for entries in stacks.values() for e in entries), '重切历史重复或超限')
        stacks[stack].insert(0, dict(token=token, media=timeline, track=track))
    return duration


def _snapshot(text, task, owner, stack, saving, bound):
    try:
        snap = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError, OverflowError):
        raise ValueError("操作历史不是有效 JSON") from None
    _require(type(snap) is dict and snap.get('task_id') == task['id'], "操作历史跨项目")
    if snap.get('kind') == 'recut':
        return snap
    if snap.get('kind') == 'tracks':
        _track_action(snap, task, owner, stack, saving, bound)
    elif snap.get('kind') == 'pin':
        _fields(snap, {'kind', 'task_id', 'track_id', 'at', 'index', 'added'})
        _require(snap['track_id'] == owner, "图钉历史跨轨道")
        _require(_number(snap['at'], 0, bound) < bound, "图钉时间越界")
        _number(snap['index'], 0, _MAX_PINS - 1, integer=True)
        _require(type(snap['added']) is bool, "图钉操作无效")
    elif snap.get('kind') == 'pin_move':
        _fields(snap, {'kind', 'task_id', 'track_id', 'from_at', 'to_at'})
        _require(snap['track_id'] == owner, "图钉历史跨轨道")
        for key in ('from_at', 'to_at'):
            _require(_number(snap[key], 0, bound) < bound, "图钉时间越界")
        _require(snap['from_at'] != snap['to_at'], "图钉未移动")
    else:
        _fields(snap, {'task_id', 'track_id', 'edl', 'kf'}, {'sel', 'selSet', 'n', 'restore_kf'})
        _require(type(snap.get('restore_kf', True)) is bool, '关键帧历史无效')
        _require(snap['track_id'] == owner, "切片历史跨轨道")
        if 'n' in snap:
            _number(snap['n'], 1, 2**53 - 1, integer=True)
        snap['edl'] = _clips(snap['edl'], bound)
        _require(owner != 'source' or not snap['edl'], "源轨历史不能有切片")
        snap['kf'] = _points(snap['kf'], bound)
        snap.update(_selection(snap, len(snap['edl'])))
    return snap


def _history_size(text):
    _require(type(text) is str and len(text) <= _MAX_SNAP, "操作历史类型或长度无效")
    size = len(text.encode('utf-8'))
    _require(size <= _MAX_SNAP, "单次操作历史过大")
    return size


def _migrate_pins(task, mem):
    # 旧工程只存项目共享列表。有且仅有一条现存轨的历史能确认位置时归该轨；
    # 历史裁剪、跨轨撤销等情况无法唯一推断，保留在保存时的活动轨，不广播。
    tracks = {t['id']: t for t in task['tracks']}
    claims = {}
    legacy = task.pop('frame_pins', None)
    for tid, track in tracks.items():
        entry = mem.get(f"{task['id']}|{tid}", {})
        status = {}
        for side in ('undo', 'redo'):
            for snap in reversed(entry.get(side, [])):
                if snap.get('kind') == 'recut':
                    break
                if snap.get('kind') == 'pin':
                    status.setdefault(snap['at'], snap['added'] == (side == 'undo'))
                elif snap.get('kind') == 'pin_move':
                    status.setdefault(snap['from_at'], side == 'redo')
                    status.setdefault(snap['to_at'], side == 'undo')
        if status:
            # 即使图钉已删空，源轨仍有历史，不能按空白原片重切时间基。
            track.setdefault('frame_pins', [])
        for at, present in status.items():
            if present:
                claims.setdefault(at, []).append(tid)
    if legacy is not None:
        if not legacy:
            tracks[task['active_track']].setdefault('frame_pins', [])
        for at in legacy:
            owners = claims.get(at, [])
            owner = owners[0] if len(owners) == 1 else task['active_track']
            tracks[owner].setdefault('frame_pins', []).append(at)


def _memory(raw, tasks, saving, sources, media):
    _require(type(raw) is dict, "操作历史无效")
    mem = {}
    remaining = _MAX_HISTORY
    for key, item in raw.items():
        _require(type(key) is str, "操作历史标识无效")
        tid, sep, owner = key.partition('|')
        if saving and (not tid or not owner or tid not in tasks):
            continue  # window.NLE.mem 也包含空时间轴和已关闭项目，不解析其数据。
        _require(sep and tid in tasks and len(mem) < 4096, "操作历史项目无效")
        task = tasks[tid]
        # 已删除的轨道仍可能通过 before/after 恢复，按历史高水位而非当前轨道过滤。
        _require(_track_number(owner) <= task['track_seq'], "操作历史轨道越界")
        _fields(item, {'undo', 'redo'}, {'t'})
        bound = _lengths(task).get(owner, task['duration'])
        history = {}
        if task.get('media_kind') == 'empty':
            _require(not item['undo'] and not item['redo'] and item.get('t', 0) == 0,
                     "空白项目不能包含操作历史")
        if 't' in item:
            history['t'] = _number(item['t'], 0, bound + .001)
        for stack in ('undo', 'redo'):
            history[stack] = []
            # 从下一步往回走，跨过重切后，旧剪点、关键帧和图钉按旧媒体的时长校验。
            duration = bound
            offset = 0
            for text in reversed(_list(item[stack], _MAX_STACK)):
                remaining -= _history_size(text)
                _require(remaining >= 0, "项目操作历史过大")
                snap = _snapshot(text, task, owner, stack, saving, duration)
                if snap.get('kind') == 'recut':
                    duration = _recut_snapshot(snap, task, owner, stack, sources.get(tid), media, offset)
                    offset += 1
                history[stack].append(snap)
            history[stack].reverse()
        mem[key] = history
    # tl_sync 以 max(500, history_limit) 校验 EDL。手动删片后当前片数可能
    # 已低于原始片数；恢复已删除轨时也要能撤销它原来那份长 EDL。
    def restore_limits(tid, tracks):
        for track in tracks:
            limit = limits.get(f"{tid}|{track['id']}", 0)
            if limit > max(500, track.get('history_limit', 0)):
                track['history_limit'] = limit

    limits = {key: max((len(s.get('edl', [])) for s in h['undo'] + h['redo']), default=0)
              for key, h in mem.items()}
    for tid, task in tasks.items():
        _migrate_pins(task, mem)
        restore_limits(tid, task['tracks'])
    for history in mem.values():
        for snap in history['undo'] + history['redo']:
            if snap.get('kind') == 'tracks':
                for side in ('before', 'after'):
                    restore_limits(snap['task_id'], snap[side]['tracks'])
    return mem


def _view(raw, active, tasks, saving, sources=None, media=None):
    _fields(raw, _VIEW)
    _require(raw['task_id'] == active['id'] and raw['track_id'] == active['active_track'],
             "当前项目或轨道已切换")
    track = next(t for t in active['tracks'] if t['id'] == active['active_track'])
    _require(type(raw['loop']) is bool, "循环播放状态无效")
    rate = _number(raw['rate'], 0, float_info.max)
    _require(rate > 0, "播放速度必须为正数")
    selected = _selection(raw, len(track['clips']))
    _require(saving or all(track[k] == v for k, v in selected.items()), "当前轨道选区不一致")
    # 当前轨以保存瞬间的浏览器选区为准，首次服务端渲染也应展示同一张信息卡。
    track.update(sel=selected['sel'], selSet=selected['selSet'].copy())
    return {'task_id': active['id'], 'track_id': track['id'], **selected,
            'kfSel': _number(raw['kfSel'], -1, len(active['kept_pts']) - 1, integer=True),
            't': _number(raw['t'], 0, active['duration'] + .001 if active['duration'] else 0),
            'zoom': _number(raw['zoom'], 1, 8), 'scroll': _number(raw['scroll'], 0, float_info.max),
            'rate': rate, 'loop': raw['loop'],
            'mem': _memory(raw['mem'], tasks, saving, sources or {}, media)}


def _encode_view(view, ids):
    """仅改写已验证的引用，不对描述、名称等用户文本执行字符串替换。"""
    mem = {}
    remaining = _MAX_HISTORY
    for key, item in view['mem'].items():
        old, track = key.split('|')
        new = ids[old]
        for stack in ('undo', 'redo'):
            for i, snap in enumerate(item[stack]):
                snap['task_id'] = new
                if snap.get('kind') == 'tracks':
                    snap['before']['task_id'] = snap['after']['task_id'] = new
                text = json.dumps(snap, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                remaining -= _history_size(text)
                _require(remaining >= 0, "项目操作历史过大")
                item[stack][i] = text
        mem[f'{new}|{track}'] = item
    return {**view, 'task_id': ids[view['task_id']], 'mem': mem}


def _path(value):
    # Gradio 的 NamedString 仅允许出现在服务端媒体边界。
    _require(isinstance(value, str) and value.strip() and '\x00' not in value, "项目缺少媒体")
    return str(value)


def _prune_parked_tracks(tasks, mem, media):
    # 仅裁剪已校验的保存副本。已删除轨自己的栈或播放位置不能让它重新出现；
    # 但别轨的增删记录可能先恢复它，再从它的双栈恢复下一条轨。
    for tid, task in tasks.items():
        bank = task.get('timelines')
        if not bank:
            continue
        keep = {row['id'] for row in task['tracks']}
        # 无独立时间轴的旧栈不在本次裁剪范围，不能断开它所引用的媒体。
        for key in mem:
            project, owner = key.split('|')
            if project == tid and owner not in bank:
                keep.add(owner)
        pending = list(keep)
        actions = []
        while pending:
            owner = pending.pop()
            history = mem.get(f'{tid}|{owner}', {})
            for stack in ('undo', 'redo'):
                for snap in history.get(stack, ()):
                    if snap.get('kind') != 'tracks':
                        continue
                    # 回放只增删 changed_id。两侧共有的占位行不会被恢复。
                    actions.append(snap)
                    target = snap['before' if stack == 'undo' else 'after']
                    changed = target['changed_id']
                    if changed not in keep and any(row['id'] == changed for row in target['tracks']):
                        keep.add(changed)
                        pending.append(changed)
        unreachable = bank.keys() - keep
        if not unreachable:
            continue
        # 保留原顺序和身份：建轨撤销仍要校验旧活动轨并在它缺失时回到源轨。
        # 占位行不参与内容恢复，不携带已删除轨的剪点、手写标注或图钉。
        for snap in actions:
            for side in ('before', 'after'):
                for row in snap[side]['tracks']:
                    if row['id'] in unreachable and row['id'] != snap[side]['changed_id']:
                        row.update(clips=[], sel=-1, selSet=[])
                        row.pop('frame_pins', None)
                        row.pop('history_limit', None)
        for owner in unreachable:
            del bank[owner]
            orphan = mem.pop(f'{tid}|{owner}', {})
            for stack in ('undo', 'redo'):
                for snap in orphan.get(stack, ()):
                    if snap.get('kind') == 'recut':
                        media.pop(_recut_key(tid, owner, snap['token']), None)
        if not bank:
            del task['timelines']


def pack(state, view) -> tuple[dict, dict]:
    """从服务端 tl_state 分离媒体路径；浏览器只提供视图和操作历史。"""
    _fields(state, {'tasks', 'active_task'}, server=True)
    tasks, seq = _tasks(state, saving=True)
    active = state['active_task']
    _require(type(state.get('_source', {})) is dict, "项目源无效")
    media = {}
    sources = {row['id']: row for row in state['tasks']}
    validated = _view(view, tasks[active], tasks, saving=True, sources=sources, media=media)
    _prune_parked_tracks(tasks, validated['mem'], media)
    for t in state['tasks']:
        tid = t['id']
        kind = tasks[tid]['media_kind']
        if kind != 'empty':
            media[tid] = _path(t.get('video_path'))
        for track_id, entry in tasks[tid].get('timelines', {}).items():
            if 'scene_timing' in entry:
                media[f'track_{tid}_{track_id}'] = _path(t['_track_media'][track_id]['video_path'])
        if kind in ('clean', 'proxy'):
            media['original_' + tid] = _path(t.get('input_path', t.get('_scene_input')))
    return {'version': _VERSION, 'tasks': list(tasks.values()), 'task_seq': seq,
            'active_task': active, 'view': _encode_view(validated, {k: k for k in tasks})}, media


def _unpark(entry, original, paths, key):
    parked = dict(entry, video_path=original, thumbs=[], compilation=None, clips=[], run_dir=None)
    if 'scene_timing' in parked:
        parked['_scene_timing'] = parked.pop('scene_timing')
        parked['_scene_input'] = original
        parked['video_path'] = paths[key]
    return parked


def _revisions(task):
    for owner, stacks in task.get('_recuts', {}).items():
        for entries in stacks.values():
            for entry in entries:
                yield _recut_key(task['id'], owner, entry['token']), entry


def unpack(document, media, new_task_id) -> tuple[dict, dict]:
    """先验证完整文档，再由 app._new_task_id 在新状态上分配项目 ID。"""
    _fields(document, {'version', 'tasks', 'task_seq', 'active_task', 'view'})
    _require(type(document['version']) is int and document['version'] in (1, _VERSION), "项目版本不支持")
    tasks, seq = _tasks(document, saving=False)
    active = document['active_task']
    view = _view(document['view'], tasks[active], tasks, saving=False)
    # 额外媒体键只能由已验证的旧任务号派生，文档不能自行指定媒体名或引用另一标签。
    required = {tid for tid, t in tasks.items() if t.get('media_kind') != 'empty'}
    required.update('original_' + tid for tid, t in tasks.items()
                    if 'scene_timing' in t or t.get('media_kind') == 'proxy')
    required.update(f'track_{tid}_{track_id}' for tid,t in tasks.items()
                    for track_id,entry in t.get('timelines', {}).items() if 'scene_timing' in entry)
    required.update(key for t in tasks.values() for key, entry in _revisions(t)
                    if 'scene_timing' in entry['media'])
    if document['version'] == 1:
        required.add('source')
    _fields(media, required)
    paths = {key: _path(value) for key, value in media.items()}
    _require(callable(new_task_id), "项目编号分配器无效")
    state = {'tasks': [], 'task_seq': seq, '_source': {'workspace': True}}
    ids = {}
    for old, task in tasks.items():
        new = new_task_id(state)
        number = _index(new, _TASK_ID)
        _require(new not in tasks and new not in ids.values(), "新项目标识冲突")
        state['task_seq'] = max(state['task_seq'], number)
        ids[old] = new
        for track in task['tracks']:
            track['undo_stack'] = []
        kind = task.pop('media_kind', None)
        video = paths.get(old)
        original = paths.get('original_' + old, video)
        if 'scene_timing' in task:
            task['_scene_timing'] = task.pop('scene_timing')
            task['_scene_input'] = original
        elif kind in ('legacy', 'proxy'):
            task['_scene_input'] = None
        elif document['version'] == 1:
            history = view['mem'].get(old + '|source', {})
            if (task['track_seq'] or task['kept_pts'] or history.get('undo') or history.get('redo')
                    or video != paths['source']):
                # 不能把旧工程共用的上传框作为成片页的原片。
                task['_scene_input'] = None
        for track_id, entry in task.pop('timelines', {}).items():
            key = f'track_{old}_{track_id}'
            task.setdefault('_track_media', {})[track_id] = _unpark(entry, original, paths, key)
        for key, entry in _revisions(task):
            entry['media'] = _unpark(entry['media'], original, paths, key)
            entry['track']['undo_stack'] = []
        task.update(id=new, video_path=video, input_path=original, thumbs=[],
                    run_dir=None, compilation=None, clips=[])
        state['tasks'].append(task)
    state['active_task'] = ids[active]
    return state, _encode_view(view, ids)