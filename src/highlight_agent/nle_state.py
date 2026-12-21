"""时间轴数据、Gradio 消息与按项目和轨道隔离的编辑历史。"""

STATE_JS = r"""
  function q(s, r) { return (r || document).querySelector(s); }
  function qa(s, r) { return Array.from((r || document).querySelectorAll(s)); }
  function wrap() {
    var w = q('.tl-wrap');
    if (w) activateTimeline(w);
    return w;
  }
  function edlOf(w) {
    try { return JSON.parse(q('.tl-data', w).textContent || '[]'); }
    catch (e) { return []; }
  }
  function kfOf(w) {
    try { return JSON.parse(q('.tl-kfdata', w).textContent || '[]'); }
    catch (e) { return []; }
  }
  function dur(w) { return parseFloat(w.dataset.duration || '0'); }
  function fps(w) { return parseFloat(w.dataset.fps || '25') || 25; }
  function snap(t, f) { return Math.max(0, Math.round(t * f) / f); }
  function pad(n) { return (n < 10 ? '0' : '') + n; }
  function tc(t, f) {
    if (!(t > 0)) t = 0;
    var fr = Math.round((t - Math.floor(t)) * f), s = Math.floor(t);
    if (fr >= f) { s += 1; fr = 0; }
    return pad(Math.floor(s / 3600)) + ':' + pad(Math.floor(s % 3600 / 60))
         + ':' + pad(s % 60) + ':' + pad(fr);
  }
  function vid() { var w = q('#nle_monitor'); return w ? q('video', w) : null; }

  function push(id, val) {
    var inp = q('#' + id + ' textarea, #' + id + ' input'); if (!inp) return;
    // Gradio 对相同输入去重；带递增序号的请求不需要先发空值。
    if (['frame_request','tl_edit','tl_sync','tl_tracks_sync','clip_edit','track_sel','kf_edit'].includes(id)) recentEdit = Date.now();
    if (!['frame_request', 'tl_edit', 'clip_assess', 'clip_edit', 'manual_probe', 'track_request', 'project_command'].includes(id)) {
      inp.value = '';
      inp.dispatchEvent(new Event('input', {bubbles: true}));
    }
    inp.value = val;
    inp.dispatchEvent(new Event('input', {bubbles: true}));
    inp.dispatchEvent(new Event('change', {bubbles: true}));
  }

  // 轨道类型 src/edit 只决定播放方式，不能标识项目和具体剪辑轨。
  function historyFor(taskId, trackId) {
    var key = taskId + '|' + trackId, mem = window.NLE.mem;
    return mem[key] || (mem[key] = {undo: [], redo: []});
  }
  // 上限只认服务端已应用的值。两个栈的末尾都是下一次操作，原地裁剪以保留活动轨引用。
  var historyLimit, seenPinNonces = new Set();
  function trimHistory(owner, limit) {
    var u = owner.undo, r = owner.redo;
    if (u.length > limit) u.splice(0, u.length - limit);
    if (u.length + r.length > limit) r.splice(0, u.length + r.length - limit);
  }
  function syncHistoryLimit(force) {
    var box = q('#undo_limit_value textarea, #undo_limit_value input');
    var raw = box && box.value;
    var limit = typeof raw === 'string' && /^(?:[1-9][0-9]?|100)$/.test(raw) ? Number(raw) : 20;
    if (!force && limit === historyLimit) return;
    historyLimit = limit;
    Object.values(window.NLE.mem).forEach(function (h) { trimHistory(h, limit); });
    var r = framePending && framePending.replay;
    if (r && (r.newer >= limit || (!r.undo && !r.newer && !r.owner.redo.length))) r.expired = true;
  }
  // 手编到服务端更新 .tl-data 之间即使切过卡，也不能静默覆盖刚填的值。
  var pendingCardEdits = new Set(), editScrollLeft = 0, historyCard = null;
  function activateTimeline(w) {
    var S = window.NLE, d = w.dataset;
    var key = d.taskId + '|' + d.trackId;
    if (S.mounted === w && S.curTrack === key) return;
    cancelPinDrag();
    hideMenu();
    pendingCardEdits.clear();
    var v = vid(), changed = S.curTrack !== key;
    if (timelineClick !== key || d.resetUndo === '1') timelineClick = '';
    if (timelineHover !== key) timelineHover = '';
    if (changed || d.resetUndo === '1') editScrollLeft = 0;
    if (changed && S.curTrack && v) S.mem[S.curTrack].t = v.currentTime;
    var h = historyFor(d.taskId, d.trackId);
    var priorKf = !changed && S.kfSel >= 0 && d.resetUndo !== '1' && S.mounted ? kfOf(S.mounted)[S.kfSel] : null;
    S.mounted = w; S.curTrack = key;
    S.undo = h.undo; S.redo = h.redo;
    if (d.resetUndo === '1') {
      S.undo.length = S.redo.length = 0;
      if (framePending && framePending.key === key && framePending.replay) framePending.replay.expired = true;
      delete d.resetUndo;
    }
    // 新 DOM 与信息卡使用同一份服务端选中态；不再把旧索引反推给新轨。
    S.sel = Number(d.sel ?? -1);
    S.selSet = new Set(JSON.parse(d.selSet || '[]'));
    if (S.sel >= 0) S.selSet.add(S.sel);
    if (priorKf == null || S.selSet.size || kfOf(w)[S.kfSel] !== priorKf) S.kfSel = -1;
    else qa('.tl-kf', w).forEach(function (k, j) { k.classList.toggle('sel', j === S.kfSel); });
    // 首次手编后撤销可能返回完全相同的卡片 HTML，Gradio 不产生 DOM 变更。
    // 只在新时间轴确认了这次历史的目标片、且原表仍对应它时补一次同步。
    var restored = historyCard;
    historyCard = null;
    if (restored && restored.task_id === d.taskId && restored.track_id === d.trackId
        && restored.sel === S.sel && JSON.stringify(edlOf(w)[S.sel]) === JSON.stringify(restored.edl[S.sel])
        && clipForm(w, S.sel, restored.edl[S.sel])) {
      syncClipCard();
      previewTotal(clipForm(w, S.sel, restored.edl[S.sel]).scores);
    }
    paintSel(w);
    if (changed && v && h.t != null) seek(h.t);
  }

  var bridgeSeq = 0;
  function scoped(w, payload) {
    return JSON.stringify({...payload, task_id: w.dataset.taskId,
                           track_id: w.dataset.trackId, n: ++bridgeSeq});
  }
  function selection() {
    return {sel: window.NLE.sel, selSet: Array.from(window.NLE.selSet)};
  }
  function pushEdl(w, edl, selected) {
    if (!editingLocked() && w === wrap())
      push('tl_edit', scoped(w, {edl: edl, ...(selected || selection())}));
  }
  function pushKf(w, kf) {
    if (!editingLocked() && w === wrap()) push('kf_edit', scoped(w, {kf: kf}));
  }
  function pushIdx(i) {
    var w = wrap();
    if (w) push('tl_idx', scoped(w, {idx: i, selSet: Array.from(window.NLE.selSet)}));
  }

  // 每个 task + track 独立双栈；快照保留归属，迟到的桥消息还要由后端校验。
  function remember(owner, toUndo, value) {
    // 跨轨撤销时目标轨可能已满，先给刚产生的反向操作留位。
    trimHistory(owner, historyLimit - 1);
    (toUndo ? owner.undo : owner.redo).push(value);
  }
  function recordEdit(owner, value) {
    var replay = framePending && framePending.replay;
    if (replay && replay.owner === owner) {
      replay.newer++;
      if (replay.newer >= historyLimit) replay.expired = true;
    }
    owner.redo.length = 0;
    remember(owner, true, value);
  }
  function currentSnap(w) {
    return scoped(w, {edl: edlOf(w), kf: kfOf(w), ...selection()});
  }
  function snapshot(w) {
    // 默认轨建首片后由服务端把空快照发到新轨，不污染默认轨的历史。
    if (w.dataset.track === 'src') return;
    receiveHistory();
    recordEdit(historyFor(w.dataset.taskId, w.dataset.trackId), currentSnap(w));
  }
  function validPin(snap) {
    if (typeof snap.task_id !== 'string' || !snap.task_id || typeof snap.track_id !== 'string' || !snap.track_id) return false;
    if (snap.kind === 'pin_move')
      return Number.isFinite(snap.from_at) && snap.from_at >= 0 && Number.isFinite(snap.to_at)
          && snap.to_at >= 0 && snap.from_at !== snap.to_at;
    return Number.isFinite(snap.at) && snap.at >= 0 && typeof snap.added === 'boolean'
        && Number.isInteger(snap.index) && snap.index >= 0 && snap.index < 4096;
  }
  function receiveHistory(force) {
    syncHistoryLimit(force);
    var box = q('#undo_push textarea') || q('#undo_push input');
    if (!box || !box.value || box.value === window.NLE.puNonce) return;
    try {
      var data = JSON.parse(box.value), snap = data.snap;
      if (snap.kind === 'pin' || snap.kind === 'pin_move') {
        if (!validPin(snap) || data.nonce == null) return;
        // 重挂可能重投旧信箱。time_ns 超出 JS 安全整数范围，按原始数字串去重。
        var token = typeof data.nonce === 'number' ? /"nonce"\s*:\s*(\d+)/.exec(box.value)[1] : data.nonce;
        if (seenPinNonces.has(token)) { window.NLE.puNonce = box.value; return; }
        seenPinNonces.add(token);
        if (seenPinNonces.size > 256) seenPinNonces.delete(seenPinNonces.values().next().value);
      }
      var owner = historyFor(snap.task_id, snap.track_id);
      recordEdit(owner, JSON.stringify(snap));
      window.NLE.puNonce = box.value;
    } catch (e) {}
  }
  function applyHistory(undo) {
    var S = window.NLE;
    if (editingLocked() || framePending || projectOp || restorePending || drag) return;
    receiveHistory();
    var w = wrap(), stack = undo ? S.undo : S.redo;
    if (!w || !stack.length) return;
    var top = stack[stack.length - 1], snap = JSON.parse(top);
    var tracks = snap.kind === 'tracks';
    var target = tracks ? snap[undo ? 'before' : 'after'] : snap;
    if (target.task_id !== w.dataset.taskId || target.track_id !== w.dataset.trackId) return;
    if (snap.kind === 'pin' || snap.kind === 'pin_move') {
      if (!validPin(snap)) return;
      // 图钉全项目共享，但动作只归发起轨。回放单枚差量，等对应回执再移栈。
      var cmd = snap.kind === 'pin_move'
        ? {op:'move_pin_history', from_at:undo ? snap.to_at : snap.from_at, to_at:undo ? snap.from_at : snap.to_at}
        : {op:'pin_history', time:snap.at, index:snap.index, present:undo ? !snap.added : snap.added};
      frameCommand(w, cmd, {owner:S.mem[S.curTrack], undo:undo, top:top, newer:0});
      return;
    }
    stack.pop();
    if (tracks) {
      // 增删可改变激活轨，反方向操作应在恢复后的轨道上可用。
      var dest = historyFor(target.task_id, target.active_track);
      remember(dest, !undo, top);
      push('tl_tracks_sync', scoped(w, target));
      return;
    }
    remember(S, !undo, currentSnap(w));
    S.sel = snap.sel ?? -1;
    S.selSet = new Set(snap.selSet || []);
    paintSel(w);
    // EDL、关键帧和选择一次提交，避免 tl_idx 的旧响应覆盖新轨信息卡。
    historyCard = S.sel >= 0 ? snap : null;
    push('tl_sync', scoped(w, snap));
  }
  function doUndo() { applyHistory(true); }
  function doRedo() { applyHistory(false); }
  function finishPinHistory(w, p, result) {
    var r = p.replay, owner = r.owner;
    if (result.ok !== true || typeof result.changed !== 'boolean' || window.NLE.mem[p.key] !== owner) return;
    if (p.op === 'move_pin_history' && result.changed && result.moved_to !== p.moveTo) return;
    if (p.op === 'pin_history' && p.key === pinScope) forgetPin(w, r.removedAt);
    if (r.expired) return;
    // 等回执时可能又有本轨编辑：不能弹走新动作，也不能重建已清空的重做分支。
    if (r.newer && !r.undo) {
      var pos = owner.undo.length - r.newer;
      if (result.changed && pos >= 0) {
        owner.undo.splice(pos, 0, r.top);
        trimHistory(owner, historyLimit);
      }
      return;
    }
    var source = r.undo ? owner.undo : owner.redo, i = source.length - 1 - r.newer;
    if (source[i] !== r.top) return;  // 已重置或被上限裁掉
    source.splice(i, 1);
    if (result.changed && !r.newer) remember(owner, !r.undo, r.top);
  }
"""
