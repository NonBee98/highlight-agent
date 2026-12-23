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
    if (!['frame_request', 'tl_edit', 'tl_sync', 'tl_tracks_sync', 'kf_edit', 'clip_assess', 'clip_edit', 'manual_probe', 'track_request',
          'project_command', 'task_add', 'task_del', 'task_idx', 'task_rename', 'track_del'].includes(id)) {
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
  var historyLimit, seenNonces = new Set();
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
    // Gradio 会原位复用 .tl-wrap，DOM 节点相同不代表仍是上次的剪点和选区。
    if (S.mounted === w && S.curTrack === key && S.mountId === d.render) return;
    S.mountId = d.render;
    if (d.syncInput === '1') {
      delete d.syncInput;
      push('task_idx', 'sync|' + d.taskId);
    }
    cancelPinDrag();
    hideMenu();
    pendingCardEdits.clear();
    var v = vid(), changed = S.curTrack !== key;
    if (timelineClick !== key || d.resetUndo === '1') timelineClick = '';
    if (timelineHover !== key) timelineHover = '';
    if (changed || d.resetUndo === '1') editScrollLeft = 0;
    // Gradio 可先换视频再换时间轴，不能在新 DOM 上读取上一页的播放位置。
    if (changed && v && !v.paused) v.pause();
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
    if (changed) S.pendingClock = dur(w) && h.t != null ? key : null;
  }
  function syncPageClock(w, v) {
    var S = window.NLE;
    if (!w || !dur(w) || restorePending || !v || !v.readyState || v.error
        || !S.matchesMedia(w, v.currentSrc) || (v.src && v.currentSrc !== v.src)) return;
    var history = S.mem[S.curTrack];
    if (S.pendingClock === S.curTrack) {
      S.pendingClock = null;
      if (Number.isFinite(history.t)) seek(Math.min(history.t, dur(w)));
    } else if (Number.isFinite(v.currentTime)) {
      history.t = Math.min(v.currentTime, dur(w));
    }
  }

  var bridgeSeq = 0;
  function scoped(w, payload) {
    return JSON.stringify({...payload, task_id: w.dataset.taskId,
                           track_id: w.dataset.trackId, n: ++bridgeSeq});
  }
  function selection() {
    return {sel: window.NLE.sel, selSet: Array.from(window.NLE.selSet)};
  }
  var historyPending = null, editBefore = null, trackChange = null;
  function changingTrack() {
    var w = q('.tl-wrap'), p = trackChange;
    if (!p) return false;
    if (!w || p.task !== w.dataset.taskId || Date.now() - p.sent > 10000 ||
        (p.target ? p.target === w.dataset.trackId : !p.ids.includes(w.dataset.trackId))) {
      trackChange = null;
      return false;
    }
    return true;
  }
  function expectTrack(name) {
    var w = q('.tl-wrap'); if (!w) return;
    var ids = JSON.parse(w.dataset.trackIds || '{}');
    trackChange = {task:w.dataset.taskId, target:ids[name], ids:Object.values(ids), sent:Date.now()};
  }
  document.addEventListener('change', function (e) {
    if (e.target.closest?.('.tl-tracksel input[type=radio]')) expectTrack(e.target.value);
  }, true);
  function deleteTrack(w, name) {
    var id = w && JSON.parse(w.dataset.trackIds || '{}')[name];
    if (w === wrap() && id && id !== 'source') push('track_del', name + '|' + Date.now() + '|' + id);
  }
  function workspacePage() {
    return q('#workspace_page textarea, #workspace_page input')?.value;
  }
  function cancelQuickUndo() {
    if (historyPending?.edit) historyPending.edit.cancelled = true;
  }
  // 切换请求可能早于新 DOM；即使马上切回也不能复活旧意图。
  window.addEventListener('pagehide', cancelQuickUndo);
  document.addEventListener('click', function (e) {
    if (historyPending?.edit && (menuEl || e.target.closest?.(
        '[data-task], .task-add, .task-x, .tl-tracksel, #new_edit_track, #video_src, ' +
        '#open_project, #save_project, #prep_cfg_btn, #route_cfg_btn, #assess_cfg_btn')))
      cancelQuickUndo();
  }, true);
  document.addEventListener('focusin', function (e) {
    if (historyPending?.edit && (textTarget(e.target) || e.target.closest?.('dialog, .pop-wrap'))) cancelQuickUndo();
  }, true);
  function canQueueUndo(pending) {
    var edit = pending?.edit;
    if (!edit || edit.cancelled) return false;
    var S = window.NLE, w = q('.tl-wrap'), d = w?.dataset;
    if (Date.now() - pending.sent >= 5000 || !w || d.taskId !== edit.task || d.trackId !== edit.track ||
        edit.owner.undo.at(-1) !== edit.top || edit.owner.redo.at(-1) !== edit.redo ||
        d.track !== 'edit' || d.mediaKey !== edit.media || d.resetUndo === '1' || workspacePage() !== edit.page ||
        S.mem[edit.key] !== edit.owner || S.curTrack !== edit.key || S.replacingSource || changingTrack() ||
        pendingUploads.some(item => item.task === edit.task) || drag || framePending || projectOp || restorePending ||
        editorDialog || menuEl || S.busy || textTarget(document.activeElement) ||
        q('.pop-wrap:not(.pop-hidden), dialog[open], [role="combobox"][aria-expanded="true"]')) {
      edit.cancelled = true;
      return false;
    }
    return true;
  }
  function editRendered(pending) {
    var w = q('.tl-wrap');
    if (w.dataset.editN !== String(pending.n) || w.dataset.render === pending.edit.render) return false;
    // 不用 edlOf 的空数组兜底：数据尚未挂载和真实删空不能混为一谈。
    try {
      var rows = JSON.parse(q('.tl-data', w).textContent);
      return JSON.stringify(rows.map(c => [c.start,c.end])) === pending.edit.expected;
    } catch (_) { return false; }
  }
  function submitTimeline(w, id, payload, commit) {
    if (historyPending || w !== wrap() || !q('#' + id + ' textarea, #' + id + ' input')) return;
    if (id !== 'tl_tracks_sync') payload = {...payload, base:edlOf(w).map(c => [c.start,c.end])};
    var data = scoped(w, payload);
    historyPending = {n:bridgeSeq, sent:Date.now(), commit:commit};
    // 仅普通剪点写入接受一次撤销，不为回放、源轨建片或轨道操作继续排队。
    if (id === 'tl_edit' && w.dataset.track === 'edit') {
      var expected = JSON.stringify(payload.edl.map(c => [c.start,c.end]));
      if (expected !== JSON.stringify(payload.base)) {
        var d = w.dataset, key = d.taskId + '|' + d.trackId, owner = window.NLE.mem[key];
        historyPending.edit = {task:d.taskId, track:d.trackId, key:key, owner:owner,
          top:owner.undo.at(-1), redo:owner.redo.at(-1),
          page:workspacePage(), media:d.mediaKey, render:d.render, expected:expected};
        var button = q(".tl-btn[data-act='undo']");
        if (button) button.disabled = false;
      }
    }
    push(id, data);
  }
  function finishTimelineWrite() {
    var pending = historyPending;
    if (!pending) return;
    var box = q('#frame_reply textarea, #frame_reply input'), reply;
    try { reply = JSON.parse(box.value); } catch (_) {}
    var live = canQueueUndo(pending), edit = pending.edit;
    if (reply && reply.history === true && reply.n === pending.n && Date.now() - pending.sent < 60000)
      pending.ok = reply.ok === true;
    if (pending.ok == null && Date.now() - pending.sent < 60000) return;
    if (pending.ok && live && !editRendered(pending)) return;
    historyPending = null;
    if (!pending.ok) {
      historyCard = null;
      noteFile('时间轴已变化，本次操作未确认，请检查后重试。');
      return;
    }
    if (edit && (workspacePage() !== edit.page || window.NLE.mem[edit.key] !== edit.owner)) return;
    pending.commit();
    // receiveHistory 还可能读到别的服务端操作，只允许回放刚入栈的这一条。
    if (live && edit.undo && edit.owner.undo.length) applyHistory(true, edit.owner.undo.at(-1));
  }
  function submitEdit(w, id, payload) {
    var prior = editBefore; editBefore = null;
    if (editingLocked() || w !== wrap() || !prior || prior.w !== w ||
        prior.snap.task_id !== w.dataset.taskId || prior.snap.track_id !== w.dataset.trackId) return;
    var owner = historyFor(w.dataset.taskId, w.dataset.trackId);
    submitTimeline(w, id, payload, function () {
      // 从源轨建片的空快照由服务端投递给新轨，不能写进源轨。
      if (prior.snap.track_id === 'source') return;
      if (id === 'kf_edit') prior.snap.restore_kf = true;
      else if (JSON.stringify(prior.snap.edl) === JSON.stringify(payload.edl)) return;
      recordEdit(owner, JSON.stringify(prior.snap));
    });
  }
  function pushEdl(w, edl, selected) {
    submitEdit(w, 'tl_edit', {edl:edl, ...(selected || selection())});
  }
  function pushKf(w, kf) {
    submitEdit(w, 'kf_edit', {kf:kf});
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
    var edit = JSON.parse(value);
    if (edit.kind !== 'tracks') invalidateDeleteRedo(edit.task_id, edit.track_id);
    else if (!edit.after.tracks.some(t => t.id === edit.after.changed_id))
      invalidateDeleteRedo(edit.task_id, edit.after.changed_id, true);
    var replay = framePending && framePending.replay;
    if (replay && replay.owner === owner) {
      replay.newer++;
      if (replay.newer >= historyLimit) replay.expired = true;
    }
    owner.redo.length = 0;
    remember(owner, true, value);
  }
  function currentSnap(w, restoreKf) {
    var edl = edlOf(w), selected = selection();
    selected.selSet = selected.selSet.filter(i => i >= 0 && i < edl.length);
    if (selected.sel >= edl.length) selected.sel = -1;
    return {task_id:w.dataset.taskId, track_id:w.dataset.trackId, edl:edl,
            kf:kfOf(w), restore_kf:!!restoreKf, ...selected};
  }
  function snapshot(w) {
    receiveHistory();
    editBefore = {w:w, snap:currentSnap(w, false)};
  }
  function invalidateDeleteRedo(task, track, freshDelete) {
    // 本轨的重做按顺序仍可到达；只有主动再次删除才同时取代本轨旧删除。
    for (var key of Object.keys(window.NLE.mem)) {
      if (!key.startsWith(task + '|') || (!freshDelete && key === task + '|' + track)) continue;
      var redo = window.NLE.mem[key].redo;
      for (var i = redo.length - 1; i >= 0; i--) {
        var action = JSON.parse(redo[i]);
        if (action.kind === 'tracks' && action.after.changed_id === track &&
            !action.after.tracks.some(t => t.id === track)) redo.splice(i, 1);
      }
    }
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
    finishTimelineWrite();
    var box = q('#undo_push textarea') || q('#undo_push input');
    if (!box || !box.value || box.value === window.NLE.puNonce) return;
    try {
      var data = JSON.parse(box.value), snap = data.snap;
      if ((snap.kind === 'pin' || snap.kind === 'pin_move') && !validPin(snap)) return;
      if (data.nonce == null) return;
      // 重挂可能重投旧信箱。time_ns 超出 JS 安全整数范围，按原始数字串去重。
      var token = typeof data.nonce === 'number' ? /"nonce"\s*:\s*(\d+)/.exec(box.value)[1] : data.nonce;
      if (seenNonces.has(token)) { window.NLE.puNonce = box.value; return; }
      seenNonces.add(token);
      if (seenNonces.size > 256) seenNonces.delete(seenNonces.values().next().value);
      // 同一份处理回执：先给发起轨记观察，再给目标轨记覆盖或建轨。
      if (data.prior) {
        var prior = data.prior;
        recordEdit(historyFor(prior.task_id, prior.track_id), JSON.stringify(prior));
      }
      var owner = historyFor(snap.task_id, snap.track_id);
      if (snap.kind === 'recut') {
        snap.t = owner.t || 0;
        owner.t = 0;
        if (window.NLE.curTrack === snap.task_id + '|' + snap.track_id) {
          window.NLE.kfSel = -1;
          // 同一首片重切后 Gradio 可能复用被手编过的表单，恢复服务端默认值。
          syncClipCard();
          var movie = vid(); if (movie) { movie.pause(); movie.currentTime = 0; }
        }
      }
      recordEdit(owner, JSON.stringify(snap));
      window.NLE.puNonce = box.value;
    } catch (e) {}
  }
  function trackReplay(w, snap, undo, top) {
    var target = undo ? snap.before : snap.after, origin = undo ? snap.after : snap.before;
    var changed = target.changed_id, dest = target.active_track;
    if (snap.task_id !== target.task_id || origin.task_id !== target.task_id ||
        snap.track_id !== snap.after.active_track || origin.changed_id !== changed ||
        origin.track_id !== dest || target.track_id !== origin.active_track) return;
    var removed = origin.tracks.find(t => t.id === changed);
    if (!!removed === target.tracks.some(t => t.id === changed)) return;
    if (!removed) return {payload:target, dest:dest, reverse:top};
    // 旧活动轨可能已由另一条轨删除。只改反向步骤的配对归属，不改原快照或其他栈。
    if (undo && target.track_id === changed && !Object.values(JSON.parse(w.dataset.trackIds)).includes(dest)) {
      dest = 'source';
      top = JSON.stringify({...snap, before:{...target, active_track:dest}, after:{...origin, track_id:dest}});
    }
    return {payload:{...target, removed:removed, destination:dest}, dest:dest, reverse:top};
  }
  function applyHistory(undo, expected) {
    if (historyPending) {
      if (undo && canQueueUndo(historyPending)) historyPending.edit.undo = true;
      return;
    }
    var S = window.NLE;
    if (editingLocked() || framePending || projectOp || restorePending || drag) return;
    receiveHistory();
    var w = wrap(), stack = undo ? S.undo : S.redo;
    if (!w || !stack.length || (expected !== undefined && stack[stack.length - 1] !== expected)) return;
    var top = stack[stack.length - 1], snap = JSON.parse(top);
    var tracks = snap.kind === 'tracks';
    var target = tracks ? snap[undo ? 'before' : 'after'] : snap;
    if (target.task_id !== w.dataset.taskId || target.track_id !== w.dataset.trackId) return;
    if (snap.kind === 'recut') {
      var key = S.curTrack, owner = S.mem[key], clock = owner.t || 0;
      submitTimeline(w, 'tl_sync', {kind:'recut', token:snap.token, undo:undo}, function () {
        if (S.mem[key] !== owner || stack.at(-1) !== top) return;
        stack.pop();
        remember(owner, !undo, JSON.stringify({...snap, t:clock}));
        invalidateDeleteRedo(snap.task_id, snap.track_id);
        owner.t = snap.t || 0;
        if (S.curTrack === key) {
          S.kfSel = -1;
          S.pendingClock = key;
          syncClipCard();
          var movie = vid(); if (movie) movie.pause();
        }
      });
      return;
    }
    if (snap.kind === 'pin' || snap.kind === 'pin_move') {
      if (!validPin(snap)) return;
      // 只回放当前轨的一枚图钉，等对应回执再移栈。
      var cmd = snap.kind === 'pin_move'
        ? {op:'move_pin_history', from_at:undo ? snap.to_at : snap.from_at, to_at:undo ? snap.from_at : snap.to_at}
        : {op:'pin_history', time:snap.at, index:snap.index, present:undo ? !snap.added : snap.added};
      frameCommand(w, cmd, {owner:S.mem[S.curTrack], undo:undo, top:top, newer:0});
      return;
    }
    var replay = tracks && trackReplay(w, snap, undo, top);
    if (tracks && !replay) return;
    var dest = tracks ? historyFor(target.task_id, replay.dest) : S.mem[S.curTrack];
    var reverse = tracks ? replay.reverse : JSON.stringify(currentSnap(w, snap.restore_kf !== false));
    if (!tracks) historyCard = snap.sel >= 0 ? snap : null;
    submitTimeline(w, tracks ? 'tl_tracks_sync' : 'tl_sync', tracks ? replay.payload : target, function () {
      if (stack[stack.length - 1] !== top) return;
      stack.pop();
      // 跨轨增删的反向步骤属于实际恢复的轨；失败和过期请求不移动任一栈。
      remember(dest, !undo, reverse);
      if (!tracks) invalidateDeleteRedo(snap.task_id, snap.track_id);
      else if (replay.payload.removed) invalidateDeleteRedo(snap.task_id, target.changed_id);
    });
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
    if (result.changed) invalidateDeleteRedo(...p.key.split('|'));
    if (result.changed && !r.newer) remember(owner, !r.undo, r.top);
  }
"""