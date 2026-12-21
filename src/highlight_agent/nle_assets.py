"""NLE 前端资产（build70 重构：从 app.py 抽离的纯字符串，零逻辑）——
NLE_JS：时间轴全部交互 JS（r-string，含反斜杠正则，勿改普通字符串）；
NLE_CSS：深色主题 CSS。NLE_HEAD 仍在 app.py 组装（依赖 _svg/TRANSPORT_HTML）。
改动这里的字符串与改 app.py 内联完全等价。"""

from .editor_dialog import EDITOR_DIALOG_CSS, EDITOR_DIALOG_JS
from .clip_gallery import GALLERY_CSS, GALLERY_JS
from .project_ui import PROJECT_CSS, PROJECT_JS
from .settings_hub import HUB_JS, HUB_CSS
from .ui_scale import with_ui_scale

NLE_JS = r"""
window.NLE = window.NLE || {loop: false, sel: -1, kfSel: -1,
                            selSet: new Set(), curTrack: null,
                            mem: Object.create(null),
                            zoom: 1, undo: [], redo: []};
(function () {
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
  // ---------- 导出默认文件名：原视频名 + clip ----------
  // 源文件名取自 #video_src .filename（gradio 渲染成 "1 .mp4"，空格需清掉）。
  // 成片 compilation → 1_clip.mp4；单切片 clip_01 → 1_clip_01.mp4；
  // EDL → 1_clip.json。源片本身的下载（非 compilation/clip）保留原名。
  function nleSrcBase() {
    var el = document.querySelector('#video_src .filename');
    var raw = el ? el.textContent.trim().replace(/\s+\./g, '.') : '';
    return raw.replace(/\.[^.]+$/, '') || 'video';
  }
  function nleSaveName(orig) {
    var base = nleSrcBase();
    if (/compilation/i.test(orig || '')) return base + '_clip.mp4';
    var m = /clip[_-]?(\d+)/i.exec(orig || '');
    if (m) return base + '_clip_' + m[1] + '.mp4';
    return orig;   // 源片/其他：不动
  }

  // ---------- 双时间基：成片（compilation）时间 ↔ 源时间 ----------
  // 轨道有 compilation 时监视器播成片（时长=各切片之和），时间轴 x 轴仍是
  // 源时间码；seek/播放头/时间码/播完即停全部经此映射对齐
  function compMode(w) {
    return w.dataset.preview !== '1' && w.dataset.track === 'edit'
           && edlOf(w).length > 0;
  }
  function compMap(w) {
    var edl = edlOf(w), map = [], cum = 0, i, len;
    for (i = 0; i < edl.length; i++) {
      len = edl[i].end - edl[i].start;
      map.push({s: edl[i].start, e: edl[i].end, c: cum, len: len});
      cum += len;
    }
    return {map: map, total: cum};
  }
  function src2comp(w, t) {   // 源时间 → 成片时间（单调不吸附）
    var m = compMap(w), i, c;
    for (i = 0; i < m.map.length; i++) {
      c = m.map[i];
      if (t >= c.s && t < c.e) return c.c + (t - c.s);
      if (t < c.s) return c.c;   // 间隙 → 前方切片在成片内的起点缝
                                 //（旧版返回 0/total 把播放头吸到切片边界）
    }
    return m.total;
  }
  function comp2src(w, t) {   // 成片时间 → 源时间
    var m = compMap(w), i, c;
    for (i = 0; i < m.map.length; i++) {
      c = m.map[i];
      if (t >= c.c && t < c.c + c.len) return c.s + (t - c.c);
    }
    return m.map.length ? m.map[m.map.length - 1].e : 0;
  }
  // ---------- python 桥接 ----------
  function push(id, val) {
    var inp = q('#' + id + ' textarea, #' + id + ' input'); if (!inp) return;
    // gradio Textbox.change 对相同值去重：先清空制造变化沿，再写真值，
    // 否则连续两次相同 payload（如播放头原地两次＋）第二次被静默吞掉
    // 单片评估、手编和时间轴编辑监听 .change，scoped 自带递增 n，不要先触发一次空请求。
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
  function x2t(e, w, track) {
    var r = track.getBoundingClientRect();
    var x = (e.clientX - r.left) / r.width;
    // 未加载 EDL（duration=0）时回退到视频实际时长，scrub 仍可用
    var d = dur(w), v = vid();
    if (!(d > 0) && v && v.duration) d = v.duration;
    return Math.min(Math.max(x, 0), 1) * d;
  }
  // 外尺和轨道共用时间坐标；只有内层格线吸附在视口上。缩放、平移只换读数。
  var rulerViewport, activeRuler, rulerScroll = 0, deferredScroll;
  var rulerLayout, rulerFrame = false;
  var rulerResize = typeof ResizeObserver === 'function' ? new ResizeObserver(refreshRuler) : null;
  function refreshRuler() {
    var w = q('.tl-wrap');
    if (w) renderRuler(w);
  }
  window.addEventListener('resize', refreshRuler);
  // 滚轮和原生滚动条共用一帧。target 保留触控板的小数位，读数用浏览器实际落点。
  function rulerTarget() { return rulerFrame && rulerLayout ? rulerLayout.target : rulerScroll; }
  function queueRulerScroll() {
    if (rulerFrame) return;
    rulerFrame = true;
    if (window.requestAnimationFrame) window.requestAnimationFrame(flushRulerScroll);
    else flushRulerScroll();
  }
  function flushRulerScroll() {
    rulerFrame = false;
    var view = rulerLayout, vp = rulerViewport;
    if (!view || vp.isConnected === false) return;
    if (view.target !== rulerScroll) {
      hideHover();  // 排帧后到落点前，鼠标可能又在旧坐标上触发了悬浮
      vp.scrollLeft = view.target;
      rulerScroll = vp.scrollLeft;
    }
    if (view.painted !== rulerScroll) paintRulerLabels(view);
  }
  document.addEventListener('scroll', function (e) {
    if (e.target !== rulerViewport || !rulerLayout) return;
    var left = rulerViewport.scrollLeft;
    if (left === rulerScroll) return;  // 自己平移或缩放产生的 scroll 回声
    rulerLayout.target = rulerScroll = left;
    editScrollLeft = 0;
    queueRulerScroll();
  }, true);
  function panRuler(vp, delta, mode) {
    var view = rulerLayout;
    if (!view || vp !== rulerViewport || !view.max) return;
    // 左栏定位等也能改变 scrollLeft，其原生通知可能还没送达。
    if (!rulerFrame && vp.scrollLeft !== rulerScroll) view.target = rulerScroll = vp.scrollLeft;
    var pixels = delta * (mode === 1 ? 16 : mode === 2 ? view.page : 1);
    var next = Math.max(0, Math.min(view.max, view.target + pixels));
    if (next === view.target && view.painted === rulerScroll) return;
    view.target = next;
    editScrollLeft = 0;
    queueRulerScroll();
  }
  function renderRuler(w, positioned) {
    var ruler = q('.tl-ruler', w), vp = q('.tl-vp', w);
    if (!ruler || !vp) return;
    var target = !positioned && vp === rulerViewport ? rulerTarget() : rulerScroll;
    if (vp !== rulerViewport && rulerResize) {
      rulerResize.disconnect();
      rulerResize.observe(vp);
    }
    rulerViewport = vp; activeRuler = ruler;
    var width = vp.getBoundingClientRect().width, full = ruler.getBoundingClientRect().width;
    if (!(width > 0 && full > 0)) { rulerLayout = null; return; }
    // Gradio 隐藏挂载时浏览器不接受 scrollLeft，等有布局再恢复一次。
    if (deferredScroll && deferredScroll.vp === vp) vp.scrollLeft = deferredScroll.left;
    deferredScroll = null;
    var d = dur(w), gaps = d > 0 ? Math.max(1, Math.floor(width / (104 * nleUiScale))) : 0;
    var scale = q('.tl-ruler-scale', ruler), view = rulerLayout;
    var build = !scale || scale.children.length !== gaps + 1;
    var page = vp.clientWidth, max = Math.max(0, vp.scrollWidth - page), offset = vp.scrollLeft;
    // 网页倍率改变后，保留横滚到的时间位置，而不是沿用旧视口的 CSS 像素数。
    if (!positioned && view && view.scale === scale && view.ui !== nleUiScale) {
      target = Math.min(max, target * full / view.full);
    }
    if (!build && view && view.ui === nleUiScale && view.scale === scale && view.width === width && view.full === full
        && view.d === d && view.max === max && offset === rulerScroll) return;
    // 刚好遇到改尺寸或局部换尺，不能丢掉已接收但还没来得及画的平移。
    if (target !== rulerScroll) { vp.scrollLeft = target; offset = vp.scrollLeft; }
    rulerScroll = offset;
    if (build) {
      scale = document.createElement('div');
      scale.className = 'tl-ruler-scale';
      for (var i = 0; i <= gaps; ++i) {
        var mark = document.createElement('div');
        mark.className = 'tl-tick' + (gaps && (i === 0 || i === gaps) ? ' tl-tick-major' : '');
        mark.style.left = (gaps ? 100 * i / gaps : 0) + '%';
        mark.appendChild(document.createElement('span'));
        scale.appendChild(mark);
      }
    }
    var pixels = Number(width.toFixed(3)) + 'px';
    if (scale.style.width !== pixels) scale.style.width = pixels;
    rulerLayout = {scale, width, full, d, gaps, max, page, target:offset, ui:nleUiScale};
    paintRulerLabels(rulerLayout);
    // 先在离线节点上填好读数，只产生一次挂载通知。
    if (build) ruler.replaceChildren(scale);
  }
  function paintRulerLabels(view) {
    var {scale, width, full, d, gaps, max} = view;
    view.painted = rulerScroll;
    // 视口和轨道实宽可含小数，滚动条极值则有取整误差；最右一格对齐片尾。
    var last = Math.max(0, full - width);
    var left = rulerScroll >= max ? last : Math.max(0, Math.min(rulerScroll, last));
    var start = d * left / full, end = left === last ? d : d * (left + width) / full;
    var step = gaps ? (end - start) / gaps : 0;
    var digits = step > 0 && step < .001 ? Math.min(9, Math.ceil(-Math.log10(step))) : 3;
    for (var j = 0; j <= gaps; ++j) {
      var label = scale.children[j].firstElementChild;
      var t = j === gaps ? end : start + step * j;
      var text = Number(t.toFixed(digits)) + 's';
      if (label.textContent === text) continue;
      // 直接改文字节点，不触发监听重挂的 childList。
      if (label.firstChild && label.firstChild.nodeType === 3) label.firstChild.data = text;
      else label.textContent = text;
    }
  }
  // ---------- 悬浮缩略图 ----------
  var hoverEl = null, hoverTimer, hoverSource, hoverFrame;
  function thumbsOf(w) {
    try { return JSON.parse(w.dataset.thumbs || '[]'); }
    catch (e) { return []; }
  }
  function showHover(x, y, src, label, at, w) {
    if (!hoverEl) {
      hoverEl = document.createElement('div');
      hoverEl.className = 'tl-hover';
      hoverEl.innerHTML = '<img alt=""><canvas width="320" height="180"></canvas><span></span>';
      document.body.appendChild(hoverEl);
    }
    var img = q('img', hoverEl), canvas = q('canvas', hoverEl), monitor = vid();
    var url = monitor && (monitor.currentSrc || monitor.src);
    if (hoverFrame && hoverFrame.w === w && hoverFrame.at === at && hoverFrame.url === url) return;
    clearTimeout(hoverTimer);
    var frame = hoverFrame = {w: w, at: at, url: url};
    if (src && img.dataset.file !== src) {
      img.dataset.file = src;
      img.src = '/gradio_api/file=' + src.split('/').map(encodeURIComponent).join('/');
    }
    q('span', hoverEl).textContent = label;
    img.style.display = src ? 'block' : 'none';
    canvas.style.display = 'none';
    hoverEl.style.display = src ? 'block' : 'none';
    hoverEl.style.left = Math.max(8 * nleUiScale, Math.min(innerWidth - 186 * nleUiScale, x - 86 * nleUiScale)) + 'px';
    // 缩略图始终在标尺上方，不能压住切片右上角的删除按钮或图钉。
    var ruler = q('.tl-ruler',w);
    var top = ruler && ruler.getBoundingClientRect ? ruler.getBoundingClientRect().top : y;
    hoverEl.style.top = Math.max(8 * nleUiScale, Math.min(y, top) - 145 * nleUiScale) + 'px';
    // 先给稀疏缩略图，指针停稳后才对独立的静音解码器 seek。主视频不动。
    if (!url || !monitor.readyState || Math.abs(monitor.duration - dur(w)) > .15) return;
    hoverTimer = setTimeout(function () {
      if (frame !== hoverFrame || !w.isConnected || monitor.currentSrc !== url) return;
      if (!hoverSource || hoverSource.src !== url) {
        if (hoverSource) { hoverSource.removeAttribute('src'); hoverSource.load(); }
        hoverSource = document.createElement('video');
        hoverSource.muted = true; hoverSource.preload = 'metadata'; hoverSource.src = url;
      }
      var player = hoverSource;
      var seekTo = Math.min(at, Math.max(0, monitor.duration - .0001));
      function paint() {
        if (frame !== hoverFrame || player.seeking || player.readyState < 2 || !w.isConnected
            || monitor.currentSrc !== url || Math.abs(player.currentTime - seekTo) > .001) return;
        var scale = Math.min(canvas.width / player.videoWidth, canvas.height / player.videoHeight);
        var width = player.videoWidth * scale, height = player.videoHeight * scale;
        var ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(player, (canvas.width - width) / 2, (canvas.height - height) / 2, width, height);
        img.style.display = 'none'; canvas.style.display = 'block'; hoverEl.style.display = 'block';
      }
      player.onseeked = player.onloadeddata = paint;
      if (player.currentTime === seekTo && player.readyState >= 2) paint();
      else player.currentTime = seekTo;
    }, 105);
  }
  function hideHover() {
    if (!hoverFrame) return;
    clearTimeout(hoverTimer); hoverFrame = null; hoverEl.style.display = 'none';
  }
  // Ctrl+A 只属于鼠标所在或最近点中的轨道和标尺。同轨重绘可延续点击，切轨或点到别处即清除。
  var timelineClick = '', timelineHover = '';
  function timelineZone(target) {
    var w = target && target.closest && target.closest('.tl-wrap');
    return w && (target.closest('.tl-track') || target.closest('.tl-ruler'))
      ? w.dataset.taskId + '|' + w.dataset.trackId : '';
  }
  function rememberTimeline(e) { timelineClick = timelineHover = timelineZone(e.target); }
  document.addEventListener('mousedown', rememberTimeline, true);
  document.addEventListener('click', rememberTimeline, true);
  document.addEventListener('focusin', function (e) { if (!timelineZone(e.target)) timelineClick = ''; }, true);
  document.addEventListener('mouseover', function (e) { timelineHover = timelineZone(e.target); }, true);
  document.addEventListener('mouseout', function (e) { timelineHover = timelineZone(e.relatedTarget); }, true);
  window.addEventListener('blur', function () { timelineClick = timelineHover = ''; });
  document.addEventListener('mousemove', function (e) {
    timelineHover = timelineZone(e.target);
    if ((drag && ['range', 'marquee', 'pin'].includes(drag.kind)) || q('.tl-menu')) {
      hideHover(); return;
    }
    // 包括切片、边缘和空白。用整条实际轨道的坐标，缩放、滚动后仍和刻度同源。
    var zone = drag ? drag.track : e.target.closest && e.target.closest('.tl-track, .tl-ruler');
    var w = drag ? drag.w : e.target.closest && e.target.closest('.tl-wrap');
    if (!zone || !w || !(dur(w) > 0)) { hideHover(); return; }
    var thumbs = thumbsOf(w);
    var t = x2t(e, w, zone), best = thumbs[0], bd = 1e18;
    for (var i = 0; i < thumbs.length; i++) {
      var dd = Math.abs(thumbs[i][0] - t);
      if (dd < bd) { bd = dd; best = thumbs[i]; }
    }
    if (best || vid()) showHover(e.clientX, e.clientY, best && best[1], tc(t, fps(w)), t, w);
  });
  document.addEventListener('mouseleave', hideHover, true);
  document.addEventListener('contextmenu', hideHover, true);
  document.addEventListener('wheel', hideHover, true);
  // 选中态上色：单选 .sel / 多选 .sel-set（build61 对比度两态）
  function paintSel(w) {
    var S = window.NLE, set = S.selSet || new Set(), n = set.size;
    qa('.tl-clip', w).forEach(function (c, j) {
      var on = set.has(j);
      c.classList.toggle('sel', on && n === 1);
      c.classList.toggle('sel-set', on && n > 1);
    });
  }
  function selectAllClips(w, repeat) {
    if (!w || w.dataset.track !== 'edit' || !w.dataset.taskId || !w.dataset.trackId || drag || editingLocked()
        || editorDialog || projectOp || restorePending || q('.pop-wrap:not(.pop-hidden)') || q('dialog[open]')) return false;
    var edl = edlOf(w);
    if (!Array.isArray(edl) || !edl.length || w !== wrap()) return false;
    if (!repeat) {
      var S = window.NLE;
      S.sel = S.kfSel = -1; S.selSet = new Set(edl.keys());
      paintSel(w);
      qa('.tl-kf', w).forEach(function (k) { k.classList.remove('sel'); });
      pushIdx(-1); // 同框选，单片也不打开可写卡片。选择不进历史、不改播放头。
    }
    return true;
  }
  function select(w, i, additive) {
    // 左键：选中/再点取消；Shift+左键：多选切换
    var S = window.NLE;
    S.selSet = S.selSet || new Set();
    if (additive) {
      if (S.selSet.has(i)) S.selSet.delete(i); else S.selSet.add(i);
      S.sel = S.selSet.size === 1 ? S.selSet.values().next().value : -1;
    } else if (S.selSet.size === 1 && S.selSet.has(i)) {
      S.selSet.clear(); S.sel = -1;          // 再点同一片段 → 取消选中
    } else {
      S.selSet = new Set([i]); S.sel = i;
    }
    S.kfSel = -1;
    paintSel(w);
    qa('.tl-kf', w).forEach(function (k) { k.classList.remove('sel'); });
    // 选择桥只更新状态和信息卡，不重绘时间轴；多选不留下可写的旧卡。
    pushIdx(S.sel);
  }
  function selectKf(w, i) {
    window.NLE.kfSel = i; window.NLE.sel = -1;
    window.NLE.selSet = new Set();
    qa('.tl-kf', w).forEach(function (k, j) {
      k.classList.toggle('sel', j === i);
    });
    qa('.tl-clip', w).forEach(function (c) {
      c.classList.remove('sel'); c.classList.remove('sel-set');
    });
    pushIdx(-1);                            // 选中关键帧时 EDL 不显示
  }
  // ---------- 右键菜单 ----------
  var menuEl = null;
  function hideMenu() { if (menuEl) { menuEl.remove(); menuEl = null; } }
  function mountMenu(x, y, html) {
    menuEl = document.createElement('div');
    menuEl.className = 'tl-menu';
    menuEl.innerHTML = html;
    document.body.appendChild(menuEl);
    // 菜单项数量随选区和切点变化，按实际尺寸避开视窗右边和下边。
    var rect = menuEl.getBoundingClientRect(), vp = document.documentElement;
    menuEl.style.left = Math.max(4, Math.min(x, vp.clientWidth - rect.width - 4)) + 'px';
    menuEl.style.top = Math.max(4, Math.min(y, vp.clientHeight - rect.height - 4)) + 'px';
  }
  window.addEventListener('resize', hideMenu);
  function canMerge() {
    return (window.NLE.selSet || new Set()).size >= 2;   // ≥2 即可，不限相邻
  }
  function validBounds(clip) {
    return clip && Number.isFinite(clip.start) && clip.start >= 0
      && Number.isFinite(clip.end) && clip.end > clip.start;
  }
  function physicalLine(p) {
    return p && '【固定属性】模糊程度：' + p.blur + ' · 画面运动：' + p.motion + ' · 镜头抖动：' + p.shake;
  }
  // 确认期间基础信息可能重挂整条时间轴。比较实际目标，不持有旧 DOM，也不把自动测量当成编辑。
  function dialogTarget(w) {
    if (!w || !w.dataset.taskId || !w.dataset.trackId) return '';
    var d = w.dataset, v = vid(), clips;
    try { clips = JSON.parse(q('.tl-data', w).textContent); } catch (e) { return ''; }
    if (!Array.isArray(clips) || !clips.every(validBounds)) return '';
    return JSON.stringify([d.taskId, d.trackId, d.track, d.trackIds, d.duration, d.fps, d.preview,
      v && v.currentSrc, v && v.src, recentEdit, selection(), kfOf(w), qa('.tl-pin', w).map(b => b.dataset.at),
      clips.map(function ({physical, reason, description, ...clip}) {
        var line = physicalLine(physical), a = manualBody(reason, line).trim(), b = manualBody(description, line).trim();
        return [clip, a && b && a !== b ? a + '\n' + b : b || a];
      })]);
  }
  function cardMatches(w, idx, clip, card) {
    return card && validBounds(clip) && w.dataset.track === 'edit'
        && w.dataset.taskId && w.dataset.trackId && card.dataset.idx === String(idx)
        && card.dataset.taskId === w.dataset.taskId && card.dataset.trackId === w.dataset.trackId
        && card.dataset.start && card.dataset.end
        && +card.dataset.start === clip.start && +card.dataset.end === clip.end;
  }
  function clipForm(w, idx, clip, source) {
    var card = q('#clip_info table.ci-tbl'), desc = q('#clip_info #ci_desc');
    if (!desc || !cardMatches(w, idx, clip, card)) return null;
    var fields = qa('select.ci-in.ci-tag[data-field]', card);
    var dims = qa('select.ci-in.ci-dim[data-dim]', card);
    var levels = qa('select.ci-in.ci-grade[data-grade]', card);
    if (source && source !== desc && !fields.includes(source)
        && !dims.includes(source) && !levels.includes(source)) return null;
    var tags = {}, scores = {};
    fields.forEach(function (el) { if (!el.disabled) tags[el.dataset.field] = el.value; });
    if (card.dataset.ratings === 'grades') {
      var grades = {}, keys = ['综合','完整性','主体可辨度','信息价值','画面表现'];
      levels.forEach(function (el) { if (!el.disabled) grades[el.dataset.grade] = el.value; });
      if (dims.length || levels.length !== keys.length || !keys.every(function (k) {
        return ['', '差', '比较差', '中等', '良好', '非常好'].includes(grades[k]);
      })) return null;
      return {tags: tags, grades: grades, desc: desc.value};
    }
    dims.forEach(function (el) { scores[el.dataset.dim] = Number(el.value); });  // 空档为 0
    return {tags: tags, scores: scores, desc: desc.value};
  }
  function hasAssessment(clip) {
    // 标题、空标签、手动片的四个 0 都不是已有评估；单个非空字段就要保护。
    return String(clip.description || clip.desc || '').trim() || String(clip.reason || '').trim()
      || Object.values(clip.grades || {}).some(Boolean)
      || clip.score > 0 || Object.values(clip.scores || {}).some(function (v) { return v > 0; })
      || Object.values(clip.tags || {}).some(function (v) { return typeof v === 'string' && v.trim(); });
  }
  function canAssess(w, idx, clip) {
    var set = window.NLE.selSet, cfg = q('#assess_cfg_btn');
    // 框选单片只有 selSet，sel 保持 -1；弹窗前后按同一份选区判定。
    return w.dataset.track === 'edit' && w.dataset.taskId && w.dataset.trackId
        && set.size === 1 && set.has(idx) && (window.NLE.sel === -1 || window.NLE.sel === idx)
        && validBounds(clip) && !frameWritePending()
        && cfg && !cfg.disabled && !processing();
  }
  function assessClip(w, idx, clip) {
    var latest = edlOf(w)?.[idx];
    if (editorDialog || projectOp || restorePending || !canAssess(w, idx, latest)
        || latest.start !== clip.start || latest.end !== clip.end
        || !q('#clip_assess textarea, #clip_assess input')) return;
    clip = latest;
    // 若输入框还没失焦，检查当前值；不能把刚才选中的另一片的信息卡当作本片。
    var form = clipForm(w, idx, clip);
    var hasContent = hasAssessment(clip) || pendingCardEdits.has(idx) || (form && hasAssessment(form));
    var scene = clip.physical || clip.grades || (form && form.grades);
    if (!hasContent) return submit(w);
    var target = dialogTarget(w);
    function fields(values, piece) {
      return values && JSON.stringify({...values, desc: manualBody(values.desc, physicalLine(piece.physical))});
    }
    var original = fields(form, clip);
    showEditorDialog({title:'重新评估切片 #' + (idx + 1) + '？', accept:'重新评估',
      message:scene ? '将替换分类和描述，保留物理标签和评分。'
                    : '将替换分类、评分和描述。'}, function (ok) {
      if (!ok) return;
      var live = wrap(), current = live && edlOf(live)?.[idx];
      if (!target || target !== dialogTarget(live) || projectOp || restorePending
          || editingLocked() || !canAssess(live, idx, current) || !q('#clip_assess textarea, #clip_assess input')
          || (form && original !== fields(clipForm(live, idx, current), current))) return;
      submit(live);
    });
    function submit(w) {
      // 不提交视频路径、不依赖 tl_idx，精确边界取自 EDL，撤销快照仅由成功回包提供。
      lastAssessTask = w.dataset.taskId;
      beginProcessing(lastAssessTask);
      push('clip_assess', scoped(w, {idx: idx, start: clip.start, end: clip.end}));
    }
  }
  // 图钉属于当前素材，选中态只属于当前轨。只传时间和目标标识，不接受浏览器给出的元数据。
  var framePending = null, stepQueue = [], pinScope = '', chosenPins = [], paintedPins;
  function frameWritePending() {
    return framePending && framePending.key === window.NLE.curTrack &&
           ['pin','unpin','move_pin','cut'].includes(framePending.op);
  }
  function frameClock(w, v) {
    return compMode(w) ? (window.NLE.dispT ?? comp2src(w, v.currentTime)) : v.currentTime;
  }
  function frameCommand(w, cmd, replay) {
    var v = vid();
    if (!w || (!replay && (!v || !dur(w))) || w !== wrap() || editingLocked() || projectOp || restorePending
        || !q('#frame_request textarea, #frame_request input')) return;
    if (framePending) {
      if (framePending.key === window.NLE.curTrack && framePending.op === 'step' &&
          (cmd.op === 'step' || cmd.op === 'pin') && stepQueue.length < 100) stepQueue.push(cmd);
      return;
    }
    if (!replay) v.pause();
    hideHover();
    if (cmd.op === 'step' || cmd.op === 'pin' || cmd.op === 'unpin') {
      cmd.time = cmd.time ?? frameClock(w,v);
      cmd.offset = cmd.offset || 0;
    }
    var payload = scoped(w, cmd);
    framePending = {n:bridgeSeq, op:cmd.op, key:window.NLE.curTrack, sent:Date.now(), replay:replay};
    if (cmd.op === 'move_pin' || cmd.op === 'move_pin_history') {
      framePending.moveFrom = cmd.from_at;
      framePending.moveTo = cmd.to_at;
      var vp = q('.tl-vp', w);
      editScrollLeft = vp ? vp.scrollLeft : 0;
    }
    if (replay) replay.removedAt = cmd.present ? null : cmd.time;
    else Object.assign(framePending, {v:v, src:v.currentSrc, from:frameClock(w,v)});
    try { push('frame_request', payload); }
    catch (err) {
      framePending = null; stepQueue = []; editScrollLeft = 0;
      showEditorDialog({title:'帧操作失败', message:'提交失败，请重试。'});
      return;
    }
    return framePending;
  }
  function paintPins(w) {
    paintedPins = w;
    var pins = qa('.tl-pin', w);
    // 纯重绘时保留配对对象；真实删除一枚才使已打开的确认失效。
    // 移动回包和 HTML 可能分两次到达，先保留原坐标，等 moved_to 确认后再迁移选中态。
    var pending = framePending && framePending.key === pinScope && framePending.moveFrom;
    var remaining = chosenPins.filter(t => t === pending || pins.some(b => Number(b.dataset.at) === t));
    if (remaining.length !== chosenPins.length) chosenPins = [];
    pins.forEach(function (b) {
      b.setAttribute('aria-pressed', String(chosenPins.includes(Number(b.dataset.at))));
    });
  }
  function forgetPin(w, at) {
    var i = chosenPins.indexOf(at);
    if (i < 0) return;
    chosenPins.splice(i, 1);
    if (w) paintPins(w);
  }
  function finishPinMove(w, p, result) {
    if (p.preview) resetPinPreview(p.preview);
    if (!w || p.key !== pinScope || (p.replay && window.NLE.mem[p.key] !== p.replay.owner)) return;
    if (result && result.ok === true && result.changed === true && !result.error && (!p.replay || result.moved_to === p.moveTo)
        && Number.isFinite(result.moved_to) && result.moved_to >= 0 && result.moved_to <= dur(w)) {
      var at = result.moved_to, i = chosenPins.indexOf(p.moveFrom);
      if (i >= 0) chosenPins[i] = at;
      // 回执先到时立即同步旧 DOM；不排序、不改 --pin，也不把预览位置写回历史。
      var pins = qa('.tl-pin', w);
      if (!pins.some(b => Number(b.dataset.at) === at)) pins.forEach(function (b) {
        if (Number(b.dataset.at) !== p.moveFrom) return;
        b.dataset.at = String(at); b.title = '图钉 · ' + at.toFixed(6) + ' 秒';
        if (b.style) b.style.left = (at / dur(w) * 100) + '%';
      });
    } else editScrollLeft = 0;
    paintPins(w);
  }
  function frameTick(w,v,busy) {
    if (drag && drag.kind === 'pin' && (busy || !livePinDrag(drag))) cancelPinDrag();
    if (pinScope !== window.NLE.curTrack || busy) {
      pinScope = window.NLE.curTrack; chosenPins = []; paintedPins = null;
    }
    if (w && paintedPins !== w && (w.dataset.trackIds || chosenPins.length)) paintPins(w);
    var p = framePending;
    if (!p) return;
    // 回放不依赖视频时钟；切换了项目或轨道也必须消费原请求的回执。
    if (Date.now()-p.sent > 60000 || (!p.replay &&
        (p.key !== window.NLE.curTrack || p.v !== v || !w || p.src !== v.currentSrc || busy))) {
      stepQueue = []; framePending = null;
      if (p.moveFrom != null) finishPinMove(w,p,null);
      return;
    }
    var box = q('#frame_reply textarea, #frame_reply input'), result;
    try { result = JSON.parse(box.value); } catch (e) { return; }
    if (!result || result.n !== p.n || (result.error && editorDialog)) return;
    framePending = null;
    if (p.moveFrom != null) finishPinMove(w,p,result);
    if (result.error) {
      stepQueue = [];
      if (p.key === window.NLE.curTrack) showEditorDialog({title:'帧操作失败', message:result.error});
      return;
    }
    if (p.replay) return finishPinHistory(w, p, result);
    if (p.op === 'move_pin') return;
    if (p.op === 'unpin') forgetPin(w, result.at);
    if (Number.isFinite(result.at) && v.paused && Math.abs(frameClock(w,v)-p.from)<.00001) {
      seek(presentationTime(result.at));
      if (stepQueue.length) frameCommand(w, Object.assign({time: result.at},stepQueue.shift()));
    } else stepQueue = [];
  }
  function choosePin(w, t, origin) {
    if (editorDialog || editingLocked() || projectOp || restorePending || framePending || w !== wrap()) return;
    if (pinScope !== window.NLE.curTrack) { pinScope = window.NLE.curTrack; chosenPins = []; }
    var pos = chosenPins.indexOf(t);
    if (pos >= 0) chosenPins = chosenPins.filter(x => x !== t);
    else if (chosenPins.length < 2) chosenPins.push(t);
    else return;
    paintPins(w);
    if (chosenPins.length !== 2) return;
    var selected = chosenPins, pair = selected.slice().sort((a,b)=>a-b), clips = edlOf(w);
    var target = dialogTarget(w), bounds = clips.map(c => [c.start, c.end]);
    var overlap = clips.filter(c=>c.start<pair[1] && c.end>pair[0]).length;
    var effect = overlap ? '与 ' + overlap + ' 个切片重叠，仅覆盖区间内的部分。' :
      w.dataset.track === 'src' ? '将新建剪辑轨。' : '不会覆盖已有切片。';
    function valid(live) {
      if (!target || target !== dialogTarget(live) || pinScope !== window.NLE.curTrack || editingLocked()
          || projectOp || restorePending || framePending || drag || !q('#frame_request textarea, #frame_request input')) return false;
      var pins = qa('.tl-pin', live).map(b => Number(b.dataset.at));
      return pair.every(at => pins.includes(at));
    }
    function finish(ok) {
      var live = wrap();
      if (selected !== chosenPins) return;
      chosenPins = [];
      if (live) {
        paintPins(live);
        if (!origin.isConnected && pinScope === window.NLE.curTrack) {
          var replacement = qa('.tl-pin', live).find(b => Number(b.dataset.at) === t);
          if (replacement) replacement.focus({preventScroll:true});
        }
      }
      if (ok && valid(live)) frameCommand(live, {op:'cut', pair:pair, bounds:bounds});
    }
    // 先让第二枚图钉也显示绿色；开窗和提交都重新核对目标。
    window.requestAnimationFrame(()=>window.requestAnimationFrame(function () {
      if (selected !== chosenPins) return;
      if (!valid(wrap())) return finish(false);
      showEditorDialog({title:'从图钉创建切片', origin:origin, accept:'创建切片',
        detail:pair[0].toFixed(6) + ' 秒　→　' + pair[1].toFixed(6) + ' 秒',
        message:effect + '可撤销。'}, finish);
    }));
  }
  // 两个三角共享同一精确时间。拖动只预览 left，不改 data-at、不选片、不 seek。
  var skipPinClick = false;
  function beginPinDrag(e, b) {
    if (e.button !== 0 || !Number.isFinite(e.clientX) || b.disabled || editorDialog || projectOp
        || restorePending || framePending || editingLocked() || chosenPins.length === 2) return;
    var w = b.closest('.tl-wrap'), at = Number(b.dataset.at), v = vid();
    if (!w || w !== wrap() || !v || !w.dataset.taskId || !w.dataset.trackId || !Number.isFinite(at)
        || at < 0 || !(dur(w) > at) || !Number.isFinite(dur(w)) || !q('#frame_request textarea, #frame_request input')) return;
    var track = q('.tl-track', w), pair = qa('.tl-pin', w).filter(p => Number(p.dataset.at) === at);
    if (!track || !track.getBoundingClientRect || pair.length !== 2 || !pair.includes(b) || !pair.every(p => p.style)) return;
    drag = {kind:'pin', w:w, key:window.NLE.curTrack, track:track, duration:dur(w), v:v, src:v.currentSrc,
            at:at, x0:e.clientX, y0:e.clientY, pair:pair, left:pair.map(p => p.style.left)};
  }
  function livePinDrag(g) {
    var w = g.w;
    return !framePending && !projectOp && !restorePending && !editorDialog && w === q('.tl-wrap')
        && g.key === w.dataset.taskId + '|' + w.dataset.trackId && g.duration === dur(w)
        && g.v === vid() && g.src === g.v.currentSrc && g.track === q('.tl-track', w)
        && g.pair.every(p => p.isConnected !== false && p.closest('.tl-wrap') === w && Number(p.dataset.at) === g.at);
  }
  function resetPinPreview(g) {
    g.pair.forEach(function (p,i) {
      delete p.dataset.dragging;
      if (Number(p.dataset.at) === g.at) p.style.left = g.left[i];
    });
  }
  function cancelPinDrag() {
    if (!drag || drag.kind !== 'pin') return;
    var g = drag; drag = null; skipPinClick = true;
    resetPinPreview(g);
  }
  function updatePinDrag(e, end) {
    var g = drag;
    if (!livePinDrag(g) || (!end && e.buttons != null && !(e.buttons & 1))
        || (end && e.button != null && e.button !== 0)) return cancelPinDrag();
    // 鼠标在窗口外松开、上下移出三角、拖回起点都不能顺带点选或配对建片。
    var x = end && e.clientX == null ? g.x : e.clientX;
    if (!Number.isFinite(x)) return cancelPinDrag();
    g.x = x;
    if (Math.abs(e.clientY - g.y0) > 3) skipPinClick = true;
    if (Math.abs(x - g.x0) <= 3) {
      if (g.moved) resetPinPreview(g);
      if (end) drag = null;
      return;
    }
    g.moved = skipPinClick = true;
    // 始终按整轨的新矩形定位（已含缩放、横向滚动），不按显示 FPS 舍入或限制跨钉。
    var r = g.track.getBoundingClientRect();
    if (!(r.width > 0) || !Number.isFinite(r.width) || !Number.isFinite(r.left)) return cancelPinDrag();
    var ratio = Math.max(0, Math.min(1, (x - r.left) / r.width));
    g.pair.forEach(function (p) { p.dataset.dragging = '1'; p.style.left = ratio * 100 + '%'; });
    if (!end) return;
    drag = null;
    var to = ratio * g.duration;
    var pending = to !== g.at && frameCommand(g.w, {op:'move_pin',from_at:g.at,to_at:to});
    if (pending) pending.preview = g;
    else resetPinPreview(g);
  }
  window.addEventListener('blur', cancelPinDrag);
  document.addEventListener('pointercancel', cancelPinDrag, true);
  document.addEventListener('visibilitychange', function () { if (document.hidden) cancelPinDrag(); });
  ['mousedown','mouseup','click','contextmenu'].forEach(function (type) {
    document.addEventListener(type, function(e) {
      var b = e.target.closest && e.target.closest('.tl-pin');
      if (type === 'mousedown') {
        cancelPinDrag();
        if (e.button === 0) skipPinClick = false;
      }
      if (type === 'mouseup' && drag && drag.kind === 'pin') {
        e.preventDefault(); e.stopImmediatePropagation(); updatePinDrag(e, true); return;
      }
      if (type === 'click' && skipPinClick && e.detail !== 0 && (b || (e.target.closest && e.target.closest('.tl-wrap')))) {
        skipPinClick = false; e.preventDefault(); e.stopImmediatePropagation(); return;
      }
      if (!b || drag) return;
      e.preventDefault();e.stopImmediatePropagation();
      if (type==='mousedown') {hideHover();hideMenu();beginPinDrag(e,b);return;}
      if (type==='mouseup') return;
      var w = b.closest('.tl-wrap'), at = Number(b.dataset.at);
      if (!w || w !== wrap() || editingLocked()) return;
      if (type==='click') {choosePin(w, at, b); return;}
      mountMenu(e.clientX,e.clientY,"<div class='tl-menu-item' data-m='unpin'>删除图钉</div>");
      menuEl.querySelector("[data-m='unpin']").addEventListener('click',function(){
        hideMenu(); frameCommand(w,{op:'unpin',time:at});
      });
    },true);
  });
  function showMenu(x, y, w, onClip, splitCtx, pinAt, inside) {
    var pinOption = !onClip && !editingLocked() && q('#frame_request textarea, #frame_request input') && Number.isFinite(pinAt)
      ? "<div class='tl-menu-item' data-m='pin'>添加图钉</div>" : '';
    var n = (window.NLE.selSet || new Set()).size;
    var html = '', clip, target;
    if (onClip) {
      if (splitCtx && !editingLocked()) {
        clip = edlOf(w)[splitCtx.idx];
        var v = vid();
        // 记录右键命中片，不取多选首片，也不在打开菜单时收缩选区。
        if (w.dataset.track === 'edit' && validBounds(clip) && v && typeof v.play === 'function') {
          target = sliceTarget(w, v, splitCtx.idx, clip);
          html += "<div class='tl-menu-item' data-m='play'>播放切片</div>";
        }
      }
      // 切分有距边缘 ≥2 帧的限制；评估只要求右键单选剪辑轨上的现有片段。
      if (clip && n === 1) {
        var f2 = 2 / fps(w);
        if (splitCtx.t - clip.start >= f2
                && clip.end - splitCtx.t >= f2) {
          html += "<div class='tl-menu-item' data-m='split'>切分切片</div>";
        }
      }
      if (n >= 1 && !editingLocked())
        html += "<div class='tl-menu-item' data-m='del'>删除切片</div>";
      if (canMerge() && !editingLocked())
        html += "<div class='tl-menu-item' data-m='merge'>合并切片</div>";
      if (clip && n === 1 && canAssess(w, splitCtx.idx, clip))
        html += "<div class='tl-menu-item' data-m='assess'>AI 评估</div>";
    } else {
      // 空白处可直接建片，标尺和切片上下的空隙也可放图钉。
      if (!editingLocked())
        html = (inside ? '' : "<div class='tl-menu-item' data-m='add'>添加切片</div>") + pinOption;
      else
        html = "<div class='tl-menu-item disabled'>处理中，稍后再切</div>";
    }
    if (!html) return;
    mountMenu(x, y, html);
    var menu = menuEl;
    menu.playTarget = target;
    var bind = function (m, fn) {
      var el = menuEl.querySelector("[data-m='" + m + "']");
      if (el) el.addEventListener('click', function () {
        if (w !== wrap() || menu !== menuEl) return;
        if (!editingLocked()) fn();
        hideMenu();
      });
    };
    bind('split', function () { doSplit(w, splitCtx.idx, splitCtx.t); });
    bind('assess', function () { assessClip(w, splitCtx.idx, clip); });
    bind('add', function () { createClipAtPlayhead(w); });
    if (pinOption) bind('pin', function () { frameCommand(w, {op:'pin', time:pinAt}); });
    bind('del', function () { delSet(w); });
    bind('merge', function () { doMerge(w); });
  }
  function doSplit(w, idx, t) {
    // 「切分切片」：以右键位置帧把切片切成两个，左段保持选中（可撤销）
    var S = window.NLE, edl = edlOf(w), f = fps(w);
    var c = edl[idx]; if (!c) return;
    t = snap(Math.min(Math.max(t, c.start + 2 / f), c.end - 2 / f), f);
    if (t - c.start < 1 / f || c.end - t < 1 / f) return;
    snapshot(w);
    var left = {start: c.start, end: t, title: c.title,
                reason: c.reason, scores: c.scores};
    var right = {start: t, end: c.end, title: c.title,
                 reason: c.reason, scores: c.scores};
    edl.splice(idx, 1, left, right);
    S.selSet = new Set([idx]); S.sel = idx;
    pushEdl(w, edl);
  }
  function doMerge(w) {
    var S = window.NLE;
    var set = Array.from(S.selSet).sort(function (a, b) { return a - b; });
    if (set.length < 2) return;
    var edl = edlOf(w);
    snapshot(w);                                   // 合并进撤销栈
    var first = set[0], last = set[set.length - 1];
    // 不限相邻：新切片 = [第一个.start, 最后一个.end]，吸收区间内全部切片
    edl[first] = {start: edl[first].start, end: edl[last].end,
                  title: '合并片段', reason: '', scores: null};
    edl.splice(first + 1, last - first);           // scores 全部置 null
    S.selSet = new Set([first]); S.sel = first;
    pushEdl(w, edl);
  }
  // ---------- 添加切片：右键菜单 / 工具栏✂，在播放头位置建最小切片 ----------
  function createClipAtPlayhead(w) {
    var v = vid(), d = dur(w), f = fps(w);
    if (!v || !(d > 0)) return;
    var minLen = Math.max(1, 2 / f);
    var edl = edlOf(w);
    edl.sort(function (x, y) { return x.start - y.start; });
    // 播放头落在现有切片内 → 顺移到其后第一个能放下的空隙（不重叠）
    // 双时间基：播成片时播放头读数是成片时间，先换算回源时间
    var ct = compMode(w) ? comp2src(w, v.currentTime) : v.currentTime;
    var a = snap(Math.min(ct, Math.max(0, d - 1 / f)), f);
    var b = Math.min(d, a + minLen);
    var i;
    for (i = 0; i < edl.length; i++) {
      if (b <= edl[i].start || a >= edl[i].end) continue;
      a = edl[i].end;
      b = Math.min(d, a + minLen);
    }
    if (b - a < 1 / f) {                     // 实在没空隙 → 提示
      pushIdx(-99);                          // 后端桥：clip_info 提示占满
      return;
    }
    snapshot(w);  // 确实有空位再记历史，不能挤掉已有动作或清空重做。
    // 源（默认）轨视图 edl=[] → 后端自动新建剪辑轨再放切片；剪辑轨 → 追加
    edl.push({start: a, end: b, title: '新片段', reason: '', scores: {}});
    edl.sort(function (x, y) { return x.start - y.start; });
    var idx = -1;
    for (i = 0; i < edl.length; i++)
      if (edl[i].start === a && edl[i].end === b) { idx = i; break; }
    window.NLE.sel = idx;
    window.NLE.selSet = new Set(idx >= 0 ? [idx] : []);
    // 不 pushIdx：后端 on_tl_edit 会把 sel 写进轨道，重渲染即带选中态，
    // 避免双桥事件竞态把选中态清掉
    pushEdl(w, edl);
  }
  // 轨道选项列右键：「删除轨道」（「默认」轨不弹菜单）
  function showTrackMenu(x, y, name) {
    if (window.NLE.busy) return;
    hideMenu();
    var w = wrap(), id = w && JSON.parse(w.dataset.trackIds || '{}')[name];
    mountMenu(x, y, (id ? "<div class='tl-menu-item' data-m='copytrack'>复制轨道</div>" : '') +
      "<div class='tl-menu-item' data-m='deltrack'>删除轨道</div>");
    if (id) menuEl.querySelector("[data-m='copytrack']").addEventListener('click', function () {
      hideMenu();frameCommand(w, {op:'copy',name:name,target:id});
    });
    menuEl.querySelector("[data-m='deltrack']").addEventListener('click',
      function () {
        if (!editingLocked()) push('track_del', name + '|' + Date.now());
        hideMenu();
      });   // 时间戳防同值去重吞事件
  }
  // 项目标签右键 → 「重命名」菜单（复用 .tl-menu；确认走 task_rename 桥）
  function showRenameMenu(x, y, tabEl) {
    mountMenu(x, y, "<div class='tl-menu-item' data-m='rename'>重命名</div>");
    menuEl.querySelector("[data-m='rename']").addEventListener('click',
      function () {
        hideMenu();
        window.NLE.taskRn = tabEl.dataset.task;
        var inp = q('#task_rename_input textarea, #task_rename_input input');
        if (inp) inp.value = (tabEl.childNodes[0].textContent || '').trim();
        popSet('task_rename_pop_wrap', true);
      });
  }
  // 片角按钮在拖边热区内。按下只记住命中目标，click 才提交，不先改变选区或 seek。
  var removeDown = null, removePending = new WeakMap();
  ['mousedown', 'mouseup', 'contextmenu', 'click'].forEach(function (type) {
    document.addEventListener(type, function (e) {
      var b = e.target.closest && e.target.closest('.tl-clip-remove');
      if (type === 'mousedown') removeDown = null;
      if (!b || drag) return;  // 从别处起拖时让原 mouseup 收尾
      e.preventDefault(); e.stopImmediatePropagation();
      if (type === 'mouseup' || type === 'contextmenu') return;
      hideMenu(); hideHover();
      var w = b.closest('.tl-wrap'), block = b.closest('.tl-clip');
      if (!w || !block || b.isConnected === false || w !== q('.tl-wrap') || w.dataset.track !== 'edit'
          || !w.dataset.taskId || !w.dataset.trackId || b.disabled || editingLocked()) return;
      var d = block.dataset, idx = Number(d.idx);
      var key = JSON.stringify([w.dataset.taskId, w.dataset.trackId, d.idx, d.start, d.end]);
      if (type === 'mousedown') {
        if (e.button === 0) removeDown = {button:b, w:w, key:key};
        return;
      }
      var down = removeDown;
      removeDown = null;
      if (e.detail > 1 || (e.detail && !down)
          || (down && (down.button !== b || down.w !== w || down.key !== key))) return;
      if (removePending.get(w) > Date.now() || !Number.isInteger(idx) || String(idx) !== d.idx || !d.start || !d.end
          || !q('#tl_edit textarea, #tl_edit input')) return;
      var edl = edlOf(w), clip = edl[idx];
      if (!validBounds(clip) || +d.start !== clip.start || +d.end !== clip.end) return;
      activateTimeline(w);
      snapshot(w);
      removePending.set(w, Date.now() + 5000);  // 旧 DOM 防连点；提交失败未重绘时允许重试
      edl.splice(idx, 1);
      // 新下标只和新 EDL 一起生效，避免回包前用它播放或高亮旧 DOM 上的相邻片。
      var kept = Array.from(window.NLE.selSet).filter(function (i) { return i !== idx; })
        .map(function (i) { return i > idx ? i - 1 : i; });
      pushEdl(w, edl, {sel: kept.length === 1 ? kept[0] : -1, selSet: kept});
    }, true);
  });
  document.addEventListener('contextmenu', function (e) {
    hideMenu();
    // 项目标签右键优先：弹「重命名」菜单
    var tabEl = e.target.closest && e.target.closest('.task-tab');
    if (tabEl) {
      e.preventDefault();
      showRenameMenu(e.clientX, e.clientY, tabEl);
      return;
    }
    // 轨道选项列右键：弹「删除轨道」菜单（默认轨除外）
    var trow = e.target.closest && e.target.closest('.tl-tracksel label');
    if (trow) {
      e.preventDefault();
      if (editingLocked()) {
        e.stopImmediatePropagation();
        hideMenu();
        return;
      }
      var tname = trow.dataset.trackName || (trow.textContent || '').trim();
      if (!tname || tname === '默认') return;
      showTrackMenu(e.clientX, e.clientY, tname);
      return;
    }
    var w = e.target.closest && e.target.closest('.tl-wrap');
    if (!w) return;
    var clip = e.target.closest('.tl-clip');
    if (clip) {
      // 同片、多选内、处理中也先停；挂载轨道可能恢复播放头，故在它之前暂停。
      var player = vid();
      if (player) player.pause();
    }
    activateTimeline(w);
    var onTrack = e.target.closest &&
      (e.target.closest('.tl-src') || e.target.closest('.tl-edit') || e.target.closest('.tl-ruler'));
    if (!onTrack) return;
    e.preventDefault();
    // 标准行为：右键点在 selSet 外的切片 → 先单选它；已在多选内则保持
    var splitCtx = null;
    if (clip) {
      var ci = parseInt(clip.dataset.idx, 10);
      if (!(window.NLE.selSet || new Set()).has(ci)) {
        window.NLE.selSet = new Set([ci]);
        window.NLE.sel = ci;
        paintSel(w);
        pushIdx(ci);
      }
      // 右键帧位置 → 播放头移动过去（切分点 = 此处）
      var tr0 = e.target.closest('.tl-edit')
             || e.target.closest('.tl-src');
      if (tr0) {
        seek(x2t(e, w, tr0));
        splitCtx = {idx: ci, t: x2t(e, w, tr0)};
      }
    }
    if (!clip) {
      // 空白区兜底：换算时间 t，若落在该轨任一切片 [start,end) 内
      //（切片间隙极小/缩放失真时点在缝上）→ 不出「添加切片」菜单
      var tt = x2t(e, w, onTrack), ed = edlOf(w), inClip = false;
      for (var ci = 0; ci < ed.length; ci++)
        if (tt >= ed[ci].start && tt < ed[ci].end) { inClip = true; break; }
      if (inClip && !q('#frame_request textarea, #frame_request input')) return;
      // 右键轨道空白：播放头跳到该帧——随后菜单「添加切片」即在
      // 红竖线处创建（用户要求与左键一致）
      seek(tt);
    }
    showMenu(e.clientX, e.clientY, w, !!clip, splitCtx, x2t(e,w,onTrack), !clip && inClip);
  });
""" + EDITOR_DIALOG_JS + PROJECT_JS + GALLERY_JS + r"""
  // 原生另存的服务端消息只追加到日志；同文不同 n 是不同操作，重挂回放不重复记。
  var fileNotices = new Set(), lastFileNotice = '';
  function receiveFileNotice() {
    var box = q('#file_notice textarea, #file_notice input');
    if (!box || !box.value || box.value === lastFileNotice || !q('#trace_log textarea')) return;
    lastFileNotice = box.value;
    var data;
    try { data = JSON.parse(lastFileNotice); } catch (err) { return; }
    if (!data || typeof data.n !== 'string' || !data.n || fileNotices.has(data.n) ||
        typeof data.message !== 'string' || !data.message.trim()) return;
    fileNotices.add(data.n);
    noteFile(data.message);
  }
  // 模型信箱按会话递增，快任务可能只收到末帧；重挂、迟到帧不重复记。
  var weightSeq = 0, weightPayload = '', weightDuringJob = [], weightLog = '', shownWeightError = null;
  function receiveWeightNotices() {
    // 矮屏时失败提示可能刚好在滚动区下方，只在首次出现时带出提示和官网入口。
    var failure = q('#general_pop_wrap:not(.pop-hidden) #weight_note .weight-error');
    if (failure !== shownWeightError) {
      shownWeightError = failure;
      if (failure && !document.activeElement?.matches?.('input, textarea'))
        failure.closest('#weight_note').scrollIntoView({block:'nearest', inline:'nearest'});
    }
    var box = q('#weight_notice textarea, #weight_notice input'), log = q('#trace_log textarea');
    if (!box || !log) return;
    // 同时有剪辑任务全量刷新日志时，补回本次任务快照之后的模型消息。
    if (weightLog && !log.value.startsWith(weightLog)) {
      noteFile(weightDuringJob.join('\n'));
      weightLog = log.value;
    }
    if (!window.NLE.logBusy) { weightDuringJob.length = 0; weightLog = ''; }
    if (!box.value || box.value === weightPayload) return;
    weightPayload = box.value;
    var rows;
    try { rows = JSON.parse(weightPayload); } catch (err) { return; }
    if (!Array.isArray(rows)) return;
    for (var row of rows) {
      if (!Array.isArray(row) || !Number.isSafeInteger(row[0]) || row[0] <= weightSeq ||
          typeof row[1] !== 'string' || !row[1].trim()) continue;
      weightSeq = row[0];
      noteFile(row[1]);
      if (window.NLE.logBusy) { weightDuringJob.push(row[1]); weightLog = log.value; }
    }
  }
  // 只在点击时决定保存方式。取消/失败也保留明确结果，不能在回包时重开或改走下载。
  var edlTarget = null, pickingEdl = false;
  async function chooseEdlTarget() {
    if (!window.showSaveFilePicker) return {browser:true};
    pickingEdl = true;
    try {
      return {handle:await window.showSaveFilePicker({
        suggestedName:nleSrcBase() + '_clip.json',
        types:[{description:'剪辑表 JSON', accept:{'application/json':['.json']}}]})};
    } catch (err) {
      noteFile(err.name === 'AbortError' ? '已取消保存剪辑表。' : '剪辑表保存失败，请重试。');
      return null;
    } finally { pickingEdl = false; }
  }
  async function saveEdl(choice, raw) {
    var target = await choice;
    if (!target) return;
    try {
      var payload = JSON.parse(raw);
      delete payload._nonce;  // 防去重尾缀不写入文件
      var text = JSON.stringify(payload, null, 2);
      if (target.browser) {
        var a = document.createElement('a');
        var url = URL.createObjectURL(new Blob([text], {type:'application/json'}));
        setTimeout(function () { URL.revokeObjectURL(url); }, 60000);
        a.href = url;
        a.download = (payload.video || 'export').replace(/\.[^.]+$/, '') + '.json';
        a.click();
        noteFile('剪辑表已交给浏览器下载。');
        return;
      }
      var writer = await target.handle.createWritable();
      await writer.write(text);
      await writer.close();
      noteFile('剪辑表已保存。');
    } catch (err) { noteFile('剪辑表保存失败，请重试。'); }
  }
  document.addEventListener('click', function (e) {
    // 视频下载链接（监视器右上↧ 等）
    var a = e.target.closest && e.target.closest('a[download]');
    if (a && a.href && !window.showSaveFilePicker && !window.NLE._dlHinted) {
      // 非安全上下文：原生下载放行，日志一次性提示换 localhost
      window.NLE._dlHinted = true;
      noteFile('无法选择保存位置，请用 localhost 打开。');
    }
    if (a && a.href && window.showSaveFilePicker) {
      var nm = nleSaveName(decodeURIComponent(
        (a.getAttribute('download') || a.href.split('/').pop() || 'video.mp4')
          .split('?')[0]) || 'video.mp4');
      e.preventDefault(); e.stopPropagation();
      // 先开保存框（gesture 内），再 fetch 内容写入
      window.showSaveFilePicker({suggestedName: nm,
          types: [{description: '视频', accept: {'video/mp4': ['.mp4']}}]})
        .then(function (fh) {
          return fetch(a.href).then(function (r) { return r.blob(); })
            .then(function (blob) {
              return fh.createWritable().then(function (wr) {
                return wr.write(blob).then(function () {
                  return wr.close(); });
              });
            });
        })
        .catch(function () {});
      return;
    }
    // gradio 的视频下载图标是 <button aria-label=Download>（不是
    // a[download]，build68 用户抓到点它没弹窗）——从同组件的
    // a.download-link 拿地址，同样走系统保存框
    var db = e.target.closest && e.target.closest('button[aria-label="Download"]');
    if (db && window.showSaveFilePicker) {
      var scope = db.closest('#nle_monitor') || document;
      var link2 = scope.querySelector('a.download-link[href]');
      var vurl = link2 ? link2.href
                       : ((scope.querySelector('video') || {}).src || '');
      if (vurl) {
        e.preventDefault(); e.stopPropagation();
        var nm2 = nleSaveName((link2 && link2.getAttribute('download')) ||
          decodeURIComponent(vurl.split('/').pop().split('?')[0]) || 'video.mp4');
        window.showSaveFilePicker({suggestedName: nm2,
            types: [{description: '视频', accept: {'video/mp4': ['.mp4']}}]})
          .then(function (fh) {
            return fetch(vurl).then(function (r) { return r.blob(); })
              .then(function (blob) {
                return fh.createWritable().then(function (wr) {
                  return wr.write(blob).then(function () {
                    return wr.close(); });
                });
              });
          })
          .catch(function () {});
        return;
      }
    }
    var eb = e.target.closest && e.target.closest('#export_btn');
    if (eb && !eb.disabled) {
      if (pickingEdl) { e.preventDefault(); e.stopImmediatePropagation(); return; }
      edlTarget = chooseEdlTarget();  // 同一点击继续交给 Gradio 生成 EDL
    }
  }, true);   // 捕获期：先于 gradio 自身的 click 处理
  // 下载只发送点击时的项目、轨道及边界签名。不借用监视器或上次渲染的 URL。
  var transfer = null;
  function videoAck(status) {
    noteFile(({saved:'所选轨道视频已保存。', sent:'已交给浏览器下载。',
               cancelled:'已取消保存视频。'})[status] || '视频保存失败，请重试。');
  }
  document.addEventListener('click', async function (e) {
    var btn = e.target.closest && e.target.closest('#download_track');
    if (!btn || btn.disabled || transfer || processing()) return;
    var w = wrap(), cuts = w && edlOf(w);
    if (!w || w.dataset.track !== 'edit' || !cuts.length) return;
    var job = transfer = {name:nleSaveName('compilation.mp4'),
        request:scoped(w,{bounds:cuts.map(function (c) {return [c.start,c.end];})})};
    btn.disabled = true;
    try {
      if (window.showSaveFilePicker) job.handle = await window.showSaveFilePicker({
        suggestedName:job.name, types:[{description:'MP4 视频',accept:{'video/mp4':['.mp4']}}]});
    } catch (err) {
      transfer = null; videoAck(err.name === 'AbortError' ? 'cancelled' : 'failed'); return;
    }
    job.rendering = true;
    beginProcessing(w.dataset.taskId);
    push('track_request', job.request);
  });
  window.NLE.receiveVideo = async function (file, request) {
    var job = transfer;
    if (!job || job.request !== request || job.writing) return [];
    job.writing = true;
    try {
      receiveFileNotice();  // .then 可能早于下一次轮询
      if (!file) return [];
      var expected = 'track-' + JSON.parse(request).n + '.mp4';
      var url = new URL(file.url, location.origin);
      if (url.origin !== location.origin || file.orig_name !== expected) throw Error('stale export');
      if (job.handle) {
        var response = await fetch(url, {redirect:'error'});
        if (!response.ok || !response.body) throw Error('video not available');
        await response.body.pipeTo(await job.handle.createWritable());
        videoAck('saved');
      } else {
        var a = document.createElement('a');
        a.href = url.href; a.download = job.name; a.click(); videoAck('sent');
      }
    } catch (err) { videoAck(err.name === 'AbortError' ? 'cancelled' : 'failed'); }
    finally { transfer = null; launchUntil = 0; }
    return [];
  };
  // 启动点击 → 服务器首帧 → 按钮复位。不能把轮询缓存当作事件发生时的锁。
  var busyTask = '', launchUntil = 0, lastAssessTask = '';
  function beginProcessing(taskId) {
    var log = q('#trace_log textarea');
    window.NLE.logSnap = log ? log.value : '';
    window.NLE.logBusy = true;
    window.NLE.priorStage = q('#agent_prog .ag-prog-txt');
    window.NLE.priorText = window.NLE.priorStage && window.NLE.priorStage.textContent;
    window.NLE.priorPercent = window.NLE.priorStage && window.NLE.priorStage.dataset.percent;
    busyTask = taskId;
    launchUntil = Date.now() + 5000;  // 提交失败、未出现 ⏳ 时也能自动释放
    setEditBusy(true);
    hideMenu();
  }
  function currentTaskId() {
    var w = q('.tl-wrap');
    return w && w.dataset.taskId || '';
  }
  function ownsProcessing() {
    var id = currentTaskId();
    return !busyTask || !id || busyTask === id;
  }
  function processing() {
    var running = !!((transfer && transfer.rendering) || (projectOp && projectOp.rendering));
    qa('button.btn-run, button.btn-gray-ghost, button#render_btn, #assess_cfg_btn').forEach(function (b) {
      var active = (b.textContent || '').trim().indexOf('⏳') === 0;
      if (b.classList && b.classList.contains('nle-running') !== active) {
        b.classList.toggle('nle-running', active);
        if (active) b.setAttribute('aria-busy', 'true');
        else b.removeAttribute('aria-busy');
      }
      if (active) {
        running = true;
        // 即使服务端的首帧晚于启动保护期到达，也不能把锁记到新切到的项目。
        if (b.id === 'assess_cfg_btn' && lastAssessTask) busyTask = lastAssessTask;
      }
    });
    if (running) {
      launchUntil = 0;  // 服务器已确认，之后以按钮复位（含失败路径）为准
      if (!busyTask) busyTask = currentTaskId();
      return true;
    }
    if (Date.now() < launchUntil) return true;
    busyTask = '';
    return false;
  }
  function editingLocked() {
    // 图钉操作由服务端确认入栈。短写未返回前不能抢先提交下一次本地快照。
    return (drag && drag.kind === 'pin') || frameWritePending() || ((processing() || window.NLE.busy) && ownsProcessing());
  }
  var lockedEditors = new WeakSet(), removeWrap;
  function setEditBusy(busyNow) {
    var w = q('.tl-wrap');
    if (removeWrap !== w || window.NLE.busy !== busyNow) {
      removeWrap = w;
      if (w) qa('.tl-clip-remove', w).forEach(function (b) {
        if (b.disabled !== busyNow) b.disabled = busyNow;
      });
    }
    window.NLE.busy = busyNow;
    qa('.tl-tracksel input[type="radio"]').forEach(function (input) {
      input.disabled = busyNow;
    });
    var addTrackButton = q('.tl-tracksel-box button');
    if (addTrackButton) addTrackButton.disabled = busyNow;
    qa('#clip_info input, #clip_info textarea, #clip_info select').forEach(function (el) {
      // 只解锁原来可编辑的控件，不能启用尚无场景时的占位项。
      if (busyNow && !el.disabled) { lockedEditors.add(el); el.disabled = true; }
      else if (!busyNow && lockedEditors.delete(el)) el.disabled = false;
    });
  }
  document.addEventListener('click', function (e) {
    var run = e.target.closest && e.target.closest('button.btn-run');
    var button = e.target.closest && e.target.closest('button');
    if (button && button.id === 'render_btn') run = button;
    if (run && e.isTrusted && !e.defaultPrevented && !run.disabled) {
      // 各处理入口共用一份启动锁；首帧前的连点也不能再交给 Gradio。
      if (frameWritePending() || processing()) {
        e.preventDefault(); e.stopImmediatePropagation(); return;
      }
      beginProcessing(currentTaskId());
      return;  // 不阻止 Gradio 收到启动点击
    }
    var trackLabel = e.target.closest && e.target.closest('.tl-tracksel label');
    var addTrack = e.target.closest && e.target.closest('.tl-tracksel-box button');
    var trackDelete = e.target.closest &&
      e.target.closest(".tl-menu-item[data-m='deltrack']");
    if (!trackLabel && !addTrack && !trackDelete) return;
    if (editingLocked()) {
      e.preventDefault();
      e.stopImmediatePropagation();
      hideMenu();
      return;
    }
    if (addTrack) {
      var addPlayer = vid();
      if (addPlayer) addPlayer.pause();
      return;
    }
    if (trackDelete || (e.target.closest && e.target.closest('.tl-track-x'))) return;
    var currentInput = q('.tl-tracksel input:checked');
    var currentLabel = currentInput && currentInput.closest('label');
    if (currentLabel !== trackLabel) {
      var trackPlayer = vid();
      if (trackPlayer) trackPlayer.pause();
    }
  }, true);
  document.addEventListener('click', function (e) {
    var menu = e.target.closest && e.target.closest('.tl-menu');
    if (!menu) hideMenu();
    else if (menu === menuEl && e.target.closest("[data-m='play']")) {
      hideMenu();
      if (!editingLocked()) playSlice(menu.playTarget);
      return;
    }
    // 项目标签 ✕ 关闭：确认弹窗（现有 modal 机制），确认 → task_del 桥
    var x = e.target.closest && e.target.closest('.task-x');
    if (x) {
      window.NLE.taskX = x.dataset.x;
      var msg = document.getElementById('task_del_msg');
      if (msg) msg.textContent = '「' + (x.dataset.name || '该项目')
        + '」的轨道和切片将一并删除，未保存的修改会丢失。';
      popSet('task_del_pop_wrap', true);
      return;   // 不落到 [data-task] 切换
    }
    if (e.target.closest && e.target.closest('#task_del_ok')) {
      popSet('task_del_pop_wrap', false);
      if (window.NLE.taskX)
        push('task_del', window.NLE.taskX + '|' + Date.now());
      // 时间戳防去重：删掉项目2再新建，新项目还叫 task2，
      // 同值 push 会被 gradio 当重复吞掉（build66 用户抓到删不掉）
      return;
    }
    if (e.target.closest && e.target.closest('#task_del_cancel')) {
      popSet('task_del_pop_wrap', false);
      return;
    }
    // 重命名确认/取消
    if (e.target.closest && e.target.closest('#task_rename_ok')) {
      popSet('task_rename_pop_wrap', false);
      var rin = q('#task_rename_input textarea, #task_rename_input input');
      var nm = rin ? rin.value.trim() : '';
      if (nm && window.NLE.taskRn)
        push('task_rename',
             JSON.stringify({id: window.NLE.taskRn, name: nm,
                             n: Date.now()}));   // 防同值去重
      return;
    }
    if (e.target.closest && e.target.closest('#task_rename_cancel')) {
      popSet('task_rename_pop_wrap', false);
      return;
    }
    // 标签页切换：点击任务标签 → 桥接 python 恢复该 Task 全部状态；
    // 切换项目默认暂停播放（用户要求）
    var tb = e.target.closest && e.target.closest('[data-task]');
    if (tb) {
      var vSw = vid();
      if (vSw && !vSw.paused) vSw.pause();
      // 不用旧 innerHTML 预填新轨：内容和外层的 task/track ID 必须同时更新。
      push('task_idx', tb.dataset.task);
    }
    // 项目栏「+」新增项目：task_add 桥
    var addTab = e.target.closest && e.target.closest('.task-add');
    if (addTab) { push('task_add', String(Date.now())); return; }
  });
  // 所有编辑轨共用：剪点稳定后异步核对。只上报边界，不上传媒体路径或测量结果。
  var manualView = {}, manualMarks = new Set(), manualFill = new WeakMap();
  function infoPiece(c) {
    return validBounds(c) && ['manual', 'preprocess', 'scene', 'ai'].includes(c.source);
  }
  function measured(c) {
    return c.physical && ['blur','motion','shake'].every(k => ['低','中','高','未知'].includes(c.physical[k]));
  }
  // 仅标记本次请求缺测的片，不向 EDL、表单或历史写入临时状态。
  function paintManual(w, edl, missing) {
    if (!missing && !manualMarks.size) return;
    var next = new Set(), S = window.NLE;
    if (missing) {
      qa('.tl-clip', w).forEach(function (el) {
        var d = el.dataset, i = Number(d.idx);
        if (missing.has(i) && d.idx === String(i) && d.start && d.end
            && +d.start === edl[i].start && +d.end === edl[i].end) next.add(el);
      });
      // galleryTick 已按当前轨与精确边界对齐按钮，复用节点时 idx 也会改变。
      qa('#clip_gallery .gallery-item').forEach(function (el) {
        var i = Number(el.dataset.idx);
        if (missing.has(i) && el.dataset.idx === String(i)) next.add(el);
      });
      var card = q('#clip_info table.ci-tbl');
      if (S.selSet.size === 1 && S.selSet.has(S.sel) && missing.has(S.sel)
          && cardMatches(w, S.sel, edl[S.sel], card)) next.add(card);
    }
    manualMarks.forEach(el => { if (!next.has(el)) delete el.dataset.analyzing; });
    next.forEach(el => { if (el.dataset.analyzing !== '1') el.dataset.analyzing = '1'; });
    manualMarks = next;
  }
  function manualTick(w, v, edl, busy) {
    if (busy || restorePending || !w || w.dataset.track !== 'edit' || !w.dataset.taskId || !w.dataset.trackId
        || !Array.isArray(edl) || !edl.length || !q('#manual_probe textarea, #manual_probe input')) {
      manualView = {}; paintManual(); return;
    }
    var now = Date.now(), S = window.NLE, media = v && (v.currentSrc || v.src);
    var node = q('.tl-data', w), raw = node && node.textContent;
    if (raw !== manualView.raw || S.curTrack !== manualView.track || media !== manualView.media) {
      var bounds = edl.every(infoPiece) ? edl.map(c => [c.start, c.end]) : null;
      var key = bounds && JSON.stringify([w.dataset.taskId, w.dataset.trackId, media, bounds,
        edl.map(c => [c.source, c.seg_ids])]);
      var missing = new Set();
      if (key) edl.forEach((c, i) => { if (!measured(c)) missing.add(i); });
      // 保留整轨后台校验；单片由有值变缺测也要重排。改描述不续期、不重发。
      if (key !== manualView.key || Array.from(missing).some(i => !manualView.missing.has(i)))
        manualView = {key, bounds, due: key ? now + 300 : 0};
      Object.assign(manualView, {raw, track: S.curTrack, media, missing});
    }
    var job = manualView;
    if (job.due && now >= job.due && !projectOp) {
      job.due = 0;
      var payload = scoped(w, {bounds: job.bounds});
      job.n = bridgeSeq; job.deadline = now + 120000;
      push('manual_probe', payload);
    }
    if (job.n && job.missing.size) {
      var box = q('#manual_ready textarea, #manual_ready input'), reply;
      // 正常回包仍是 UUID；仅处理当前请求的失败。断连、丢包或过期提交有最长等待期。
      if (box && box.value && box.value.startsWith('{')) {
        try { reply = JSON.parse(box.value); } catch (_) {}
      }
      if (now >= job.deadline || (reply && reply.failed === true && reply.n === job.n
          && reply.task_id === w.dataset.taskId && reply.track_id === w.dataset.trackId)) job.n = 0;
    }
    var waiting = job.n || (job.due && !projectOp);
    paintManual(w, edl, waiting && job.missing.size ? job.missing : null);
    var clip = edl[S.sel];
    if (S.selSet.size === 1 && S.selSet.has(S.sel) && infoPiece(clip) && measured(clip))
      syncManualCard(w, S.sel, clip);
  }
  function cardIdentity(card) {
    var {taskId, trackId, idx, start, end, ratings} = card.dataset;
    return JSON.stringify([taskId, trackId, idx, start, end, ratings]);
  }
  function manualBody(text, line) {
    return String(text || '').split(/\r?\n/).filter(part => part.trim() !== line).join('\n').replace(/\n+$/, '');
  }
  function syncManualCard(w, idx, clip) {
    var card = q('#clip_info table.ci-tbl'), desc = q('#clip_info #ci_desc'), p = clip.physical;
    if (!desc || !cardMatches(w, idx, clip, card) || card.dataset.ratings !== 'grades') return;
    ['blur','motion','shake'].forEach(function (key) {
      var td = q('.ci-physical[data-physical="' + key + '"] td', card);
      if (!td) return;
      if (td.dataset.level !== p[key]) td.dataset.level = p[key];
      // 保留条形指示器 span，只改它后面的文本节点。
      if (!td.lastChild) td.textContent = p[key];
      else if (td.lastChild.nodeType === 3 && td.lastChild.nodeValue !== p[key]) td.lastChild.nodeValue = p[key];
    });
    if (clip.source === 'preprocess' || document.activeElement === desc) return;
    var line = physicalLine(p);
    var prior = manualFill.get(desc), scope = cardIdentity(card);
    if (prior && prior.scope !== scope) prior = null;
    if (prior && prior.line === line && prior.value === desc.value) return;
    var body = manualBody(desc.value, line);
    if (prior && prior.line !== line) body = manualBody(body, prior.line);
    // 失焦到手编回包期间仍可能是草稿；只给服务端已确认的原文补行。
    if (desc.value !== desc.defaultValue) {
      var reason = manualBody(clip.reason, line).trim(), saved = manualBody(clip.description, line).trim();
      if (body.trim() !== (reason && saved && reason !== saved ? reason + '\n' + saved : saved || reason)) return;
    }
    var value = (body ? body + '\n' : '') + line;
    manualFill.set(desc, {scope, line, value});
    if (desc.value !== value) {
      var start = desc.selectionStart, end = desc.selectionEnd, direction = desc.selectionDirection;
      desc.value = value;
      if (desc.setSelectionRange) desc.setSelectionRange(start, end, direction);
    }
  }
  // Gradio 原位换表时会复用 dirty 控件；HTML 默认值已变，当前值却可能仍在旧索引。
  // 只看卡片内容：普通手编只回写时间轴，禁用控件、总分预览也不是服务端换表。
  var cardHost, cardScope, localTotal;
  function syncClipCard(changes) {
    var card = q('#clip_info table.ci-tbl'), desc = q('#clip_info #ci_desc');
    if (!card || !desc) return;
    var total = q('.ci-assess-total', card);
    if (changes && !changes.some(function (m) {
      if (m.target === total && total.textContent === localTotal) return false;
      var el = m.target.nodeType === 3 ? m.target.parentElement : m.target;
      if (el && el.closest && el.closest('.ci-physical')) return false;  // 固定行不是换表
      return card.contains(m.target) || desc.contains(m.target)
        || Array.from(m.addedNodes).some(function (node) { return node.contains(card) || node.contains(desc); });
    })) return;
    historyCard = null;
    qa('select.ci-in', card).forEach(function (el) {
      var marked = q('option[selected]', el);
      if (marked && el.value !== marked.value) el.value = marked.value;
    });
    var scope = cardIdentity(card);
    if (scope !== cardScope && cardHost) cardHost.scrollTop = 0;
    if ((scope !== cardScope || document.activeElement !== desc) && desc.value !== desc.defaultValue)
      desc.value = desc.defaultValue;
    cardScope = scope;
  }
  var cardObserver = typeof MutationObserver === 'function' ? new MutationObserver(syncClipCard) : null;
  function watchClipInfo() {
    var host = q('#clip_info');
    if (host === cardHost) return;
    cardObserver.disconnect();
    cardHost = host;
    if (!host) return;
    var card = q('#clip_info table.ci-tbl');
    cardScope = card && cardIdentity(card);
    cardObserver.observe(host, {subtree: true, childList: true, characterData: true,
      attributeFilter: ['selected','value','data-field','data-dim','data-grade','data-ratings','data-task-id','data-track-id',
                        'data-idx','data-start','data-end']});
  }
  if (cardObserver) {
    watchClipInfo();
    setInterval(watchClipInfo, 500);  // 组件整体重挂才换监听，不轮询或回填表单值
  }
  // 服务端负责总分、撤销快照和场景换表。这里只预览，不改 .tl-data 或重绘卡片。
  function previewTotal(scores) {
    if (!scores) return;
    var label = q('.ci-assess-total', q('#clip_info table.ci-tbl'));
    if (!label) return;
    var values = Object.values(scores), sum = values.reduce(function (a, b) { return a + b; }, 0);
    // 四个整数的均值小数只有 .00/.25/.50/.75；按 Python round(..., 1) 舍入到偶数。
    localTotal = '总分 ' + (values.includes(0) ? '—'
      : (Math.floor(sum / 4) + [0, 0.2, 0.5, 0.8][sum % 4]).toFixed(1));
    if (label.textContent !== localTotal) label.textContent = localTotal;
  }
  document.addEventListener('change', function (e) {
    var inEl = e.target.closest && e.target.closest('#clip_info .ci-in');
    // 表单在写队列回包后才记历史，不能丢弃图钉操作期间失焦的草稿。
    if (!inEl || inEl.disabled || ((processing() || window.NLE.busy) && ownsProcessing())) return;
    var w = wrap(), S = window.NLE, idx = S.sel;
    if (!w || idx < 0 || S.selSet.size !== 1 || !S.selSet.has(idx)) return;
    var clip = edlOf(w)[idx], form = clipForm(w, idx, clip, inEl);
    if (!form || !Object.hasOwn(form.tags, 'scene_type')) return;
    if (!form.grades && (Object.keys(form.scores).length !== 4
        || !['event', 'emotion', 'visual', 'completeness'].every(function (key) {
          var v = form.scores[key];
          return Number.isInteger(v) && v >= 0 && v <= 10;
        }))) return;
    historyCard = null;
    previewTotal(form.scores);
    if (hasAssessment(form)) pendingCardEdits.add(idx);
    else pendingCardEdits.delete(idx);
    // tl_html 回写会替换整个视口；保存手编时的位置，等新轨道恢复宽度再还原。
    var vp = q('.tl-vp', w);
    editScrollLeft = vp ? vp.scrollLeft : 0;
    push('clip_edit', scoped(w, {idx: idx, start: clip.start, end: clip.end, ...form}));
  });
  // ---------- 设置 modal：⚙ 开合 / ✕ 关闭 / 点遮罩（card 外）自动关闭 ----------
  // 通用、预处理、高级处理与单片评估共用 .pop-wrap 遮罩层和 .modal-card 内容卡。
  // 注意：gr.Group(elem_id=...) 会渲染出内外两层同 id 的 div，
  // 所有按 id 的操作必须同时作用于全部同 id 元素，否则内层永远隐藏。
  var settingsOrigin = null;
""" + HUB_JS + r"""
  // 切换服务商、切页或关闭设置时丢弃未确认的输入；不读值，也不触发 submit。
  window.NLE.clearKey = function (id) {
    var field = q('#' + id + ' input[type="password"]');
    if (!field) return;
    field.value = '';
    field.dispatchEvent(new Event('input', {bubbles:true}));
  };
  // 只记住此浏览器手动选择的模型标识。读设置不写回，也不触发安装。
  window.NLE.modelChoice = function (choice) {
    var key = 'highlight-agent.weight-model.v1', choices = ['mobile', 'viclip', 'wemm'];
    if (window.top !== window || !['localhost','127.0.0.1','[::1]'].includes(window.location?.hostname)) return null;
    try {
      if (arguments.length) {
        if (choices.includes(choice)) window.localStorage.setItem(key, choice);
      } else {
        var saved = window.localStorage.getItem(key);
        if (choices.includes(saved)) return saved;
      }
    } catch (_) {}  // 禁用本地存储时仍能正常检查和选择模型。
    return null;
  };
  function showPopup(id, show) {
    // Safari 点击按钮未必先转移焦点。先让当前数字框自然失焦，再隐藏面板。
    var field = document.activeElement;
    if (!show && settingsOrigin && field?.closest?.('.pop-wrap')?.id === id &&
        field.matches('input[type="number"], input[inputmode="decimal"], input[inputmode="numeric"], #undo_limit input'))
      field.blur();
    if (!show && id === 'general_pop_wrap') window.NLE.clearKey('assess_api_key');
    if (!show && id === 'route_pop_wrap') window.NLE.clearKey('advanced_api_key');
    document.querySelectorAll('#' + CSS.escape(id)).forEach(function (el) {
      el.classList.toggle('pop-hidden', !show);
    });
  }
  function popSet(id, show, keyboard) {
    showPopup(id, show);
    if (!settingsOrigin) return;
    if (!show) {
      if (keyboard) settingsOrigin?.focus({preventScroll:true});
      settingsOrigin = null;
      return;
    }
    if (id === 'general_pop_wrap') {
      // Only a newly arriving failure may scroll the open panel, not an old receipt.
      shownWeightError = q('#weight_note .weight-error');
      q('#weight_refresh')?.click();
    }
    if (keyboard) q('#' + id + ' .settings-nav [aria-pressed="true"]')?.focus({preventScroll:true});
    else if (settingsOrigin && document.activeElement === settingsOrigin) settingsOrigin.blur();
    function resetTop() {
      qa('#' + id + ':not(.pop-hidden) .modal-body').forEach(function (body) { body.scrollTop = 0; });
    }
    resetTop();
    window.requestAnimationFrame?.(resetTop);
  }
  function popToggle(id, keyboard) {
    var els = document.querySelectorAll('#' + CSS.escape(id));
    if (!els.length) return;
    popSet(id, els[0].classList.contains('pop-hidden'), keyboard);
  }
  document.addEventListener('click', function (e) {
    var gear = e.target.closest &&
      (e.target.closest('#route_cfg_btn')
       || e.target.closest('#prep_cfg_btn')
       || e.target.closest('#assess_cfg_btn'));
    if (gear) {
      if (!gear.disabled) {
        if (settingsHub.open(gear, e.detail === 0)) return;
        settingsOrigin = gear;
        // 保留总入口的历史 ID，右键切片评估使用通用面板中的同一份设置。
        popToggle(gear.id === 'assess_cfg_btn'
                  ? 'general_pop_wrap' : gear.id.replace('_cfg_btn', '_pop_wrap'), e.detail === 0);
      }
      return;
    }
    var tab = e.target.closest && e.target.closest('button[data-settings]');
    if (settingsOrigin && tab && tab.closest('.settings-nav')) {
      var from = tab.closest('.pop-wrap'), to = tab.dataset.settings + '_pop_wrap';
      if (!from || from.id === to || !qa('#' + CSS.escape(to)).length) return;
      showPopup(from.id, false);
      popSet(to, true, e.detail === 0);
      return;
    }
    var closeBtn = e.target.closest && e.target.closest('.pop-close');
    if (closeBtn) {
      var wc = closeBtn.closest('.pop-wrap');
      if (wc && wc.id) popSet(wc.id, false, e.detail === 0);
      return;
    }
    var wrap = e.target.closest && e.target.closest('.pop-wrap');
    if (wrap && !wrap.classList.contains('pop-hidden')
        && !(e.target.closest && e.target.closest('.modal-card'))) {
      if (wrap.id) popSet(wrap.id, false);   // 点遮罩 = 点外部
    }
  });
  function seek(t) {
    if (playingSlice) releaseSlice(!playingSlice.normal);
    // 双时间基：时间轴侧给出的都是源时间，播成片时换算成片时间再写入；
    // 换过视频后播放头归零、时间码跟新视频。
    // build52 修复：编译模式不吸附——播放头显示位置（dispT）精确跟随
    // 点击/拖动点（源时间轴任意位置），只有视频内容映射到前方切片缝
    var v = vid(); if (!v) return;
    var w = wrap();
    if (w && compMode(w)) {
      window.NLE.dispT = Math.max(0, Math.min(t, dur(w)));
      t = src2comp(w, t);
    } else {
      window.NLE.dispT = null;
    }
    v.currentTime = Math.max(0, t);
  }
  // 普通单选和「播放切片」共享媒体时钟、判停和循环保护；仅右键强制从头播。
  var playingSlice = null;
  // Chromium can truncate an exact rational seek to the preceding microsecond.
  // Move just inside the decoded frame, never move the stored cut or pin.
  function presentationTime(t, limit) {
    if (!(t > 0) || Number.isInteger(t)) return t;
    var safe = (Math.ceil(t * 1e6) + 1) / 1e6;
    return limit == null || safe < limit ? safe : t;
  }
  function clipFrames(w, idx, clip) {
    if (!w || !clip || w.dataset.preview !== '1') return null;
    var block = q('.tl-clip[data-idx="' + idx + '"]', w), d = block && block.dataset;
    if (!d || +d.start !== clip.start || +d.end !== clip.end) return null;
    if (d.noFrame === '1') return {empty:true};
    var first = +d.firstPts, last = +d.lastPts;
    if (!(first >= clip.start && first <= last && last < clip.end)) return null;
    return {first:presentationTime(first, clip.end), last:presentationTime(last, clip.end)};
  }
  function seekClipStart(w, idx, clip) {
    var bounds = clipFrames(w,idx,clip);
    if (bounds && bounds.empty) return false;
    seek(bounds ? bounds.first : clip.start);
    return true;
  }
  function sliceTarget(w, v, idx, clip) {
    return {w: w, v: v, src: v.currentSrc, url: v.src, preview: w.dataset.preview,
            task: w.dataset.taskId, track: w.dataset.trackId, idx: idx, clip: clip};
  }
  function sliceBounds(p) {
    var mapped = p.preview !== '1' && compMap(p.w).map[p.idx];
    var pts = clipFrames(p.w,p.idx,p.clip);
    if (pts && pts.empty) return false;
    p.start = mapped ? mapped.c : pts ? pts.first : p.clip.start;
    p.end = mapped ? mapped.c + mapped.len : p.clip.end;
    p.last = pts ? pts.last : Math.max(p.start, p.end - 1 / fps(p.w));
    return !Number.isFinite(p.v.duration) || p.start < p.v.duration;
  }
  function ownsPlayer(p) {
    return q('.tl-wrap') === p.w && p.w.dataset.taskId === p.task && p.w.dataset.trackId === p.track
      && vid() === p.v && p.v.currentSrc === p.src && p.v.src === p.url;
  }
  function liveSlice(p) {
    if (!p || !ownsPlayer(p) || p.w.dataset.track !== 'edit' || p.w.dataset.preview !== p.preview
        || !window.NLE.selSet.has(p.idx)) return false;
    var c = edlOf(p.w)[p.idx];
    return c && c.start === p.clip.start && c.end === p.clip.end;
  }
  function releaseSlice(stop) {
    var p = playingSlice, v = p.v;
    playingSlice = null;
    if (stop && !v.paused && ownsPlayer(p)) v.pause();
    if (p.loop) v.loop = true;
  }
  function checkSlice(p, frame) {
    if (playingSlice !== p) return;
    var v = p.v;
    // 倍速时一次 50ms 轮询可跨过整片。前台逐帧预判，轮询兜底且不设超时上界。
    var ahead = frame && !v.paused ? Math.min((p.end - p.start) / 2, (v.playbackRate || 1) / 60) : 0;
    var t = v.currentTime, done = !v.seeking && t + ahead >= p.end;
    // 进度事件晚到时媒体可能已自然停下，仍须把画面拉回片内；中途暂停不动位置。
    if (v.paused && !done) { releaseSlice(); return; }
    // 视频回卷或原生控制条跳出左边界时停止，容忍浏览器截到微秒。
    var before = !v.seeking && t + 1e-6 + Number.EPSILON * Math.max(1, t) < p.start;
    if (frame && !done && !before) return;  // 大 EDL 只在轮询或将要停播时复核
    if (!liveSlice(p) || window.NLE.selSet.size !== 1 || (p.normal && drag)) {
      releaseSlice(!p.normal);
    } else if (before) {
      if (p.normal) v.currentTime = p.start;
      else releaseSlice(true);
    } else if (done) {
      if (!v.paused) v.pause();
      v.currentTime = p.last;
      if (p.preview !== '1') window.NLE.dispT = p.clip.start + (p.last - p.start);
      releaseSlice();
    }
  }
  function guardSlice(p) {
    playingSlice = p;
    p.loop = p.v.loop;
    if (p.loop) p.v.loop = false;
    if (window.requestAnimationFrame) window.requestAnimationFrame(function watch() {
      checkSlice(p, true);
      if (playingSlice === p) window.requestAnimationFrame(watch);
    });
  }
  function guardSelection(w, v) {
    var set = window.NLE.selSet;
    // 只给有明确项目、轨道归属的播放接管回停；未绑定时不写入其他媒体的播放头。
    if (playingSlice || !w || !v || drag || set.size !== 1 || w.dataset.track !== 'edit'
        || !w.dataset.taskId || !w.dataset.trackId) return;
    var idx = set.values().next().value, clip = edlOf(w)[idx];
    if (!validBounds(clip)) return;
    var p = sliceTarget(w, v, idx, clip);
    p.normal = true;
    if (sliceBounds(p)) guardSlice(p);
    else { if (!v.paused) v.pause(); return false; }
  }
  function startPlayback(v) {
    var p = playingSlice, started = v.play();
    if (started && started.catch) started.catch(function () {
      if (p && playingSlice === p) releaseSlice(true);
    });
  }
  function playSlice(p) {
    if (!liveSlice(p) || !sliceBounds(p)) return;
    var S = window.NLE;
    if (S.selSet.size !== 1) select(p.w, p.idx);
    S.sel = p.idx; S.kfSel = -1;
    if (!seekClipStart(p.w,p.idx,p.clip)) return;
    guardSlice(p);
    startPlayback(p.v);
  }
  function togglePlayback(v) {
    if (v.paused) {
      if (guardSelection(wrap(), v) === false) return;
      startPlayback(v);
    } else v.pause();
  }
  // 原生播放不经过走带按钮；捕获非冒泡媒体事件，忽略缩略图解码器和旧监视器。
  document.addEventListener('play', function (e) {
    if (e.target === vid() && !e.target.paused) guardSelection(wrap(), e.target);
  }, true);
  ['timeupdate', 'pause', 'ended'].forEach(function (type) {
    document.addEventListener(type, function (e) {
      if (playingSlice && e.target === playingSlice.v) checkSlice(playingSlice, false);
    }, true);
  });
  function secStep(d) {
    // 秒级步进（build54：走带按钮/方向键都是 ±1s）；
    // 走 seek 保持双时间基映射一致（编译模式自动换算，不吸附）
    var v = vid(), w = wrap(); if (!v || !w) return;
    v.pause();
    seek(Math.min(Math.max(0, v.currentTime + d),
                  dur(w) || v.duration || 1e9));
  }
  // 删除统一入口（工具栏/右键/Delete 键）：kfSel 分支删关键帧保留，
  // 否则删全部选中切片 selSet（多选）——修 delSel 只删单选导致的
  // undo 恢复错位/碎片问题
  function delSet(w) {
    if (editingLocked() || w !== wrap()) return;
    if (window.NLE.kfSel >= 0) {             // 删除选中的关键帧
      snapshot(w);
      var kf = kfOf(w);
      if (window.NLE.kfSel < kf.length) kf.splice(window.NLE.kfSel, 1);
      window.NLE.kfSel = -1; pushKf(w, kf); return;
    }
    var S = window.NLE, edl = edlOf(w);
    var set = Array.from(S.selSet || []).filter(function (i) {
      return i >= 0 && i < edl.length;
    }).sort(function (a, b) { return b - a; });
    if (!set.length) return;
    snapshot(w);
    set.forEach(function (i) { edl.splice(i, 1); });
    S.sel = -1; S.selSet = new Set();
    pushEdl(w, edl);
  }
  // ---------- 拖拽（修剪/加点） ----------
  var drag = null;
  document.addEventListener('mousedown', function (e) {
    if (e.button !== 0) return;   // 右键/中键不动选中态（否则多选被塌缩）
    var w = e.target.closest && e.target.closest('.tl-wrap');
    if (!w) return;
    activateTimeline(w);
    var h = e.target.closest && e.target.closest('.tl-handle');
    var clip = e.target.closest && e.target.closest('.tl-clip');
    var kf = e.target.closest && e.target.closest('.tl-kf');
    // 处理中禁改切片（build69）：只允许选中/seek，拖边/shift建片/撤销
    // 全禁（菜单删除/合并在菜单构建处禁）
    if (clip) {
      var cr = clip.getBoundingClientRect();
      // 边缘热区 4px；最小切片（宽 <14px）两侧热区收缩，中间保留 ≥6px 选中区
      var hz = 4;
      if (cr.width < 14) hz = Math.max(0, (cr.width - 6) / 2);
      var rel = e.clientX - cr.left;
      if ((rel <= hz || rel >= cr.width - hz) && !editingLocked()) {
        snapshot(w);
        var edl = edlOf(w), i = parseInt(clip.dataset.idx, 10);
        drag = {kind: rel <= hz ? 'l' : 'r', w: w, i: i,
                clip: clip, edl: edl, track: q('.tl-edit', w)};
        select(w, i); e.preventDefault(); return;
      }
      // 中间区域一律 select（小切片不再被热区覆盖）；
      // 切到另一个切片时默认暂停播放（用户要求）
      var i2 = parseInt(clip.dataset.idx, 10);
      var vPause = vid();
      if (vPause && !vPause.paused && i2 !== window.NLE.sel) vPause.pause();
      select(w, i2, e.shiftKey);
      if (window.NLE.sel >= 0) seekClipStart(w,window.NLE.sel,edlOf(w)[window.NLE.sel]);
      return;
    }
    if (kf) {                                    // 选中关键帧（剪辑前轨）
      var ki = parseInt(kf.dataset.kf, 10);
      selectKf(w, ki);
      var pts = kfOf(w);
      if (ki < pts.length) seek(pts[ki]);
      return;
    }
    var track = e.target.closest && e.target.closest('.tl-track');
    var ruler = e.target.closest && e.target.closest('.tl-ruler');
    if (track || ruler) {
      var zone = track || ruler;
      if (track && e.shiftKey && !editingLocked()) {
        // shift+拖拽：拖出区间建切片（busy 禁建）
        var g = document.createElement('div');
        g.className = 'tl-ghost'; track.appendChild(g);
        drag = {kind: 'range', w: w, t0: x2t(e, w, zone), ghost: g,
                track: track, edl: edlOf(w)};
        e.preventDefault(); return;
      }
      // 切片选中播放（区间循环）期间点切片外（轨道空白/刻度尺）：
      // 停止播放并暂停在点击处
      var vv = vid();
      if (vv && !vv.paused && w.dataset.preview === '1') vv.pause();
      // build75：轨道空白与刻度尺统一为「点击 seek / 拖动框选」——
      // ①去掉 ruler 的 scrub 拖动（框选时红色播放头不应跟着移动）；
      // ②seek 延迟到 mouseup 且未拖动才执行（只有点击才移动播放头）；
      // ③框选矩形向上延伸 33px 覆盖刻度尺（与播放头同模式），
      //   从刻度尺或轨道任意位置起拖都生效，打通二者壁垒
      if (track || ruler) {
        var zone0 = track || ruler;
        // 刻度尺起拖时框选落在剪辑轨（无刻剪辑轨则回退首个轨道）
        var mTrack = track || q('.tl-edit', w) || q('.tl-track', w);
        window.NLE.sel = -1; window.NLE.selSet = new Set();
        qa('.tl-clip', w).forEach(function (c) {
          c.classList.remove('sel'); c.classList.remove('sel-set');
        });
        qa('.tl-kf', w).forEach(function (k) { k.classList.remove('sel'); });
        pushIdx(-1);                       // 信息卡回占位态
        drag = {kind: 'marquee', w: w, t0: x2t(e, w, zone0), x0: e.clientX,
                y0: e.clientY, seekT: x2t(e, w, zone0),
                track: mTrack, ghost: null, moved: false};
        e.preventDefault(); return;
      }
    }
  });
  document.addEventListener('mousemove', function (e) {
    if (!drag) return;
    if (drag.kind === 'pin') return updatePinDrag(e, false);
    var w = drag.w, f = fps(w), t = x2t(e, w, drag.track);
    var st = q('.tl-status .nle-tc2', w);
    if (st) st.textContent = tc(t, f);
    // build75：scrub 拖动已移除（刻度尺拖动=框选，不再连续 seek）
    if (drag.kind === 'range') {              // shift 拖区间：灰显预览
      var ra = Math.min(drag.t0, t), rb = Math.max(drag.t0, t);
      drag.ghost.style.left = (ra / dur(w) * 100) + '%';
      drag.ghost.style.width = ((rb - ra) / dur(w) * 100) + '%';
      return;
    }
    if (drag.kind === 'marquee') {            // 框选：琥珀虚线矩形
      // build76：二维橡皮筋——起点=鼠标按下点，纵向也跟随拖动，
      // 不再固定铺满「刻度尺+轨道」全高；横/纵任一方向超 3px 才算拖动
      if (!drag.moved
          && Math.abs(e.clientX - drag.x0) <= 3
          && Math.abs(e.clientY - drag.y0) <= 3) return;
      drag.moved = true;
      if (!drag.ghost) {                      // 首次真拖动才创建矩形
        drag.ghost = document.createElement('div');
        drag.ghost.className = 'tl-marquee';
        drag.track.appendChild(drag.ghost);
      }
      var mq0 = Math.min(drag.t0, t), mq1 = Math.max(drag.t0, t);
      drag.ghost.style.left = (mq0 / dur(w) * 100) + '%';
      drag.ghost.style.width = ((mq1 - mq0) / dur(w) * 100) + '%';
      // 纵向：以轨道为坐标基（track overflow-y:visible，可伸入上方刻度尺）
      var tr = drag.track.getBoundingClientRect();
      var mTop = Math.min(drag.y0, e.clientY) - tr.top;
      var mH = Math.abs(e.clientY - drag.y0);
      drag.ghost.style.top = mTop + 'px';
      drag.ghost.style.bottom = 'auto';
      drag.ghost.style.height = Math.max(mH, 6) + 'px';
      return;
    }
    if (false) {
    } else {
      var c = drag.edl[drag.i], d = dur(w);
      // 边界约束：左缘 ≥ 前一切片 end，右缘 ≤ 后一切片 start（保 ≥1 帧）
      var prevEnd = drag.i > 0 ? drag.edl[drag.i - 1].end : 0;
      var nextStart = drag.i < drag.edl.length - 1
          ? drag.edl[drag.i + 1].start : d;
      if (drag.kind === 'l') c.start = Math.min(
          Math.max(snap(t, f), prevEnd), c.end - 1 / f);
      else c.end = Math.max(Math.min(snap(t, f), nextStart),
                            c.start + 1 / f);
      c.start = Math.max(0, c.start); c.end = Math.min(d, c.end);
      drag.clip.style.left = (c.start / d * 100) + '%';
      drag.clip.style.width = ((c.end - c.start) / d * 100) + '%';
      drag.clip.dataset.start = c.start; drag.clip.dataset.end = c.end;
    }
  });
  document.addEventListener('mouseup', function () {
    if (!drag) return;
    hideHover();                 // trim/scrub 拖拽结束：缩略图关闭
    var w = drag.w, f = fps(w);
    if (w !== wrap() || (editingLocked() && drag.kind !== 'marquee')) {
      if (drag.ghost) drag.ghost.remove();
      drag = null;
      return;
    }
    if (drag.kind === 'marquee') {
      // 单击（未拖动）：这时才 seek——框选全程红色播放头不动（build75）
      if (!drag.moved || !drag.ghost) {
        seek(drag.seekT);
        drag = null; return;
      }
      var mg = drag.ghost;
      var ml = parseFloat(mg.style.left) / 100 * dur(w);
      var mw2 = parseFloat(mg.style.width) / 100 * dur(w);
      mg.remove();
      if (drag.moved && mw2 > 0.001) {
        var ed2 = edlOf(w);
        window.NLE.selSet = new Set();
        ed2.forEach(function (c, j) {
          if (c.start < ml + mw2 && c.end > ml) window.NLE.selSet.add(j);
        });
        window.NLE.sel = -1;   // 框选只进 selSet，不改单选 sel
        paintSel(w);
      }
    } else if (drag.kind === 'range') {
      // shift 拖区间建切片：<1 帧视为误触，不写历史
      var edl = drag.edl, ra = snap(drag.t0, f), rb = snap(
          parseFloat(drag.ghost.style.left) / 100 * dur(w)
          + parseFloat(drag.ghost.style.width) / 100 * dur(w), f);
      drag.ghost.remove();
      if (rb - ra >= 1 / f) {
        snapshot(w);
        edl.push({start: ra, end: rb, title: '新片段', reason: '',
                  scores: {}});
        edl.sort(function (x, y) { return x.start - y.start; });
        var ni = -1, i;
        for (i = 0; i < edl.length; i++)
          if (edl[i].start === ra && edl[i].end === rb) { ni = i; break; }
        window.NLE.sel = ni;
        window.NLE.selSet = new Set(ni >= 0 ? [ni] : []);
        pushEdl(w, edl);        // 默认轨视图 → 后端自动建剪辑轨
      }
    } else {
      pushEdl(w, drag.edl);   // 修剪完成 → python 规范化重渲染
    }
    drag = null;
  });
  // ---------- 工具栏 / 走带按钮 ----------
  document.addEventListener('click', function (e) {
    var b = e.target.closest && e.target.closest('[data-act]');
    if (!b) return;
    var act = b.dataset.act, w = wrap(), v = vid();
    // ↩↪ 文本编辑器语义：栈空时点击什么都不做（按钮已置灰）；
    // busy（处理中）禁改切片，撤销/重做一并禁
    if (act === 'undo') doUndo();
    else if (act === 'redo') doRedo();
    else if (act === 'select-all' && !b.disabled) selectAllClips(w);
    else if (act === 'add' && w && !editingLocked()) {
      createClipAtPlayhead(w);          // ＋：在播放头位置建最小切片
    }
    else if (act === 'speed') {
      // build83：1× → 2× → 3× → 1× 循环。此前 2× 时给按钮加 .on
      // 导致常亮被用户当成 bug——倍率只由按钮文字表达，不做激活高亮
      var v2 = vid();
      {
        var cur = window.NLE.rate || (v2 ? v2.playbackRate : 1) || 1;
        var next = cur < 1.5 ? 2 : (cur < 2.5 ? 3 : 1);
        window.NLE.rate = next;
        if (v2) v2.playbackRate = next;
        setSpeedLabel(b, next);
        b.classList.remove('on');
      }
    } else if (act === 'del' || act === 'del-row') {
      var dw2 = wrap(); if (dw2) delSet(dw2);
    }
    else if (act === 'zoom-in' || act === 'zoom-out') {
      if (w) zoomAt(w, window.NLE.zoom * (act === 'zoom-in' ? 1.5 : 1 / 1.5), e.clientX);
    }
    else if (act === 'zoom-reset') {          // 重置时间轴：zoom 回 1
      if (w) zoomAt(w, 1);
    } else if (act === 'pin' && w) { frameCommand(w, {op:'pin'}); }
    else if ((act === 'prev-frame' || act === 'next-frame') && w) {
      frameCommand(w, {op:'step',offset:act==='prev-frame' ? -1 : 1});
    } else if (act === 'prev') { secStep(-1); }
    else if (act === 'next') { secStep(1); }
    else if (act === 'play' && v) { togglePlayback(v); }
    else if (act === 'loop') {
      window.NLE.loop = !window.NLE.loop;
      b.classList.toggle('on', window.NLE.loop);
    }
  });
  // 浏览器写回百分数时会舍入；宽度统一到三位小数，避免 MutationObserver 无限重画标尺。
  function zoomWidth(z) { return Number((z * 100).toFixed(3)) + '%'; }
  function applyZoomWidth(w, z) {
    var width = zoomWidth(z);
    qa('.tl-ruler,.tl-track', w).forEach(function (el) {
      if (el.style.width !== width) el.style.width = width;
    });
  }
  function zoomAt(w, z, clientX) {
    var vp = q('.tl-vp', w), track = q('.tl-track', w);
    if (!vp || !track) return;
    z = Math.min(8, Math.max(1, z));
    if (zoomWidth(z) === '100%') z = 1;
    // 鼠标相对视口的像素偏移与其在整条轨道上的比例不同，尤其是已经平移后。
    var box = vp.getBoundingClientRect(), before = track.getBoundingClientRect();
    var x = Number.isFinite(clientX) ? Math.max(0, Math.min(box.width, clientX - box.left)) : box.width / 2;
    // 若同一帧先横滚后缩放，把待平移量计入鼠标锚点，不额外写一次滚动条。
    var pending = vp === rulerViewport ? rulerTarget() - rulerScroll : 0;
    var ratio = (box.left + x - before.left + pending) / before.width;
    window.NLE.zoom = z;
    applyZoomWidth(w, z);
    deferredScroll = null;
    vp.scrollLeft = z === 1 ? 0 : ratio * track.getBoundingClientRect().width - x;
    editScrollLeft = 0;
    renderRuler(w, true);
  }
  // 横滚或 Shift+纵滚只平移，斜向手势只取主轴；纵滚仍以鼠标为锚点缩放。
  document.addEventListener('wheel', function (e) {
    if (e.ctrlKey || e.metaKey) return;  // 浏览器页面缩放或触控板捏合，不是时间轴缩放。
    var vp = e.target.closest && e.target.closest('.tl-vp');
    if (!vp || e.defaultPrevented || editorDialog || projectOp || restorePending
        || q('.pop-wrap:not(.pop-hidden)') || q('dialog[open]')) return;
    var w = e.target.closest('.tl-wrap');
    if (!w || !(dur(w) > 0)) return;
    var mode = e.deltaMode, dx = e.deltaX || 0, dy = e.deltaY || 0;
    if ((!dx && !dy) || !Number.isFinite(dx) || !Number.isFinite(dy)) return;
    e.preventDefault();  // 到达边界或 1× 时也不能让浏览器接管前进/后退
    var pan = Math.abs(dx) >= Math.abs(dy) ? dx : e.shiftKey ? dy : 0;
    if (pan) panRuler(vp, pan, mode);
    else zoomAt(w, window.NLE.zoom * (dy < 0 ? 1.15 : 1 / 1.15), e.clientX);
  }, {passive: false});
  // ---------- zoom 保持（build71 用户：放大状态拖动切片后服务器重渲染
  // 把轨道宽度重置回 100%，缩放被莫名复原）——tl_html 任何重渲染后
  // 立即把 NLE.zoom 的宽度、滚动和刻度刷回新 DOM，缩放状态不丢 ----------
  function reapplyZoom() {
    var w = wrap();
    if (!w) return;
    var tr = q('.tl-track', w);
    if (!tr) return;
    // 保持与 project_ui 的恢复标识一致，另区分同一影片的不同项目。
    var ident = (w.dataset.duration || '') + '|'
                + (w.dataset.thumbs || '').slice(0, 160);
    var S = window.NLE, vp = q('.tl-vp', w);
    var restoring = restorePending && restorePending.mounted === w;
    if (!restoring && (S._tlIdent !== ident || (S._tlTask != null && S._tlTask !== w.dataset.taskId))) S.zoom = 1;
    S._tlIdent = ident; S._tlTask = w.dataset.taskId;
    var z = S.zoom || 1;
    var ruler = q('.tl-ruler', w), want = zoomWidth(z);
    var changed = tr.style.width !== want || vp !== rulerViewport;
    if (changed || (ruler && ruler.style.width !== want)) applyZoomWidth(w, z);
    if (vp && (changed || restoring)) {
      var left = z === 1 ? 0 : restoring ? restorePending.view.scroll : editScrollLeft || rulerTarget();
      vp.scrollLeft = left;
      deferredScroll = left && vp.clientWidth === 0 ? {vp:vp, left:left} : null;
      editScrollLeft = 0;
    }
    // 同宽也可能只替换了尺内的 0s 骨架；必须在恢复滚动之后刷新。
    renderRuler(w, changed || restoring);
  }
  var _zoomObs = null, zoomHost;
  function armZoomKeeper() {
    var host = q('#tl_container');
    if (host === zoomHost) return;
    if (_zoomObs) _zoomObs.disconnect();
    zoomHost = host;
    if (!host) return;
    if (typeof MutationObserver === 'function') {
      _zoomObs = new MutationObserver(function (records) {
        // 自己装入的格线、播放时间码及工具栏文字不代表时间轴重挂。
        if (!records || records.some(function (r) {
          if (r.target === activeRuler && rulerLayout && r.addedNodes?.[0] === rulerLayout.scale) return false;
          return !r.target.closest('.tl-status, .tl-toolbar');
        })) reapplyZoom();
      });
      _zoomObs.observe(host, {childList: true, subtree: true, attributes: true,
                              attributeFilter: ['data-duration', 'data-thumbs', 'data-task-id']});
    }
    var w = q('.tl-wrap');
    if (w && q('.tl-ruler', w)) reapplyZoom();
  }
  armZoomKeeper();
  setInterval(armZoomKeeper, 2000);   // gradio 整体重挂后重新接管
  // ---------- 走带按钮注入 gradio 视频组件原生控制条（.controls .inner） ----------
  // 插入位置：原生 play-pause 按钮之后、原生 .time 时间栏之前
  //（最终顺序：原生播放 │ 上一帧 下一帧 │ 原生时间栏 │ 进度条 │ 音量 │ 全屏）
  function setSpeedLabel(button, rate) {
    var label = rate + '×', title = '播放速度 ' + label;
    if (button.textContent !== label) button.textContent = label;
    if (button.title !== title) {
      button.title = title;
      button.setAttribute('aria-label', title);
    }
  }
  function injectTc() {
    var mon = document.getElementById('nle_monitor'); if (!mon) return;
    var inner = mon.querySelector('.controls .inner')
             || mon.querySelector('.inner');
    if (!inner || inner.querySelector('.nle-tc-bar')) return;
    var bar = document.createElement('div');
    bar.className = 'nle-tc-bar';
    bar.innerHTML = window.NLE_TC_HTML;
    var timeEl = inner.querySelector('.time');
    if (timeEl) { inner.insertBefore(bar, timeEl); return; }
    var playBtn = inner.querySelector('button');     // 兜底：首个按钮之后
    if (playBtn && playBtn.nextSibling)
      inner.insertBefore(bar, playBtn.nextSibling);
    else inner.appendChild(bar);
  }
  setInterval(injectTc, 500);   // gradio 重建控制条 DOM 后自动补注入
  // ---------- 可编辑时间码（build76） ----------
  // 绘制循环只更新 value（编辑中不打扰）；提交在 Enter/失焦，超范围钳制
  function updTc(tCur, tTotal, f) {
    var inp = q('.nle-tc-in'), dspan = q('.nle-tc-dur');
    if (dspan) dspan.textContent = tc(tTotal, f);
    if (inp && document.activeElement !== inp) inp.value = tc(tCur, f);
  }
  function parseTcInput(s, f) {
    s = (s || '').trim();
    if (!s) return null;
    if (/^\d+(\.\d+)?$/.test(s)) return parseFloat(s);   // 纯秒数
    if (!/^[\d:.]+$/.test(s)) return null;
    var p = s.split(':').map(Number);
    if (p.some(isNaN)) return null;
    if (p.length === 2) return p[0] * 60 + p[1];                       // mm:ss
    if (p.length === 3) return p[0] * 3600 + p[1] * 60 + p[2];         // hh:mm:ss
    if (p.length === 4) return p[0] * 3600 + p[1] * 60 + p[2] + p[3] / f;
    return null;
  }
  function commitTc(inp) {
    var w = wrap(), v = vid();
    if (!w || !v) return;
    var f = fps(w);
    var t = parseTcInput(inp.value, f);
    if (t == null) {                   // 非法输入：回显当前时间
      inp.value = tc(compMode(w) ? comp2src(w, v.currentTime)
                                 : v.currentTime, f);
      return;
    }
    var d = dur(w) || v.duration || 0;
    v.pause();                           // 精确跳转后暂停（用户要求）
    seek(Math.max(0, Math.min(t, d)));   // 超范围自动 clip 到 [0, d]
    inp.blur();
  }
  document.addEventListener('keydown', function (e) {
    var inp = e.target.closest && e.target.closest('.nle-tc-in');
    if (!inp) return;
    if (e.key === 'Enter') { commitTc(inp); e.preventDefault(); }
    else if (e.key === 'Escape') {     // 取消编辑：不 seek，交还绘制循环
      inp.dataset.cancel = '1'; inp.blur(); e.preventDefault(); }
    e.stopPropagation();               // 数字/冒号不触发全局快捷键
  });
  document.addEventListener('focusout', function (e) {
    var inp = e.target.closest && e.target.closest('.nle-tc-in');
    if (!inp) return;
    if (inp.dataset.cancel) { delete inp.dataset.cancel; return; }
    commitTc(inp);
  });
  // Gradio 给同一组的 radio 分配了不同的 name。为设置单选组补方向键；
  // 交给原生 click 触发既有 input 保存和显隐逻辑，不直接写 checked。
  function stepSettingRadio(e, popup) {
    var t = e.target;
    if (!t || t.tagName !== 'INPUT' || t.type !== 'radio' || e.defaultPrevented ||
        e.isComposing || e.ctrlKey || e.altKey || e.metaKey || e.shiftKey) return;
    var key = e.key || e.code;
    var step = key === 'ArrowRight' || key === 'ArrowDown' ? 1 :
               key === 'ArrowLeft' || key === 'ArrowUp' ? -1 : 0;
    if (!step) return;
    var group = t.closest('#assess_mode, #merge_encoder, #advanced_mode');
    if (!group || !popup.contains(group)) return;
    var options = qa('input[type="radio"]', group).filter(function (input) {
      return !input.disabled && !input.closest('[aria-disabled="true"], [hidden], [inert]') &&
             input.getClientRects().length && (!input.checkVisibility || input.checkVisibility({visibilityProperty: true}));
    });
    var i = options.indexOf(t);
    if (i < 0) return;
    e.preventDefault(); e.stopImmediatePropagation();
    if (options.length < 2) return;
    var next = options[(i + step + options.length) % options.length];
    next.focus();
    next.click();
  }
  // ---------- 快捷键（撤销重做 / 秒级步进 / 空格暂停 / Delete） ----------
  function textTarget(t, selectingClips) {
    // 切轨后 radio 仍可持有焦点；它没有待全选的文本。其他快捷键仍按原规则避开表单。
    if (selectingClips && t && t.type === 'radio' && t.closest && t.closest('.tl-tracksel')) return false;
    return t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT'
              || t.tagName === 'OPTION' || t.isContentEditable);
  }
  // document 捕获阶段一次挂好：gradio 组件派发的 keydown 也能收到
  //（实测 composed 冒泡验证通过；去掉 gradio-app 重试等待）
  function bindKeys() {
    document.addEventListener('keydown', function (e) {
    var t = e.target;
    if (drag && drag.kind === 'pin' && (e.key === 'Escape' || e.code === 'Escape')) {
      cancelPinDrag(); e.preventDefault(); e.stopImmediatePropagation(); return;
    }
    if (editorDialog) {
      // Tab、Esc 和按钮的 Enter / 空格交还原生 dialog；不让快捷键穿透或触发浏览器保存。
      e.stopImmediatePropagation();
      if (((e.ctrlKey || e.metaKey) && (['KeyS','KeyZ','KeyY'].includes(e.code) || /^[szy]$/i.test(e.key))) ||
          (e.code === 'Space' && (!t || t.tagName !== 'BUTTON'))) e.preventDefault();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && !e.isComposing &&
        (e.code === 'KeyS' || (e.key || '').toLowerCase() === 's')) {
      e.preventDefault(); e.stopImmediatePropagation();
      if (!e.repeat && !projectOp && !q('.pop-wrap:not(.pop-hidden)')) showFileDialog('save', q('#save_project'));
      return;
    }
    if (projectOp || restorePending) return;
    // 遮罩激活时，焦点即使还在齿轮按钮或落到 body，也不操作背后的时间轴。
    var popup = q('.pop-wrap:not(.pop-hidden)');
    if (popup) {
      if (settingsHub.key(e, popup)) return;
      if (e.key === 'Escape' && !e.isComposing) {
        // 展开的下拉先自行关闭；质量筛选的折叠栏也有 aria-expanded，但不应拦截 Esc。
        if (!q('[role="combobox"][aria-expanded="true"], [aria-haspopup="listbox"][aria-expanded="true"]', popup)) {
          if (settingsOrigin) { e.preventDefault(); e.stopImmediatePropagation(); }
          popSet(popup.id, false, true);
        }
      } else stepSettingRadio(e, popup);
      return;
    }
    if (e.code === 'Space' && t && (['prep_cfg_btn', 'route_cfg_btn', 'assess_cfg_btn'].includes(t.id)
        || (t.closest && t.closest('.tl-clip-remove')))) return;
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && !e.isComposing && !e.defaultPrevented
        && (e.code === 'KeyA' || (e.key || '').toLowerCase() === 'a')) {
      var w = q('.tl-wrap');
      if (!w || menuEl || textTarget(t, true) || textTarget(document.activeElement, true)) return;
      var key = w.dataset.taskId + '|' + w.dataset.trackId;
      if ((timelineHover === key || timelineClick === key || timelineZone(t) === key)
          && selectAllClips(w, e.repeat)) { e.preventDefault(); e.stopImmediatePropagation(); }
      return;
    }
    if (textTarget(t)) return;
    var editingKey = ((e.ctrlKey || e.metaKey) && (e.code === 'KeyZ' || e.code === 'KeyY'))
                  || e.code === 'Delete' || e.code === 'Backspace';
    if (editingKey && editingLocked()) {
      e.preventDefault(); e.stopImmediatePropagation(); return;
    }
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.code === 'KeyZ') {
      doUndo(); e.preventDefault();
    } else if (((e.ctrlKey || e.metaKey) && e.shiftKey && e.code === 'KeyZ')
               || ((e.ctrlKey || e.metaKey) && e.code === 'KeyY')) {
      doRedo(); e.preventDefault();
    } else if (e.code === 'Space') {
      var v = vid(); if (v) { togglePlayback(v); e.preventDefault(); }
    } else if (e.code === 'ArrowLeft') { secStep(-1); e.preventDefault(); }
    else if (e.code === 'ArrowRight') { secStep(1); e.preventDefault(); }
    else if (e.code === 'Delete' || e.code === 'Backspace') {
      var dw3 = wrap(); if (dw3) delSet(dw3);
    }
    }, true);
  }
  bindKeys();
  // ---------- 播放头 / 时间码 / 跳过被删区间 / 自动滚动 ----------
  setInterval(function () {
    projectTick();
    receiveFileNotice();
    // Trace 自动滚动：仅在内容实际新增、且用户没上翻（距底 ≤40px）
    // 时才跟随到底；用户上翻查看历史时不强拉
    var tl = q('#trace_log textarea');
    if (tl) {
      var len = tl.value.length;
      if (len !== window.NLE._traceLen) {
        var nearBottom =
          tl.scrollHeight - tl.scrollTop - tl.clientHeight <= 40;
        if (nearBottom || window.NLE._traceLen === undefined)
          tl.scrollTop = tl.scrollHeight;
        window.NLE._traceLen = len;
      }
    }
    // 点击和回包一一消费；没有对应点击的旧回包不能触发保存。
    var eo = q('#edl_out textarea, #edl_out input');
    if (eo && eo.value) {
      if (edlTarget) saveEdl(edlTarget, eo.value);
      edlTarget = null;
      eo.value = '';
      eo.dispatchEvent(new Event('input', {bubbles: true}));
    }
    var running = processing(), busyNow = running && ownsProcessing();
    setEditBusy(busyNow);
    var w = wrap(), v = vid();
    receiveHistory();
    frameTick(w,v,busyNow);
    var allBtn = q(".tl-btn[data-act='select-all']"), edl = w && edlOf(w);
    galleryTick(w, v, edl || []);
    manualTick(w, v, edl, busyNow);
    if (allBtn) allBtn.disabled = !w || w.dataset.track !== 'edit' || !w.dataset.taskId || !w.dataset.trackId
        || !Array.isArray(edl) || !edl.length || busyNow || !!frameWritePending();
    if (v && !v.paused && !playingSlice) guardSelection(w, v);
    if (playingSlice) checkSlice(playingSlice, false);
    if (!w) { receiveWeightNotices(); return; }
    // build83：倍率状态跨 gradio 重渲染/换源保持；按钮只显示倍率不常亮
    if (window.NLE.rate) {
      if (v && Math.abs((v.playbackRate || 1) - window.NLE.rate) > 0.01)
        v.playbackRate = window.NLE.rate;
      var sb = q(".tl-btn[data-act='speed']");
      if (sb) setSpeedLabel(sb, window.NLE.rate);
    }
    var delBtn = q(".tl-btn[data-act='del']");
    if (delBtn) delBtn.disabled = busyNow || !!frameWritePending() || (!window.NLE.selSet.size && window.NLE.kfSel < 0);
    // 工具栏已挪出 tl-wrap（独立组件横跨全宽）——按 document 查
    var undoBtn = q(".tl-btn[data-act='undo']");
    var redoBtn = q(".tl-btn[data-act='redo']");
    var canUndo = !busyNow && !framePending && window.NLE.undo.length > 0;
    var canRedo = !busyNow && !framePending && window.NLE.redo.length > 0;
    if (undoBtn && undoBtn.disabled === canUndo) undoBtn.disabled = !canUndo;
    if (redoBtn && redoBtn.disabled === canRedo) redoBtn.disabled = !canRedo;
    // 轨道选项 hover × 删除钮（build71）：给每个轨道 label 记录原名
    // （dataset.trackName 供右键菜单取名，避免 × 混入文本），
    // 非「默认」轨追加 ×；× 点击走 track_del 桥，删除可 ↩ 撤销
    qa('.tl-tracksel label').forEach(function (lb) {
      if (!lb.dataset.trackName)
        lb.dataset.trackName = (lb.textContent || '').trim();
      var nm = lb.dataset.trackName;
      if (!nm || nm === '默认' || lb.querySelector('.tl-track-x')) return;
      var x = document.createElement('span');
      x.className = 'tl-track-x';
      x.textContent = '×';
      x.title = '删除轨道（可撤销）';
      x.setAttribute('aria-label', '删除轨道 ' + nm);
      x.addEventListener('click', function (ev) {
        ev.preventDefault(); ev.stopPropagation();
        if (editingLocked()) return;
        push('track_del', nm + '|' + Date.now());
      });
      lb.appendChild(x);
    });
    // 「重置时间轴」按钮：zoom ≠ 1 时出现，=1 隐藏
    var zrBtn = q(".tl-btn[data-act='zoom-reset']");
    if (zrBtn) zrBtn.style.display =
      ((window.NLE.zoom || 1) !== 1) ? '' : 'none';
    if (hoverFrame && (!hoverFrame.w.isConnected || hoverFrame.w !== w ||
        (v && hoverFrame.url !== v.currentSrc))) hideHover();
    var save = q('#download_track'), edlButton = q('#export_btn');
    if (save) {
      save.disabled = !!transfer || running || !edlButton || edlButton.disabled ||
        w.dataset.track !== 'edit' || !q('.tl-clip', w);
      save.classList.toggle('nle-running', !!(transfer && transfer.rendering));
    }
    // 同一忙碌状态驱动日志标题、边框和时间轴，避免读取历史日志中的旧百分比。
    var logWrap = q('#trace_log');
    if (logWrap) logWrap.classList.toggle('breathing', running);
    var logPanel = q('#log_acc');
    if (logPanel) logPanel.classList.toggle('is-working', running);
    var stage = q('#agent_prog .ag-prog-txt'), status = q('.tl-progress-text', w);
    var assessing = q('#assess_cfg_btn.nle-running');
    var logEl = q('#trace_log textarea');
    // 单片评估只在补模型时写入进度信箱；重挂的旧节点不代表新任务有进度。
    var progressActive = assessing ? busyNow : running;
    var live = stage && (stage.textContent !== window.NLE.priorText || stage.dataset.percent !== window.NLE.priorPercent
                         || (!assessing && stage !== window.NLE.priorStage));
    var pct = live && stage.dataset.percent !== '' ? Number(stage.dataset.percent) : null;
    if (status) {
      var message = live ? stage.textContent : '准备处理…';
      if (assessing && !live) {
        var currentLog = logEl && logEl.value || '', previousLog = window.NLE.logSnap || '';
        if (currentLog.startsWith(previousLog)) currentLog = currentLog.slice(previousLog.length);
        message = currentLog.split('\n').reverse().find(function (line) {
          return /^⏳\s*(正在评估切片|AI 评估)/.test(line);
        }) || '正在评估切片…';
      }
      if (transfer && transfer.rendering) message = transfer.writing ? '正在保存视频…' : '正在把切片合成视频…';
      if (projectOp && projectOp.rendering) { pct = null; message = '正在把切片合成视频…'; }
      var text = progressActive ? message.replace(/^[⏳✅]\s*/, '') + (pct === null ? '' : ' · ' + pct + '%') : '';
      if (status.textContent !== text) { status.textContent = text; status.title = text; }
    }
    // 处理进度条（build83）：挂在整个 .tl-panel 底沿，横跨左侧轨道栏
    // 和右侧时间轴；不再只挂在轨道选项 box 上。宽度由 CSS bottom:28px
    // 对齐轨道区底沿（避开 28px 时间码带），进度来源不变
    (function () {
      var box = q('#tl_container .tl-panel');
      if (!box) return;
      var bar = box.querySelector(':scope > .tl-prog');
      if (!bar) {
        bar = document.createElement('div');
        bar.className = 'tl-prog';
        bar.innerHTML = "<div class='tl-prog-fill'></div>";
        box.appendChild(bar);
      }
      bar.classList.toggle('on', progressActive);
      bar.classList.toggle('indet', progressActive && pct === null);
      bar.querySelector('.tl-prog-fill').style.width = (progressActive && pct !== null ? pct : 0) + '%';
    })();
    // 日志保留（build67 用户要求不覆盖历史）：busy 上升沿快照；任务
    // 用全量文本覆盖日志时（不以快照头开头=发生了覆盖）把旧内容拼回
    if (logEl) {
      var snap = window.NLE.logSnap;
      if (snap && window.NLE.logBusy && logEl.value && !logEl.value.startsWith(snap)) {
        logEl.value = snap + '\n\n────────────────\n\n' + logEl.value;
      }
      window.NLE.logBusy = running;
      if (!running) window.NLE.logSnap = '';
      receiveWeightNotices();
      // build73：日志任何更新都自动滚到底——gradio autoscroll 只在
      // 「用户本来就在底部」时生效，待办 ✅ 行在末尾，用户看不到等于没更新
      if (logEl.value !== window.NLE._lastLogVal) {
        window.NLE._lastLogVal = logEl.value;
        logEl.scrollTop = logEl.scrollHeight;
      }
    }
    // 选项列与轨道行对齐：天然对齐（列盒顶=刻度尺顶，「轨道」32px=刻度尺
    // 32px，选项紧跟其下=轨道行顶）——旧的 paddingTop 写值与滚动容器
    // 冲突导致选项位置循环错乱，已废弃
    var panelEl = w.closest('.tl-panel');
    // 「+ 新轨道」按钮挪进选项滚动容器末尾（跟随列表滚动，用户要求
    // 轨道多了按钮排到最后，而不是钉在列底）；幂等：已在里面就跳过
    var tsBtnWrap = panelEl && panelEl.querySelector('.tl-tracksel-box');
    if (tsBtnWrap) {
      var btnEl = tsBtnWrap.querySelector('button');
      var optList = Array.from(tsBtnWrap.querySelectorAll('.tl-tracksel .wrap'))
        .find(function (el) { return el.querySelector('label'); });
      if (btnEl && optList && btnEl.parentElement !== optList) {
        optList.appendChild(btnEl);
      }
    }
    // 轨道选项列黑色背景顶边对齐刻度尺顶边、底边对齐时间轴视口底边
    //（列盒子不向上伸进工具栏区、也不向下溢出）。
    // 注意：gradio @layer 规则把面板列的 margin 重置成 0 !important，
    // inline margin 被秒杀——用 position:relative + top + 像素高度
    //（该组合 gradio 不重置，实测生效）；calc(100%-top) 的底边对不齐
    //（用户实测底边差 36px），改为直接量 vp.bottom 写死像素高度
    var tsBox = panelEl && panelEl.querySelector('.tl-tracksel-box');
    var rulerEl = q('.tl-ruler', w);
    var vpEl = q('.tl-vp', w);
    if (rulerEl && vpEl && (rulerEl !== activeRuler || vpEl !== rulerViewport)) {
      armZoomKeeper();
      reapplyZoom();
    }
    if (tsBox && rulerEl && vpEl && panelEl) {
      var flexKid = tsBox;
      while (flexKid.parentElement && flexKid.parentElement !== panelEl) {
        flexKid = flexKid.parentElement;
      }
      var wantTop = Math.round(rulerEl.getBoundingClientRect().top
                    - tsBox.getBoundingClientRect().top
                    + (parseFloat(flexKid.style.top) || 0));
      var wantH = Math.round(vpEl.getBoundingClientRect().bottom
                  - rulerEl.getBoundingClientRect().top);
      var key = wantTop + 'x' + wantH;
      if (wantTop >= 0 && wantH > 0 && flexKid.dataset.mt !== key) {
        flexKid.dataset.mt = key;
        flexKid.style.position = 'relative';
        flexKid.style.top = wantTop + 'px';
        flexKid.style.height = wantH + 'px';
        flexKid.style.maxHeight = wantH + 'px';
      }
    }
    if (!v) return;
    // 播放/暂停标签不依赖时间轴数据：未加载 EDL 时也要跟随真实播放态
    var pb = q('[data-act=play]');
    if (pb) pb.innerHTML = v.paused
      ? (window.NLE_PLAY_SVG || '▶') : (window.NLE_PAUSE_SVG || '⏸');
    if (!dur(w)) {                       // 无时间轴数据：时间码跟随视频本身
      updTc(v.currentTime, v.duration || 0, fps(w));
      return;
    }
    // 选中态同步：后端重渲染后按 selSet 补 .sel class（幂等，
    // 修 shift 多选/新建切片后被整树重渲染清掉的问题）
    paintSel(w);
    var t = v.currentTime, d = dur(w), f = fps(w);
    // 双时间基：播成片时 v.currentTime 是成片时间，播放头/时间码换算回
    // 源时间再显示（时间轴 x 轴 = 源时间码）。
    // 暂停且刚 seek 过：播放头停在用户点击的精确位置（dispT），开始播放后
    // 恢复跟随内容（编译片没有间隙内容，跟随播放才是连续画面）
    var cm = compMode(w);
    var tDisp;
    if (cm) {
      tDisp = (!v.paused || window.NLE.dispT == null)
              ? comp2src(w, t) : window.NLE.dispT;
      if (!v.paused) window.NLE.dispT = null;
    } else {
      tDisp = t;
    }
    // 时间码总时长跟随当前视频：预览模式按时间轴时长，否则按视频实际时长
    var total = (w.dataset.preview === '1' || w.dataset.track === 'src')
        ? d : (v.duration || d);
    if (cm) total = d;
    qa('.tl-playhead', w).forEach(function (p) {
      p.style.left = 'clamp(0px, ' + (tDisp / total * 100) + '%, 100% - ' + (2 * nleUiScale) + 'px)';
    });
    var bar = q('.nle-tc');
    if (bar) updTc(tDisp, total, f);
    // 底部时间码栏实时同步：与 .nle-tc 用同一 tDisp（编译模式=映射后源时间），
    // seek/timeupdate/暂停全场景一致（不再只在 scrub 时更新）
    var st2 = q('.tl-status .nle-tc2', w);
    if (st2) st2.textContent = tc(tDisp, f);
    if (playingSlice) return;  // 单片播放不走多选跳段、循环或成片的常规判停
    // 播成片 + 有选中切片：成片时间 ≥ 选中切片在成片内的 end 即停
    //（显式判定，1 帧 epsilon + 0.06s 轮询窗口，不依赖区间 miss 逻辑）
    if (cm && !v.paused && (window.NLE.selSet || new Set()).size) {
      var mp = compMap(w), epsW = 1 / f + 0.06, hitEnd = false;
      window.NLE.selSet.forEach(function (j) {
        var c = mp.map[j];
        if (c && t >= c.c + c.len - 1 / f && t <= c.c + c.len + epsW)
          hitEnd = true;
      });
      if (hitEnd) v.pause();
    }
    // build64 用户定性 bug：未选中任何切片时必须整段播放
    //（此前预览模式无选择也跳删区 → 渲染完回原项目只能播有切片处）
    if (v.paused || v.seeking || !edl.length || w.dataset.preview !== '1'
        || !(window.NLE.selSet || new Set()).size) return;
    // 有选中切片时只在选中区间内播放，播到切片 end 即停（不再往后播）
    var ranges = edl, si;
    var selN = (window.NLE.selSet || new Set()).size;
    if (selN) {
      ranges = Array.from(window.NLE.selSet).sort(function (a, b) {
        return a - b;
      }).map(function (j) { return edl[j]; }).filter(Boolean);
    }
    // Chrome 的 seek 落点可能向下截到微秒。只放宽起点，终点仍严格半开。
    var startLimit = t + 1e-6 + Number.EPSILON * Math.max(1, t);
    var cur = null, i;
    for (i = 0; i < ranges.length; i++)
      if (startLimit >= ranges[i].start && t < ranges[i].end) { cur = i; break; }
    if (cur === null) {                          // 落在被删区间 → 跳下一段
      for (i = 0; i < ranges.length; i++)
        if (ranges[i].start > startLimit) { v.currentTime = ranges[i].start; return; }
      if (selN) { v.pause(); return; }           // 选中切片播完 → 停
      if (window.NLE.loop) { v.currentTime = ranges[0].start; }
      else v.pause();                            // 已是最后一段 → 停
    }
  }, 50);
})();

/* build80：全页面视频拖拽上传。两层根因：
   ①gradio 只在空态渲染 upload-container+file input，有文件时拖新视频
     替换无反应；②拖放区只有左栏一小块，文件落到页面其他位置时浏览器
     默认行为是直接导航打开文件，用户侧表现为"上传没反应/页面跳走"。
   策略：捕获阶段接管全文档文件拖拽——视频文件落在页面任意位置都
   上传（等效系统文件选择器）；有文件态先程序化点 ✕ Clear，等空态
   input 重渲染后补投；多文件取第一个；非视频文件仅阻止导航不上传；
   非文件拖拽（时间轴拖剪）完全不接管。 */
(function () {
  function isFileDrag(e) {
    var types = e.dataTransfer ? Array.from(e.dataTransfer.types || []) : [];
    return types.indexOf('Files') >= 0;
  }
  ['dragenter', 'dragover'].forEach(function (t) {
    document.addEventListener(t, function (e) {
      if (!isFileDrag(e)) return;
      e.preventDefault();           // 不 preventDefault 浏览器禁止 drop
      e.stopPropagation();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
    }, true);
  });
  function setFile(inp, file) {
    var dt = new DataTransfer();
    dt.items.add(file);
    inp.files = dt.files;
    inp.dispatchEvent(new Event('change', {bubbles: true}));
  }
  document.addEventListener('drop', function (e) {
    if (!isFileDrag(e)) return;
    e.preventDefault();             // 任何文件 drop 都不许浏览器导航走
    e.stopPropagation();
    var files = e.dataTransfer && e.dataTransfer.files;
    if (!files || !files.length) return;
    var file = files[0];
    // 只处理视频；dragenter 阶段 type 可能为空，按扩展名兜底
    var isVideo = (file.type && file.type.indexOf('video/') === 0) ||
                  /\.(mp4|mov|mkv|avi|webm|m4v|mts|ts)$/i.test(file.name || '');
    if (!isVideo) return;
    var acc = document.querySelector('#vid_acc');
    if (!acc) return;
    var inp = acc.querySelector('input[type=file]');
    if (inp) { setFile(inp, file); return; }
    // 有文件态：gradio 把 input 和 dropzone 都卸载了——先程序化点 ✕
    // 清空（等效用户手动✕再拖入），等空态 input 重渲染后补投
    var clearBtn = Array.from(acc.querySelectorAll('button')).find(
      function (b) { return (b.title || '').toLowerCase() === 'clear'; });
    if (!clearBtn) return;
    clearBtn.click();
    var tries = 0;
    var timer = setInterval(function () {
      var inp2 = acc.querySelector('input[type=file]');
      if (inp2) {
        clearInterval(timer);
        setFile(inp2, file);
      } else if (++tries > 50) {
        clearInterval(timer);         // 10s 未恢复空态则放弃（不卡死）
      }
    }, 200);
  }, true);
})();
"""


NLE_CSS = """
/* ===== 剪辑 Tab 深色主题（#nle-tab 作用域，不影响预处理 Tab） ===== */
#nle-tab { background: #0f0f10; color: #e8e8ea; padding: 12px;
           border-radius: 10px; position: relative; }
#nle-tab .gr-markdown, #nle-tab label, #nle-tab span { color: #d8d8d8; }
#nle-tab .gr-panel, #nle-tab .gr-form { background: #17181a;
           border: 1px solid rgba(255,255,255,.08); border-radius: 4px; }
#nle-tab textarea, #nle-tab input { background: #202226 !important;
           border-radius: 6px !important; }
/* ===== 时间轴（tl-wrap 无独立壳：背景/边框由统一面板 .tl-panel 提供） ===== */
.tl-wrap { background: transparent; border: none;
           /* padding: 8px 10px → 右侧 0：右隙对称由 .tl-panel padding
              统一负责（build65 用户要求轨道栏左隙=时间轴右隙） */
           border-radius: 0; padding: 8px 0 8px 10px; margin-top: 0; }
.tl-empty { color: #55555c; padding: 18px; text-align: center; }
.tl-ruler { position: relative; height: 32px; flex: 0 0 auto; overflow: clip;
            border-bottom: 1px solid #333; margin-bottom: 0;
            border-radius: 6px 6px 0 0;
            background: #111113; }   /* 刻度尺 = 轨道区顶部 header 行（无缝） */
.tl-ruler-scale { position: sticky; left: 0; height: 100%; max-width: 100%;
                  pointer-events: none; user-select: none; }
.tl-tick { position: absolute; top: 0; height: 100%; width: 1px; }
.tl-tick::before { content: ''; position: absolute; bottom: 0; height: 10px; left: 0;
                   border-left: 1px solid #777; }
.tl-tick.tl-tick-major::before { height: 100%; border-left-color: #888; }
.tl-tick span { position: absolute; top: 3px; left: 0; transform: translateX(-50%);
                white-space: nowrap; font: 11px/1.3 Consolas, monospace; color: #c8c8cc; }
.tl-tick:first-child span { left: 5px; transform: none; }
.tl-tick:last-child:not(:first-child) { transform: translateX(-1px); }
.tl-tick:last-child:not(:first-child) span { left: auto; right: 5px; transform: none; }
.tl-track { position: relative; height: 92px; min-height: 92px;
            flex: 1 1 auto;   /* vp 高于 92px 时轨道伸展填掉底部空档，
                                 时间码紧贴轨道区下沿 */
            background: #17181a;
            border-radius: 0 0 6px 6px;
            /* 仅截住末端三角、图钉和短片最小宽，不把它们计入滚动范围。
               clip 不创建滚动容器，纵向仍允许播放头和选框伸进标尺。 */
            overflow-x: clip; overflow-y: visible; }
/* 切片块：上下各 6px 内边距纵向居中（留出空白区供框选起点）；
   未选中压暗 rgba(245,166,35,.35) + 文字 #b9b9bd，hover 中间态 .55 */
.tl-clip { position: absolute; top: 16px; height: calc(100% - 32px);
           border-radius: 9px;
           cursor: pointer; overflow: hidden;
           background: rgba(245,166,35,.35) !important;
           border: none !important; }
.tl-clip:hover { background: rgba(245,166,35,.55) !important; }
.tl-clip span, .tl-label { font-size: 11px; color: #b9b9bd; padding: 2px 6px;
                 white-space: nowrap; font-weight: 600;
                 overflow: hidden; text-overflow: ellipsis;
                 user-select: none; -webkit-user-select: none;
                 display: block; pointer-events: none; }
.tl-track { user-select: none; -webkit-user-select: none; }
                 /* shift+点击多选时切片文字不被浏览器选中高亮 */
/* 时间轴点击桥接的隐藏输入框：CSS 视觉隐藏但保持挂载
   （gradio 6 里 visible=False 不会挂载到 DOM，getElementById 会拿到 null） */
.tl-hidden { height: 0 !important; opacity: 0 !important;
             position: absolute !important; pointer-events: none !important;
             overflow: hidden !important; margin: 0 !important;
             padding: 0 !important; border: none !important; }
/* ===== NLE 可编辑时间轴 ===== */
/* 工具栏行：纯图标按钮（↩↪ │ ✂🗑 │ 🔍−🔍＋），垂直居中对齐，行高 40px */
/* 工具栏独立成行：面板底色卡片（用户要求背景），内边距对齐轨道选项列
   内容左缘（10px = tracksel label padding），与下方刻度尺间距收紧 2px */
.tl-toolbar-bar .html-container { padding: 0 !important; }
/* Group 默认 gap 12px 导致工具栏与刻度尺间距 20px——负 margin 抵消到 ~4px */
.tl-toolbar-bar { margin: 0 !important; }   /* build63 容器重构后负 margin 会把面板拉上来盖住工具栏下半截（build64 用户抓到） */
.tl-toolbar { display: flex; gap: 6px; margin-bottom: 2px;
              align-items: center; min-height: 36px; height: 36px;
              background: #202226; border: 1px solid #2c2e33;
              border-radius: 6px; padding: 0 8px 0 10px;
              box-sizing: border-box; }
/* gradio 给部分 button 注入 margin-bottom:4px（zoom-out 中招）——
   工具栏按钮 margin 全清零，否则 28px 按钮 top 差 2px */
.tl-toolbar .tl-btn { margin: 0 !important; }
/* gradio 6 自动生成的 .gradio-container.gradio-container-x .contain 规则带
   !important 且特异度 (0,3,0)，会压过 .tl-btn:disabled (0,2,0)——
   必须提到 (0,4,0) 才能让禁用态降饱和生效 */
.gradio-container .contain .tl-btn:disabled { opacity: 1; cursor: default;
              color: #55555c !important; pointer-events: none; }
/* 禁用态降饱和只能打 SVG stroke：gradio 6 用 @layer + !important 重置
   button 全部可视属性（color/opacity/filter 全被压），但没有规则针对
   svg stroke——从这里下手 */
.tl-btn:disabled svg { stroke: #55555c !important; opacity: .6; }
.tl-btn:not(:disabled) svg { stroke: #e8e8ea; }
.tl-btn:disabled:hover { background: #17181a;
              border-color: rgba(255,255,255,.08); }
/* 删除按钮 hover 红橙警示 */
.tl-btn[data-act="del"]:not(:disabled):hover { background: rgba(240,74,74,.12);
              border-color: #f04a4a; color: #ff6b6f; }
.tl-btn { background: #17181a; color: #e8e8ea; border: 1px solid rgba(255,255,255,.08);
          border-radius: 6px; padding: 2px 9px; cursor: pointer;
          font-size: 14px; line-height: 1.4; }
.tl-btn:hover { background: #202226; border-color: #f5a623; }
.tl-btn.on { background: #f5a623; border-color: #f5a623; color: #1a1204; }
/* 工具栏按钮容器统一 28×28 flex 居中；SVG block 清 inline 基线空隙；
   line-height:1 保证缩放两按钮 getBoundingClientRect().top 完全相等 */
.tl-toolbar .tl-btn { display: inline-flex; align-items: center;
          justify-content: center; width: 28px; height: 28px;
          padding: 0 !important; line-height: 1 !important; }
.tl-toolbar .tl-btn svg { display: block; width: 16px; height: 16px; }
.tl-vp { overflow-x: auto; overscroll-behavior-x: none; display: flex !important;
         flex-direction: column; }   /* 轨道行 flex:1 纵向填满视口 */
.tl-ruler { flex: 0 0 auto; }        /* 刻度尺固定顶部不动 */
/* 单选选中态：实心 #f5a623 高饱和填充 + 文字 #141414 + 2px 浅描边发光；
   多选 .sel-set：80% 亮度填充区分单选（同描边发光） */
.tl-clip.sel { background: #f5a623 !important;
               outline: 2px solid #ffe9c4; outline-offset: 0; z-index: 2;
               box-shadow: 0 0 8px rgba(232,163,61,.5); }
.tl-clip.sel .tl-label { color: #141414; }
.tl-clip.sel-set { background: rgba(245,166,35,.8) !important;
               outline: 2px solid rgba(255,233,196,.6);
               outline-offset: 0; z-index: 2;
               box-shadow: 0 0 8px rgba(232,163,61,.4); }
.tl-clip.sel-set .tl-label { color: #1a1204; }
/* 边缘 trim 手柄：左右各 6px 宽 + 2 条竖纹 grip，hover 或选中时显示
   （视觉手柄；热区判定维持坐标 4px/小切片收缩，见 NLE_JS） */
.tl-handle { position: absolute; top: 0; bottom: 0; width: 6px;
             cursor: ew-resize; z-index: 3; opacity: 0;
             transition: opacity 120ms; }
.tl-handle.tl-l { left: 0; }
.tl-handle.tl-r { right: 0; }
.tl-handle::after { content: ''; position: absolute; top: 22%; bottom: 22%;
             left: 1px; width: 3px;
             border-left: 1px solid rgba(255,255,255,.85);
             border-right: 1px solid rgba(255,255,255,.85); }
.tl-clip:hover .tl-handle, .tl-clip.sel .tl-handle { opacity: 1; }
.tl-playhead { position: absolute; top: -33px; bottom: 0; width: 2px;
               background: #f04a4a; pointer-events: none; z-index: 4;
               left: 0; }
               /* 向上延伸 33px（ruler 32 + 边 1，无缝）覆盖刻度尺全高，
                  从 ruler 顶贯穿到轨道底 */
.tl-playhead::before { content: ''; position: absolute; top: 0;
               left: -4px; border: 5px solid transparent;
               border-top-color: #f04a4a; }
.tl-status { position: absolute; left: 0; right: 0; bottom: 0;
             margin-top: 0; padding: 0 6px; font-size: 12px;
             color: #8a8a90; background: #17181a;
             border-radius: 0 0 3px 3px;
             font-family: monospace; min-height: 20px; height: 28px;
             display: flex; align-items: center; }
             /* build77：时间码栏改为面板级通栏底带（absolute 相对
                .tl-panel 定位，宽度含左轨道栏）——黑色底带左右贯穿，
                左轨道栏下沿与右侧轨道区底边自然对齐，不再只黑右边；
                高度 28=20 预留+8 向上吃掉轨道区与底带间的灰缝 */
/* 走带按钮注入 gradio 视频组件原生控制条（.controls .inner）：
   透明背景、与原生图标一致的尺寸/颜色/hover */
.nle-tc-bar { display: flex; gap: 4px; align-items: center; margin-left: 6px; }
.nle-tc-bar .tl-btn { background: transparent !important; border: none;
                      color: #fff; padding: 0 4px; font-size: 15px;
                      line-height: 1; opacity: .85; cursor: pointer; }
.nle-tc-bar .tl-btn:hover { opacity: 1; background: transparent !important;
                            border: none; }
.nle-tc-bar .tl-btn.on { color: #f5a623; opacity: 1; }
.nle-tc { font-family: monospace; color: #fff; font-size: 12px;
          font-variant-numeric: tabular-nums;
          margin-left: 4px; display: inline-flex; align-items: center; }
/* build76：可编辑播放时间输入框；原生只读 .time 隐藏避免双份显示 */
#nle_monitor .controls .time { display: none !important; }
.nle-tc-in { width: 88px; background: transparent; border: none;
             border-bottom: 1px solid transparent; border-radius: 0;
             color: #fff; font-family: monospace; font-size: 12px;
             font-variant-numeric: tabular-nums; text-align: right;
             padding: 0 2px; outline: none; }
.nle-tc-in:hover { border-bottom-color: #555; }
.nle-tc-in:focus { border-bottom-color: #f5a623; background: #26262b; }
.nle-tc-sep, .nle-tc-dur { color: #aaa; }
/* ===== 主区三列：等高且刚好一屏（超出部分边栏内部竖向滚动） =====
   高度链：实测头部占用 65px，calc 余量 96px ≈
   65 头 + 12 nle-tab 底 padding + ~19 冗余；900px 视口无纵向溢出 */
/* build83：页面横向铺满。gradio 的 .app 原 max-width:1920 + 左右 margin
   会在 2048 视口两侧各留 108px；现在去掉外层限宽，左右侧栏吃掉新增
   空间，中栏仍按原 1920 限宽公式计算，宽度不随改版改变 */
.main.fillable.app { max-width: none !important; margin: 0 !important;
                     padding: 16px 0 !important; }
#main_row { align-items: stretch; height: calc(100vh - 56px);
            width: 100% !important;
            min-height: 500px; flex-wrap: nowrap !important;
            gap: 6px !important; }   /* build73：列间缝隙 10→6 收紧 */
/* 窄视口装不下三栏最小宽度（200+480+200+gap）时允许页面横向滚动，
   而不是把中栏压没 */
body { overflow-x: auto !important; }
#main_row > * { margin: 0 !important; }   /* 三栏顶/底边严格对齐 */
/* flex 子项 min-height:auto 会被内容撑高，必须归零才能收缩到行高；
   gradio unequal-height 行不做 stretch，三列直接显式 100% 行高 */
.nle-side, .nle-center { min-height: 0 !important; height: 100% !important; }
.nle-center { overflow-y: auto; overflow-x: hidden; }
/* 隐藏 gradio 自带页脚（API 链接），保证 1080p 首屏无纵向滚动 */
.gradio-container footer { display: none !important; }
/* build83：左右栏可伸展至页面两缘，不设 300px 上限；
   中栏宽度保持原限宽布局公式不变（1920 上限时仍为 1220px） */
.nle-side { flex: 1 1 300px !important; min-width: 200px !important;
            max-width: none;
            overflow-y: auto; overflow-x: hidden;
            flex-wrap: nowrap !important; }  /* 防固定高度触发 flex 换列 */
.nle-side > * { max-width: 100%; flex-shrink: 0 !important; }  /* 内容保持自然高度，溢出走竖向滚动 */
/* 栏内 Radio/按钮行等横向排布强制换行，防撑出横向滚动 */
.nle-side .wrap, .nle-side .form, .nle-side .gr-row,
.nle-side [role="radiogroup"] { flex-wrap: wrap !important;
       max-width: 100% !important; }
.nle-side label, .nle-side span, .nle-side p, .nle-side button,
.nle-side textarea, .nle-side input { max-width: 100% !important;
       white-space: pre-wrap !important; word-break: break-all !important;
       overflow-x: hidden !important; }
/* 日志面板：深色终端风（#0d1117 底 + #30363d 边 + 圆角 6px），
   等宽 12px/1.6，文字 #c9d1d9，空态占位 #555 居中，滚动条 6px #3a3f45 */
#trace_log { background: #0d1117 !important;
             border: 1px solid #30363d !important; border-radius: 6px;
             padding: 10px 12px !important; }
#trace_log textarea { white-space: pre-wrap !important;
                      word-break: break-all !important;
                      background: #0d1117 !important;
                      font-family: monospace !important;
                      font-size: 14px !important; line-height: 1.65 !important;
                      color: #c9d1d9 !important; }
#trace_log textarea::placeholder { color: #555; text-align: center; }
#trace_log textarea::-webkit-scrollbar { width: 6px; }
#trace_log textarea::-webkit-scrollbar-thumb { background: #3a3f45;
                      border-radius: 3px; }
/* 日志呼吸灯：持续任务期间琥珀边 + 发光 0.3↔1 呼吸（2s 周期） */
@keyframes nle-breathe {
  0%, 100% { border-color: rgba(245,166,35,.3);
             box-shadow: 0 0 3px rgba(245,166,35,.1); }
  50%      { border-color: rgba(245,166,35,1);
             box-shadow: 0 0 10px rgba(245,166,35,.45); } }
#trace_log.breathing { border: 1.5px solid #f5a623 !important;
             animation: nle-breathe 2s ease-in-out infinite; }
/* ===== 边栏参数紧凑化：滑杆缩短、字号/间距收紧 ===== */
.nle-side input[type="range"] { width: 62% !important; flex: none !important; }
.nle-side label, .nle-side label span { font-size: 12px !important; }
.nle-side .gr-form, .nle-side .form { gap: 4px !important;
                                      padding: 6px !important; }
.nle-side > * { margin-top: 3px !important; margin-bottom: 3px !important; }
/* Checkbox：勾选 = 实心琥珀圆点，未选中 = 空心圆环 #555 */
#nle-tab input[type="checkbox"] { appearance: none !important;
             -webkit-appearance: none !important; width: 14px !important;
             height: 14px !important;
             border-radius: 50% !important;   /* 必须 !important：
                 通用 #nle-tab input 6px 圆角规则带 important 会压过来 */
             border: 1px solid #555 !important;
             background: transparent !important; cursor: pointer; flex: none;
             margin: 0 !important; }
#nle-tab input[type="checkbox"]:checked { background: #f5a623 !important;
             border-color: #f5a623 !important; }
#nle-tab input[type="checkbox"]:focus { box-shadow: none !important;
             outline: none; }

/* ===== 设置弹窗：居中 modal（fixed 50%+translate，免疫 CSS zoom 坐标错乱） ===== */
.pop-wrap { position: fixed !important; inset: 0; z-index: 9000;
            background: rgba(0,0,0,.55) !important;
            border: none !important; padding: 0 !important; }
.pop-wrap.pop-hidden { display: none !important; }
.pop-wrap .modal-card { position: fixed; top: 50%; left: 50%;
            transform: translate(-50%,-50%);   /* 居中 modal，免疫 CSS zoom */
            width: 480px; max-height: 70vh; display: flex;
            flex-direction: column; background: #17181a !important;
            border: 1px solid rgba(255,255,255,.08) !important; border-radius: 8px;
            box-shadow: 0 12px 40px rgba(0,0,0,.6);
            padding: 10px 14px !important; }
/* modal 塌缩修复：gr.Group 渲染出内外两层同 class 的 .modal-card，
   外层带 fixed 会成为内层 fixed 的 containing block（内层被裁进外层
   480×22px 小盒子，内容塌成一条缝）。含有 .modal-card 后代的那层
   （=外层）display:contents 退出布局，内层正常相对视口 fixed 居中 */
.modal-card:has(.modal-card) { display: contents !important; }
/* 不用 transform 居中：Gradio 的下拉列表以视口为定位参照。 */
#general_pop_wrap .modal-card:not(:has(.modal-card)),
#prep_pop_wrap .modal-card:not(:has(.modal-card)),
#route_pop_wrap .modal-card:not(:has(.modal-card)) {
  transform: none !important; inset: 0 !important; margin: auto !important;
  position: fixed !important;
  height: fit-content !important; max-height: min(564px, 100dvh - 36px) !important;
  width: min(var(--panel-width), 100vw - 32px) !important; min-width: 0 !important;
  display: flex !important; flex-flow: column nowrap !important; gap: 0 !important;
  align-items: stretch !important; justify-content: flex-start !important;
  box-sizing: border-box; padding: 0 !important; overflow: visible !important;
  background: #1b1e23 !important; border: 1px solid #41464f !important;
  border-radius: 12px !important; box-shadow: 0 18px 65px #0009 !important;
}
.settings-panel { --panel-width: 640px; }
/* 勾选的瞬间就隐藏整组（包括复位按钮），不等服务端显隐回包。C 的间隔不在此列。 */
#route_pop_wrap:has(#advanced_auto input:checked) .manual-only { display: none !important; }
.modal-head { flex: 0 0 auto !important; justify-content: space-between;
              align-items: center; margin-bottom: 4px; }
.modal-body { overflow-x: hidden !important; overflow-y: auto !important;
              min-height: 0; }   /* modal 只能垂直滚动 */
/* modal 横滚残留补强：card 及内部各层全部禁横滚，内容控件限宽 */
.modal-card, .modal-card .gr-group, .modal-card .gr-form,
.modal-card .form, .modal-card .gr-accordion { overflow-x: hidden !important; }
.modal-body, .modal-body > *, .modal-body .gr-group,
.modal-body .form { max-width: 100% !important; }
/* modal 顶部特性描述：12px 二级灰 */
.modal-desc, .modal-desc p { font-size: 12px !important;
              font-weight: 400 !important; color: #999 !important; }
.modal-body > * { margin-top: 4px !important; margin-bottom: 4px !important; }
.pop-close { flex: 0 0 30px !important; min-width: 30px !important;
             font-size: 0 !important; padding: 0 !important; gap: 0 !important;
             background: transparent !important;
             border-color: transparent !important; color: #8a8a90 !important; }
.pop-close img { width: 13px !important; height: 13px !important; }
.pop-close:hover { background: #202226 !important; color: #e8e8ea !important; }
.nle-center { flex: 0 0 calc(min(1920px, 100vw - 128px) - 700px) !important;
              min-width: 480px !important;
              gap: 0 !important;
              flex-wrap: nowrap !important; }
              /* 中栏保底 480px 不被侧栏挤没；nowrap：flex-column+wrap 时
                 内容超高会向右换列把 monitor_tl_box 推出视口（已实测定位） */
/* ===== 监视器+时间轴同一个 box：等宽对齐，时间轴吃满 box 剩余高度 ===== */
#monitor_tl_box { display: flex !important; flex-direction: column;
                  gap: 12px !important; background: #17181a !important;
                  border: 1px solid rgba(255,255,255,.08) !important; border-radius: 4px;
                  padding: 8px !important; flex: 0 0 auto !important;
                  min-height: 0 !important; overflow: hidden;
                  min-width: 500px !important; }
                  /* 保底：内宽 ≥ 480px（监视器/时间轴在窄视口下仍可用） */
/* 剪辑集群一体化容器：标签/工具栏/轨道/刻度/时间轴/时间码一家，
   中栏剩余空间内横向占满、纵向居中（margin auto） */
#tl_container { display: flex !important; flex-direction: column;
                gap: 8px !important; background: #17181a !important;
                border: 1px solid rgba(255,255,255,.08) !important;
                border-radius: 4px; padding: 8px !important;
                width: 100% !important; box-sizing: border-box;
                /* build73：时间轴容器按内容定高、不再 margin:auto 居中——
                   多余空间全部交给监视器吸收，底部不留白、整页不滚 */
                margin: 0 !important; flex: 0 0 auto !important;
                min-width: 500px !important;
                min-height: 0 !important; overflow: hidden; }
#tl_container .tl-panel { border: 1px solid rgba(255,255,255,.08) !important;
                            background: #2a2a2d !important;
                            /* 面板色 = 激活标签底色，标签与面板连通 */
                            border-radius: 4px;
                            /* build73：内容定高（原 flex:1+min-height:240
                               会在时间码下撑出 40px 空白带） */
                            padding: 0 !important; flex: 0 0 auto !important;
                            min-height: 0 !important; overflow-y: hidden;
                            align-items: stretch !important;
                            gap: 0 !important;
                            /* build77：通栏时间码底带的定位父级+底部预留
                               20px（status absolute 出流，右列内容高不变） */
                            position: relative !important;
                            padding-bottom: 20px !important; }
                            /* 统一深色面板：轨道列+时间轴一个大 box，
                               顶/底天然对齐，中间 1px 竖线分隔 */
.tl-panel > * { margin: 0 !important; }   /* 修两列顶边错位 */
/* 监视器宽 = box 内宽 = 时间轴宽，严格 16:9（letterbox），加载前后尺寸不变 */
/* 监视器吸收中栏全部剩余高度（build73）：容器 flex 链逐级 100%，
   视频 object-fit:contain letterbox；时间轴容器内容定高贴底，
   任何视口下整页刚好一屏、时间码下无空白带 */
#monitor_tl_box { flex: 1 1 auto !important; min-height: 160px !important;
                  display: flex !important; flex-direction: column;
                  overflow: hidden; }
#monitor_tl_box > * { flex: 1 1 auto !important; min-height: 0 !important;
                      display: flex !important; flex-direction: column; }
#monitor_wrap { position: relative; width: 100%; margin: 0 !important;
                gap: 0 !important; flex: 1 1 auto !important;
                min-height: 0 !important; }
#nle_monitor, #nle_monitor > div, #nle_monitor .wrap {
  width: 100% !important; min-width: 0 !important; }
#nle_monitor { height: 100% !important; min-height: 0 !important;
               max-height: none !important; flex: 1 1 auto !important; }
               /* 监视器再加高（build58 +40px）：900px 视口监视器 460px，
                  面板 280px ≥ 内容高 217px，时间码栏完整可见不溢出；
                  超出靠 video object-fit:contain letterbox */
#nle_monitor > div, #nle_monitor .wrap { height: 100% !important;
                                         min-height: 0 !important; }
/* BUG-1：监视器是展示组件，硬隐藏 gradio 自带上传遮罩
   （wrap.default.full，z-index 30 全覆盖，其 hide transition 会冻结成黑屏） */
#nle_monitor .wrap.full { display: none !important; }
#nle_monitor video { width: 100% !important; height: 100% !important;
                     object-fit: contain; background: #000; }
/* 轨道选择器：并入统一深色面板（无独立背景/边框，右侧 1px 竖分界线）；
   只能上下滚动：滚动只发生在选项列内部（横滚禁掉），「＋新轨道」固定列底 */
/* 轨道选项 hover × 删除钮：默认隐身，hover 轨道行淡入，点击删除可撤销 */
.tl-tracksel label { position: relative; }
.tl-track-x { position: absolute; right: 6px; top: 50%;
              transform: translateY(-50%); width: 16px; height: 16px;
              line-height: 14px; text-align: center; font-size: 13px;
              color: #8a8a92; background: #26262b; border-radius: 4px;
              cursor: pointer; opacity: 0; transition: opacity .15s;
              z-index: 3; }
.tl-tracksel label:hover .tl-track-x { opacity: .85; }
.tl-track-x:hover { color: #fff; background: #b34040; opacity: 1 !important; }
.tl-tracksel-box { background: transparent !important;
                   border: none !important;
                   border-right: 1px solid #232326 !important;
                   border-radius: 0; padding: 0 !important;
                   align-self: stretch; max-height: 100%;
                   flex: 0 0 100px !important; width: 100px !important;
                   min-width: 100px !important;   /* 轨道列宽 100px 匹配行高 */
                   display: flex !important; flex-direction: column;
                   overflow-x: hidden !important; overflow-y: auto !important;
                   gap: 0 !important; }
/* --- build61 一体化补丁：时间轴左内边距是 22px 缝来源，贴死 --- */
#tl_container .tl-panel .html-container { padding-left: 0 !important; }
#tl_container .tl-panel .tl-wrap { padding-left: 0 !important; }
/* 「轨道」标题（fieldset 直属 span）= 与刻度尺同高 32px 的 header 行，
   顶对齐刻度尺（列盒子顶边已由 JS position 平移对齐刻度尺顶） */
.tl-tracksel.block > span, fieldset.tl-tracksel > span {
             display: flex !important; align-items: center;
             height: 32px !important; min-height: 32px !important;
             padding: 0 10px !important; margin: 0 !important;
             font-size: 11px; letter-spacing: .5px; color: #888 !important;
             border-bottom: 1px solid #333; box-sizing: border-box; }
#tl_container .tl-tracksel-box .form { padding: 0 !important;
             display: flex !important; flex-direction: column !important;
             flex: 1 1 auto !important; min-height: 0 !important; }
/* fieldset 自己就是 .tl-tracksel.padded（不是祖先关系）——选择器要并列；
   特异度要压过 gradio 同特异度后加载的规则 */
#tl_container .tl-tracksel.padded, fieldset.tl-tracksel {
             padding: 0 !important;
             display: flex !important; flex-direction: column !important;
             flex: 1 1 auto !important; min-height: 0 !important; }
/* 「+ 新轨道」：排在选项列表最末尾、跟随列表一起滚动（用户明确要求
   不要钉底，轨道多了按钮排到最后面）；JS poll 把它挪进滚动容器。
   样式与轨道行统一：32px 行高、虚线描边、行同款圆角/hover */
#tl_container .tl-tracksel .wrap { flex: 1 1 auto !important;
             min-height: 0 !important;
             overflow-y: auto !important;
             padding-bottom: 4px !important; }
.tl-tracksel-box button { position: static !important; flex: 0 0 auto !important;
                   background: transparent !important;
                   border: 1px dashed #4a4a4f !important;
                   border-radius: 4px !important;
                   width: 100% !important; height: 32px !important;
                   min-height: 32px !important; margin: 0 !important;
                   color: #888 !important; font-size: 12px !important;
                   justify-content: flex-start !important;
                   padding: 0 6px !important; gap: 4px;
                   white-space: nowrap !important;   /* 列窄防「新轨道」换行 */ }
.tl-tracksel-box button img, .tl-tracksel-box button svg {
                   width: 14px !important; height: 14px !important;
                   flex: 0 0 auto; }
.tl-tracksel-box button:hover { border-color: #777 !important;
                   color: #b9b9bd !important;
                   background: rgba(255,255,255,.03) !important; }
/* 选项行 32px 与轨道行同高（JS paddingTop 负责逐行对齐） */
.tl-tracksel label { display: flex !important; align-items: center;
             height: 32px !important; min-height: 32px; padding: 0 10px !important;
             margin: 0 !important; box-sizing: border-box; }
.tl-tracksel-box .tl-tracksel { flex: 1 1 auto; min-height: 0;
                   overflow-y: auto !important; overflow-x: hidden !important; }
/* 旧的「轨道」header margin-top:46px 方案已废弃（build61 改为 JS position
   平移列盒子 + 32px header 行天然对齐刻度尺） */
/* 旧 hover 琥珀边已废弃（统一为浅灰 hover，见上方规则） */
.tl-tracksel .wrap { flex-direction: column !important; gap: 4px;
                     flex-wrap: nowrap !important;   /* gradio 默认 wrap 会把
                        溢出选项折成第二列（位置循环错乱） */
                     height: auto; overflow-x: hidden !important;
                     padding: 0 6px !important; }
.tl-tracksel .wrap label { width: 100% !important; flex: 0 0 auto !important; }
.tl-tracksel input[type="radio"] { display: none !important; }
/* 轨道项：高 32px、圆角 4px、12px 字、项间距 4px；
   选中 = rgba(245,166,35,.12) 底 + 左 2px 琥珀条 + #f0f0f0；长名省略号 */
.tl-tracksel .wrap label { border: none; border-radius: 4px;
                     padding: 0 10px !important; cursor: pointer;
                     color: #999; height: 32px; min-height: 32px;
                     box-sizing: border-box; max-width: 100%; width: 100%;
                     overflow: hidden;
                     font-size: 12px; white-space: nowrap !important;
                     display: flex; align-items: center; }
.tl-tracksel .wrap label span { display: block; min-width: 0;
                     overflow: hidden;
                     text-overflow: ellipsis; white-space: nowrap !important; }
.tl-tracksel .wrap label:hover { background: rgba(255,255,255,.03);
                     color: #e8e8ea; }
.tl-tracksel .wrap label:has(input:checked) {
                     background: #2d3138; color: #f0f0f0;
                     font-weight: 400; box-shadow: none; outline: none; }
                     /* 选中 = 纯高亮微亮填充 + 文字提亮，无任何边框 */
/* （build49：tracklabel「片段/关键帧」文字已从时间轴删除，规则随之清理） */
/* ===== 双轨时间轴 ===== */
.tl-row { display: flex; gap: 6px; align-items: stretch; margin-top: 4px; }
.tl-head { width: 48px; flex: 0 0 48px; color: #8a8a90; font-size: 11px;
           text-align: center; padding-top: 16px; user-select: none; }
.tl-vp { flex: 1; overflow-x: auto; min-width: 0;
         min-height: 170px; }  /* 时间轴区增高 */
.tl-src { background: #202226 !important; }
.tl-edit { background: #17181a !important; }
/* （build52：关键帧红色 tick 竖线已删——进度线只有一根=播放头；
    kept_pts 数据仍走隐藏 .tl-kfdata 供后端边界吸附） */
.tl-sep { width: 10px; }
/* shift 拖区间建切片：灰显区间预览 */
.tl-ghost { position: absolute; top: 6px; bottom: 6px; border-radius: 4px;
            background: rgba(245,166,35,.3); border: 1px dashed #f5a623;
            pointer-events: none; z-index: 3; }
/* 框选矩形：琥珀虚线 1px + .08 填充；build76 二维橡皮筋——
   位置/宽高全部内联（top/height 随鼠标轨迹，起点=按下点，
   可向上伸入刻度尺），此处只给默认外观 */
.tl-marquee { position: absolute; top: 2px; bottom: auto;
            background: rgba(245,166,35,.08);
            border: 1px dashed #f5a623; border-radius: 2px;
            pointer-events: none; z-index: 5; }
/* 轨道选择器 + 时间轴容器：已在 #monitor_tl_box 内（样式见上方 box 规则） */
.tl-panel { margin-top: 0 !important; margin-left: 0 !important;
            /* 横向对称：归零左右杂散边距后由 padding 统一控制（build65
               用户要求轨道栏左隙 = 时间轴右隙） */
            padding-left: 11px !important; padding-right: 11px !important; }
/* tl_html 的 gradio html-container 自带 ~12px padding 会把时间轴右缘
   多推 13px——归零（对称空隙由 .tl-panel padding 统一负责） */
#tl_container .tl-panel .html-container { padding: 0 !important; }
/* build77：gradio HTML 根 .block 默认 position:relative，会把通栏
   时间码底带劫持成右列宽——强制 static，让 .tl-status 锚到 .tl-panel */
#tl_container .tl-panel .block { position: static !important; }
/* 大 box 禁纵向滚动（监视器不被顶走）；.tl-vp 横向滚动保留（缩放必需） */
#tl_container .tl-panel { overflow-y: hidden !important; }
.tl-vp { overflow-y: hidden !important; }
/* 悬浮缩略图 */
.tl-hover { position: fixed; z-index: 9999; display: none;
            pointer-events: none; background: #111113;
            border: 1px solid rgba(255,255,255,.08); border-radius: 6px; padding: 3px;
            box-shadow: none; }
.tl-hover img { display: block; width: 160px; border-radius: 4px; }
.tl-hover span { display: block; color: #d8d8d8; font-size: 10px;
                 font-family: monospace; text-align: center; padding: 2px; }
/* EDL 精简表 */
.edl-tbl { width: 100%; border-collapse: collapse; font-size: 12px;
           color: #d8d8d8; }
.edl-tbl th { text-align: left; color: #8a8a90; font-weight: 500;
              padding: 4px 8px; border-bottom: 1px solid rgba(255,255,255,.08); }
.edl-tbl td { padding: 4px 8px; }
.edl-del { padding: 0 6px !important; }
.edl-empty { min-height: 8px; }
/* 选中态描边/发光见上方 .tl-clip.sel 主规则 */
/* 右键菜单 */
.tl-menu { position: fixed; z-index: 9999; background: #17181a;
           width: max-content; box-sizing: border-box; overflow: auto;
           max-width: calc(100vw - 8px); max-height: calc(100vh - 8px);
           border: 1px solid rgba(255,255,255,.08); border-radius: 6px; padding: 3px;
           box-shadow: 0 4px 16px rgba(0,0,0,.5); }
.tl-menu-item { padding: 5px 16px; font-size: 12px; color: #e6e6e6;
                cursor: pointer; border-radius: 4px; }
.tl-menu-item:hover { background: #f5a623; color: #1a1204; }
.tl-menu-item.disabled { color: #6a707c; cursor: not-allowed; }
.tl-menu-item.disabled:hover { background: none; }
/* 源视频轨：整条源视频条（只读） */
.tl-srcbar { position: absolute; top: 6px; bottom: 6px; left: 0; right: 0;
             border-radius: 4px; background: #2b3550;
             border: 1px solid rgba(255,255,255,0.25); }
/* 右键创建切片：起/止边界竖条（可分别拖拽微调） */
.tl-marker { position: absolute; top: 0; bottom: 0; width: 4px;
             margin-left: -2px; background: #f2c94c; cursor: ew-resize;
             z-index: 6; }
.tl-marker::after { content: ''; position: absolute; left: -5px; right: -5px;
                    top: 0; bottom: 0; }
.tl-marker.tl-mr { background: #4fc98e; }
/* 工具条 hover 范围：鼠标在监视器任意位置都显示控制条（YouTube 式） */
#nle_monitor { position: relative; }
#nle_monitor:hover .controls { opacity: 1 !important; }
/* 倍速按钮：1×/2×/3× 循环，只以文字表示当前倍率，不设激活常亮 */
.tl-btn.tl-speed { font-size: 12px; font-weight: 600; padding: 0 6px;
                   min-width: 28px; }
/* 处理进度条（build83）：挂 .tl-panel，横跨轨道选项列 + 时间轴全宽；
   bottom:28px 对齐轨道区底沿，不遮挡下方时间码带 */
#tl_container .tl-panel { position: relative !important; }
#tl_container .tl-panel > .tl-prog {
  position: absolute; left: 0; right: 0; bottom: 28px; height: 3px;
  z-index: 5; pointer-events: none;
  background: rgba(255,255,255,.05); border-radius: 0 0 2px 2px;
  overflow: hidden; opacity: 0; transition: opacity .25s; }
#tl_container .tl-panel > .tl-prog.on { opacity: 1; }
.tl-prog .tl-prog-fill { height: 100%; width: 0%;
  background: #f6b34a;
  box-shadow: none;
  border-radius: 2px; transition: width .35s ease; }
.tl-prog.indet .tl-prog-fill { width: 40% !important;
  animation: tl-prog-sweep 1.2s ease-in-out infinite; }
@keyframes tl-prog-sweep {
  0% { transform: translateX(-110%); } 100% { transform: translateX(360%); } }
/* 处理中 gradio 给事件输出组件打 .generating（黄/橙色呼吸边框动画），
   时间轴区被糊一层黄框（build68/69 用户两次抓到）——全区禁用该视觉 */
#nle-tab .generating { border: none !important; box-shadow: none !important;
                       animation: none !important; }
#nle-tab .generating::before, #nle-tab .generating::after {
  display: none !important; }
/* 项目标签页栏：Chrome 标签风格，左对齐贴面板左缘、在 .tl-panel 正上方横跨
   全宽；激活标签「浮起」与面板连通（#1e1e22 底比面板略亮 + 上圆角 8px +
   底部同色条覆盖面板顶边线），未激活透明下沉、hover 提亮 */
/* 项目标签页栏：Chrome 式独立一行（不重叠），左对齐 padding 0 8px、
   标签 flex-end 贴底；空态保留高度（骨架不动） */
.task-tabs-bar { margin: 0 !important; padding: 0 !important;
                 min-height: 34px; height: 34px;
                 position: relative; z-index: 10;
                 text-align: left;
                 border-bottom: 1px solid #3a3a3e; }
/* gradio html-container 自带 12px 内边距会让标签比监视器右缩 12px——
   带 padding 的 html-container 是 bar 内部的子包装层 */
.task-tabs-bar .html-container { padding: 0 !important; }
.task-tabs { display: flex; gap: 0; margin: 0; padding: 0;
             justify-content: flex-start; align-items: flex-end;
             min-height: 0; height: 100%; }
.task-tabs:empty { display: none; }
/* 标签本体：非激活透明 + 60% 灰字；标签间 1px 竖分隔线 */
.task-tab { height: 32px; min-width: 120px; padding: 0 8px 0 12px;
            box-sizing: border-box; display: inline-flex; align-items: center;
            justify-content: space-between;   /* 名左 ✕右（右对齐） */
            background: transparent; border: none;
            border-right: 1px solid #3a3a3e;
            border-radius: 6px 6px 0 0;
            color: rgba(232,232,234,.6); font-size: 12px;
            cursor: pointer; user-select: none; }
.task-tab:last-child { border-right: none; }
.task-tab:hover { background: #26262a; color: #e8e8ea !important; }
/* 激活标签：#2b2d33 亮底 + 顶部 2px 琥珀强调条 + 1px 边 #333 无底边
   + 上圆角，与面板无缝衔接（1px 同色条盖住 bar 分隔线）。
   用户嫌不够明显：底色提亮一档 + 琥珀顶条 */
.task-tab.on { background: #2b2d33; color: #fff; font-weight: 600;
               border: 1px solid #333; border-bottom: none;
               border-radius: 6px 6px 0 0;
               box-shadow: inset 0 2px 0 #f5a623, 0 1px 0 #2b2d33; }
/* 项目标签 ✕ 关闭钮：16×16 圆形、默认 #777 弱化，
   hover #ffffff1a 圆底 + 文字变白（与标签背景区分开） */
.task-x { margin-left: auto; width: 16px; height: 16px; padding: 0;
          display: inline-flex; align-items: center; justify-content: center;
          border-radius: 50%; color: #777;
          transition: all 120ms; }
.task-x svg { width: 9px; height: 9px; display: block; }
.task-x:hover { color: #fff !important;
                background: rgba(255,255,255,.1); }
/* 项目栏「+」新增项目按钮：24×24 圆形、透明底 #888，hover 亮底 */
.task-add { margin-left: 4px; width: 24px; height: 24px; padding: 0;
            display: inline-flex; align-items: center; justify-content: center;
            border-radius: 50%; color: #888; align-self: center;
            cursor: pointer; transition: all 120ms; }
.task-add svg { width: 12px; height: 12px; display: block; }
.task-add:hover { color: #fff !important;
                  background: rgba(255,255,255,.12); }
/* 删除项目确认框文案 */
.task-del-msg { font-size: 13px; color: #d8d8d8; padding: 4px 0 10px; }
/* ===== Hermes dashboard 风：全局主题（accent 琥珀 / 层级按钮 / 细滚动条） ===== */
:root, .gradio-container {
  /* accent 琥珀 */
  --color-accent: #f5a623 !important;
  --color-accent-soft: rgba(245,166,35,.15) !important;
  --primary-500: #f5a623 !important;
  --primary-600: #d4880e !important;
  --button-primary-background: #f5a623 !important;
  --button-primary-background-hover: #f7b545 !important;
  --button-primary-text-color: #1a1204 !important;
  /* dashboard 色板：一处改全局（覆盖 gradio 白卡片/下拉/标签默认浅色） */
  --body-background-fill: #0f0f10 !important;
  --background-fill-primary: #17181a !important;
  --background-fill-secondary: #111113 !important;
  --block-background-fill: #17181a !important;
  --block-background-fill-dark: #17181a !important;
  --input-background-fill: #202226 !important;
  --input-background-fill-focus: #202226 !important;
  --block-label-background-fill: #17181a !important;
  --block-title-background-fill: #17181a !important;
  --body-text-color: #e8e8ea !important;
  --body-text-color-subdued: #8a8a90 !important;
  --block-label-text-color: #8a8a90 !important;
  --block-title-text-color: #e8e8ea !important;
  --block-info-text-color: #8a8a90 !important;
  --input-text-color: #e8e8ea !important;
  --border-color-primary: rgba(255,255,255,.08) !important;
  --border-color-accent: rgba(255,255,255,.08) !important;
  --button-secondary-background-fill: transparent !important;
  --button-secondary-background-fill-hover: #202226 !important;
  --button-secondary-text-color: #e8e8ea !important;
  --button-secondary-border-color: rgba(255,255,255,.15) !important;
}
.gradio-container { background: #0f0f10 !important; }
.gradio-container a { color: #f5a623 !important; }
/* 页面标题：近黑底上要可读 */
.gradio-container h1, .gradio-container .prose h1,
.gradio-container .prose h2, .gradio-container .prose h3 {
  color: #e8e8ea !important; }
/* 下拉框：input 深底浅字、展开列表深底、hover 提亮 */
#nle-tab select, #nle-tab .dropdown input,
#nle-tab input[list], #nle-tab [role="combobox"] {
  background: #202226 !important; color: #e8e8ea !important;
  border-color: rgba(255,255,255,.08) !important; }
#nle-tab ul.options, #nle-tab [role="listbox"],
#nle-tab .options { background: #17181a !important;
  border-color: rgba(255,255,255,.08) !important; color: #e8e8ea !important; }
#nle-tab [role="option"]:hover, #nle-tab .options li:hover {
  background: #202226 !important; }
/* 卡片/折叠条/上传区/Trace 外框统一深色 */
.nle-side .gr-accordion, .nle-side .label-wrap,
#nle-tab .gr-accordion, #nle-tab [class*="accordion"],
#nle-tab .file-holder, #nle-tab [data-testid="file"] {
  background: #17181a !important; border-color: rgba(255,255,255,.08) !important;
  color: #e8e8ea !important; }
/* 时间轴工具栏/轨道头/刻度区深色一体（工具栏已改卡片底 #202226，
   不再透明——见 .tl-toolbar 规则） */
.tl-head,
.tl-tracksel label { background: transparent; color: #8a8a90; }
/* .tl-status 移出透明组（build76）：时间码栏黑底 #17181a 与轨道同色 */
.tl-vp { background: transparent; }   /* 背景由统一面板 .tl-panel 提供 */
/* 监视器：黑画布 + 细边圆角 */
#nle_monitor { background: #000 !important; border: 1px solid rgba(255,255,255,.08);
               border-radius: 4px !important; overflow: hidden; }
/* 空态：gradio 自带占位图标隐藏，改为我们居中的「胶片图标 + 提示文字」 */
#nle_monitor:has(video:not([src])) svg,
#nle_monitor:not(:has(video)) svg,
#nle_monitor:has(video:not([src])) .placeholder,
#nle_monitor:not(:has(video)) .placeholder { display: none !important; }
#nle_monitor:has(video:not([src]))::before,
#nle_monitor:not(:has(video))::before {
  content: ''; position: absolute; left: 50%; top: 50%; z-index: 4;
  width: 40px; height: 40px; transform: translate(-50%, -96%);
  background: url("data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2024%2024'%20fill='none'%20stroke='%2355555c'%20stroke-width='1.5'%20stroke-linecap='round'%20stroke-linejoin='round'%3E%3Crect%20x='2'%20y='4'%20width='20'%20height='16'%20rx='2'/%3E%3Cpath%20d='M2%208h20'/%3E%3Cpath%20d='M7%204l3%204M12%204l3%204M17%204l3%204'/%3E%3C/svg%3E") center / contain no-repeat;
  pointer-events: none; }
#nle_monitor:has(video:not([src]))::after,
#nle_monitor:not(:has(video))::after {
  content: '暂无视频'; position: absolute; left: 0; right: 0;
  top: 50%; z-index: 4; transform: translateY(9px); text-align: center;
  color: #939ba7; font-size: 13px; pointer-events: none; }
/* 按钮层级：开始运行=唯一实心琥珀主按钮 / 预处理·渲染=描边琥珀幽灵 / 确认=中性描边次按钮 */
.btn-run button { background: #f5a623 !important;
                  border-color: #f5a623 !important; color: #1a1204 !important;
                  font-weight: 600 !important; border-radius: 6px !important; }
.btn-run button:hover { background: #f7b545 !important;
                        border-color: #f7b545 !important; }
/* elem_classes 打在 button 本身，选择器两种形态都要覆盖 */
button.btn-amber-ghost, .btn-amber-ghost button { background: transparent !important;
                     border: 1px solid rgba(245,166,35,.5) !important;
                     color: #f5a623 !important; border-radius: 6px !important;
                     opacity: 1 !important; }
button.btn-amber-ghost:hover, .btn-amber-ghost button:hover { background: rgba(245,166,35,.1) !important; }
/* 渲染按钮禁用态：opacity 0.45 + 灰边（去琥珀描边） */
button.btn-amber-ghost:disabled, .btn-amber-ghost button:disabled,
button.btn-amber-ghost.disabled, .btn-amber-ghost button.disabled { opacity: .45 !important;
                     border-color: rgba(255,255,255,.15) !important;
                     color: #8a8a90 !important;
                     background: transparent !important; }
/* 确认=中性描边次按钮（边 rgba(255,255,255,.15)、字 #999，hover 提亮） */
.btn-confirm button { background: transparent !important;
                       border: 1px solid rgba(255,255,255,.15) !important;
                       color: #999 !important; border-radius: 6px !important; }
.btn-confirm button:hover { background: #202226 !important;
                            border-color: rgba(255,255,255,.3) !important;
                            color: #e8e8ea !important; }

/* 侧栏卡片化：栏底 #17181a */
.nle-side { background: #17181a; border-radius: 4px; padding: 6px; }
.nle-side > * { margin-top: 3px !important; margin-bottom: 3px !important; }
/* 输入/下拉 focus：accent 青描边 */
#nle-tab input:focus, #nle-tab textarea:focus,
#nle-tab [role="listbox"]:focus-within {
  border-color: #f5a623 !important; box-shadow: none !important; }
/* 全局细滚动条 */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb { background: #ffffff22; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #ffffff44; }
::-webkit-scrollbar-track { background: transparent; }
/* （项目标签页样式见上方 .task-tabs-bar 区块） */
/* 预处理/高级处理模块：整体任务卡片（单层扁平，无盒中盒双边框） */
.side-box { background: #1e2126 !important;
            border: 1px solid rgba(255,255,255,.08) !important;
            border-radius: 8px;
            padding: 12px !important; }
/* build77：gr.Group 双重渲染外层+内层同 class——内层去底去边去 padding，
   否则盒中盒双边框、左右卡片明暗不一 */
.side-box .side-box { background: transparent !important;
            border: none !important; padding: 0 !important; }
/* 左栏标题真实结构是 Markdown SPAN.md > P > STRONG（.gr-markdown 和
   .label-wrap 都不存在，旧规则全部落空）——与右栏统一琥珀竖条 */
.side-box .md p { position: relative; padding-left: 10px; }
.side-box .md p::before { content: ''; position: absolute;
            left: 0; top: 0; bottom: 0; margin: auto 0;
            width: 4px; height: 16px; background: #f5a623;
            border-radius: 2px; }
/* build78：标题与选项间距过大——DIV.prose 里 Markdown 组件带 3 个换行
   文本节点，white-space 下渲染出约 20px 匿名行盒把标题区撑高。
   改 flex column：空白文本节点不生成 flex item，间距回到正常紧凑 */
.side-box div.prose { padding: 0 !important; margin: 0 !important;
            display: flex; flex-direction: column; }
.side-box .md { display: flex; flex-direction: column; }
/* build77：右栏盒子与左栏同风格（背景/边/圆角/内边距统一）——
   日志呼吸灯（.breathing 更高优先级）与终端内部深色样式不动 */
#clip_info, #trace_log, #vid_acc { background: #1e2126 !important;
            border: 1px solid rgba(255,255,255,.08) !important;
            border-radius: 8px !important;
            padding: 12px !important; }
/* 右栏标题与左栏同款琥珀竖条（日志标题在 Accordion 头部） */
#trace_log .label-wrap { position: relative; padding-left: 10px;
            margin-bottom: 10px; }
#trace_log .label-wrap::before { content: ''; position: absolute;
            left: 0; top: 0; bottom: 0; margin: auto 0;
            width: 4px; height: 16px; background: #f5a623;
            border-radius: 2px; }
#log_acc > .label-wrap { position: relative; padding-left: 10px; }
#log_acc > .label-wrap::before { content: ''; position: absolute;
            left: 0; top: 0; bottom: 0; margin: auto 0;
            width: 4px; height: 16px; background: #f5a623;
            border-radius: 2px; }
/* 视频源 Accordion 同款竖条（build77 五卡标题统一） */
#vid_acc > .label-wrap { position: relative; padding-left: 10px; }
#vid_acc > .label-wrap::before { content: ''; position: absolute;
            left: 0; top: 0; bottom: 0; margin: auto 0;
            width: 4px; height: 16px; background: #f5a623;
            border-radius: 2px; }
/* build77：右栏卡片内层去盒中盒——clip_info 的 prose/html-container
   与日志 Textbox 内层 form/block 的底与边框清空（textarea 终端风保留） */
#clip_info .html-container, #clip_info .prose, #clip_info .block,
#trace_log .form, #trace_log .gr-form, #trace_log .block {
            background: transparent !important; border: none !important;
            box-shadow: none !important; }
/* 片段信息卡标题：与左栏/日志同款琥珀竖条 */
.ci-title { font-size: 13px; font-weight: 600; color: #e8e8e8;
            position: relative; padding-left: 10px; margin-bottom: 10px; }
.ci-title::before { content: ''; position: absolute;
            left: 0; top: 0; bottom: 0; margin: auto 0;
            width: 4px; height: 16px; background: #f5a623;
            border-radius: 2px; }
.side-box .gr-markdown { margin-bottom: 10px !important; }  /* 标题→内容 10px */
/* 头部行：标题左侧 4px×16px 琥珀竖条（两卡同款单琥珀强调色） */
.side-box .gr-markdown p { position: relative; padding-left: 10px; }
.side-box .gr-markdown p::before { content: ''; position: absolute;
            left: 0; top: 0; bottom: 0; margin: auto 0;
            width: 4px; height: 16px; background: #f5a623;
            border-radius: 2px; }
/* 内层 form/group 去边框去底（盒中盒双边框根治） */
.side-box .form, .side-box .gr-form, .side-box .gr-group,
.side-box [class*="block"] { border: none !important;
            background: transparent !important; box-shadow: none !important; }

/* 行→按钮 10px；大按钮高 36px、13px/600，与下拉行左右边完全对齐 */
.side-box .btn-run, .side-box .btn-amber-ghost { margin-top: 10px !important;
            width: 100% !important; }
.side-box .btn-run button, .side-box .btn-amber-ghost button {
            height: 36px !important; font-size: 13px !important;
            font-weight: 600 !important; width: 100% !important; }
/* build83：左栏卡片间距与右栏一致（上下 margin 3 + 父级 gap，实测 22px） */
.nle-side:first-child > .side-box,
.nle-side:first-child > .btn-gray-ghost { margin-top: 3px !important;
            margin-bottom: 3px !important; }
/* 渲染按钮（左栏最下）：灰描边第三层级，启用时 hover 变琥珀描边 */
.btn-gray-ghost button { background: transparent !important;
            border: 1px solid #555 !important; color: #c8c8cc !important;
            border-radius: 6px !important; height: 36px !important;
            font-size: 13px !important; font-weight: 600 !important;
            width: 100% !important; }
.btn-gray-ghost button:not(:disabled):hover {
            border-color: #f5a623 !important; color: #f5a623 !important;
            background: rgba(245,166,35,.06) !important; }
.btn-gray-ghost button:disabled, .btn-gray-ghost button.disabled {
            opacity: .45 !important; }

/* 右栏对齐：直接子元素 100% 撑满（日志 box 与按钮/信息卡右缘对齐） */
.nle-side:last-child > * { width: 100% !important; }
/* 视频源上传区固定 96px：有无文件/折叠状态/长文件名尺寸恒定 */
.nle-side:first-child [data-testid="file"] .file-holder,
.nle-side:first-child .file-holder { height: 96px !important;
            min-height: 96px !important; max-height: 96px !important; }
.nle-side:first-child .file-holder .wrap { padding: 8px !important; }
.nle-side:first-child .side-box { padding: 6px !important; }
.nle-side:first-child > * { margin-top: 3px !important; margin-bottom: 3px !important; }
/* 左栏末项保留完整的流内高度，滚到末尾时导出仍在它上方；宽屏空白留在按钮上方。 */
#main_row .nle-side:has(> #assess_cfg_btn) { scroll-padding-bottom: 54px; }
#main_row #assess_cfg_btn {
  position: sticky !important; bottom: 6px; z-index: 5;
  flex: 0 0 36px !important; margin-top: auto !important;
  width: 100% !important; min-height: 36px !important; box-sizing: border-box;
  padding: 0 10px !important; font-size: 13px !important; font-weight: 600;
  border: 1px solid #44484f !important; border-radius: 6px !important;
  box-shadow: 0 0 0 6px #17181a !important;
}
#assess_cfg_btn:not(.nle-running) { background: #26282c !important; color: #e8e8ea !important; }
#main_row #assess_cfg_btn:not(:disabled):is(:hover, :focus-visible) {
  border-color: #f5a623 !important; color: #f5a623 !important;
}
#assess_cfg_btn img { width: 16px !important; height: 16px !important; }
#assess_cfg_btn:not(.nle-running) img { filter: brightness(0) invert(.9) !important; }
/* 矮屏只收紧左栏，给渲染、导出及常驻设置留出空间。上传框前后保持同高。 */
@media (max-height: 890px) {
  #main_row .nle-side:has(> #assess_cfg_btn) { row-gap: 6px !important; }
  #main_row .nle-side:has(> #assess_cfg_btn) > :not(#assess_cfg_btn) { margin-block: 0 !important; }
  #main_row .nle-side:has(> #assess_cfg_btn) .side-box { padding: 6px !important; }
  #main_row #vid_acc #video_src {
    --upload-height: 100px;
    height: var(--upload-height) !important; min-height: var(--upload-height) !important;
    max-height: var(--upload-height) !important;
  }
  #main_row #vid_acc #video_src > * { max-height: var(--upload-height) !important; }
  /* 保留原生上传按钮和读屏文案，只显示一行居中的导入入口。 */
  #main_row #video_src button.upload-container:has([data-testid="upload-text"]) {
    position: relative; box-sizing: border-box; height: var(--upload-height) !important;
    min-height: 0 !important;
  }
  #main_row #video_src button.upload-container [data-testid="upload-text"] {
    position: absolute !important; width: 1px !important; height: 1px !important;
    min-height: 0 !important; overflow: hidden !important; clip-path: inset(50%);
  }
  #main_row #video_src button.upload-container:has([data-testid="upload-text"])::after {
    content: '点击或拖入视频' / ''; position: absolute; inset: 0;
    display: grid; place-items: center; pointer-events: none;
    white-space: nowrap; font-size: 12px; color: #c8c8cc;
  }
  /* 文件名只截短主干，保留扩展名、大小和操作区。 */
  #main_row #video_src .file-preview-holder {
    height: calc(var(--upload-height) - 28px) !important; overflow: hidden !important;
    display: flex; align-items: center;
  }
  #main_row #video_src :is(table.file-preview, tbody, tr.file) {
    display: block !important; box-sizing: border-box !important; width: 100% !important;
    margin: 0 !important; height: auto !important; padding: 0 !important;
  }
  #main_row #video_src tr.file {
    display: flex !important; align-items: center !important;
    justify-content: space-between !important; gap: 4px;
  }
  #main_row #video_src tr.file td {
    padding: 4px !important; min-width: 0 !important; width: auto !important;
    min-height: 0 !important; height: auto !important; white-space: nowrap !important;
    display: flex !important; align-items: center !important;
  }
  #main_row #video_src tr.file td.filename { flex: 1 !important; overflow: hidden !important; }
  #main_row #video_src tr.file td.download { flex: none !important; }
  #main_row #video_src .filename .stem { min-width: 0 !important; overflow: hidden; text-overflow: ellipsis; }
  #main_row #video_src .filename .ext { flex: none; }
  #main_row #video_src .filename span {
    white-space: nowrap !important; word-break: normal !important; max-height: 22px !important;
  }
  #main_row .nle-side:has(> #assess_cfg_btn) button.btn-gray-ghost:not(#assess_cfg_btn) {
    min-height: 34px !important; height: 34px !important; overflow: hidden !important;
  }
  #main_row #assess_cfg_btn { box-shadow: none !important; }
}
@media (max-height: 750px) {
  #main_row #vid_acc #video_src { --upload-height: 72px; }
}
/* 上传文件卡片压暗：gradio File 把已传文件渲染成 tr.file 亮白行 */
.nle-side tr.file, .nle-side table tr.file td,
.nle-side .file-preview tr { background: #202226 !important;
  color: #e8e8ea !important; border-color: rgba(255,255,255,.08) !important; }
.nle-side tr.file a, .nle-side tr.file td { color: #e8e8ea !important; }
.nle-side tr.file td:first-child, .nle-side tr.file a {
  white-space: nowrap !important; overflow: hidden !important;
  text-overflow: ellipsis !important; max-width: 150px !important;
  display: inline-block !important; }
.nle-side tr.file:hover { background: #2a2c31 !important; }
.nle-side:last-child { display: flex !important; flex-direction: column !important;
                       min-height: 0 !important; overflow: hidden !important;
                       gap: 22px !important; }
.nle-side:last-child > * { margin: 0 !important; min-height: 0 !important; }
#clip_info { flex: 5 1 0 !important; height: auto !important;
             max-height: none !important; min-height: 0 !important;
             overflow-y: auto !important; }
#log_acc { flex: 6 1 0 !important; min-height: 0 !important;
           display: flex !important; flex-direction: column !important;
           flex-wrap: nowrap !important; overflow: hidden !important; }
#log_acc > .label-wrap { flex: 0 0 auto !important; }
#log_acc > :not(.label-wrap) { flex: 1 1 0 !important; min-height: 0 !important;
           display: flex !important; flex-direction: column !important;
           flex-wrap: nowrap !important; overflow: hidden !important; }
#log_acc > :not(.label-wrap) > * { flex: 1 1 0 !important; min-height: 0 !important; }
#trace_log { flex: 1 1 0 !important; height: auto !important;
             max-height: none !important; min-height: 0 !important;
             display: flex !important; flex-direction: column !important;
             flex-wrap: nowrap !important; overflow: hidden !important; }
#trace_log > *, #trace_log .form, #trace_log .gr-form, #trace_log .block {
             flex: 1 1 0 !important; min-height: 0 !important;
             display: flex !important; flex-direction: column !important;
             flex-wrap: nowrap !important; overflow: hidden !important; }
#trace_log label { flex: 1 1 0 !important; min-height: 0 !important;
             display: flex !important; flex-direction: column !important; }
#trace_log .input-container { flex: 1 1 0 !important; min-height: 0 !important;
             height: auto !important; display: flex !important;
             flex-direction: column !important; }
#trace_log textarea { flex: 1 1 0 !important; height: auto !important;
             min-height: 0 !important; max-height: none !important;
             overflow-y: auto !important; }

/* ===== 设计系统（build46）：字体栈 / 三级明度 / 文件卡片压暗 ===== */
.gradio-container, #nle-tab {
  font-family: Inter, "PingFang SC", "Microsoft YaHei", sans-serif;
}
.gradio-container h1, .gradio-container .prose h1 {
  font-size: 16px !important; font-weight: 600 !important;
  text-align: left !important; margin-left: 12px !important; }
  /* 标题与左栏严格左对齐（实测 h1 左缘 64 vs 左栏 76，+12 对齐 diff=0） */
/* side-box 标题 13px/600，正文 12px 拉开两级 */
.side-box .gr-markdown p { font-size: 13px; font-weight: 600;
                           color: #e8e8e8; margin: 0; }
.nle-side, .nle-side .gr-markdown { font-size: 12px; }
/* 白色上传文件卡片压暗：dropzone + 上传后 file-preview 全强制深色 */
#nle-tab .file-holder, #nle-tab [data-testid="file"],
#nle-tab .file-preview, #nle-tab .upload-container,
#nle-tab .file-size, #nle-tab .file-name {
  background: #202226 !important; color: #e8e8e8 !important;
  border-color: rgba(255,255,255,.08) !important; }
/* 时间码/刻度/时间段等宽数字 */
.tl-tick, .tl-tick span, .nle-tc, .nle-tc2, .tl-status,
.tl-hover span, .edl-tbl, #clip_info { font-variant-numeric: tabular-nums; }
/* 卡片标题（预处理/高级处理/日志/监视器）：13px/600，正文 12px/400 #999 拉开两级 */
#nle-tab .label-wrap { font-size: 13px !important; font-weight: 600 !important;
                       color: #e8e8e8 !important; }
.side-box .gr-markdown p:not(:has(strong)) { font-size: 12px; font-weight: 400;
                                             color: #999; }
/* 下拉框 hover 提亮 */
#nle-tab select:hover, #nle-tab .dropdown input:hover,
#nle-tab input[list]:hover, #nle-tab [role="combobox"]:hover {
  border-color: rgba(255,255,255,.2) !important; }
/* 处理中黄框消除：压住 gradio generating 高亮脉冲边/发光，
   轨道面板与轨道列外观与平时一致 */
#monitor_tl_box .generating, .tl-tracksel-box .generating,
.tl-tracksel-box.generating, .tl-panel.generating,
#tl_container .generating, #tl_container .generating *,
#monitor_tl_box .generating *, .tl-tracksel-box .generating * {
  box-shadow: none !important; animation: none !important; }
/* 视频源上传框固定尺寸（build65 用户要求上传前后大小不变）：
   gradio File 上传前是大拖放区、上传后缩成一行——外层定高 132px */
#video_src { height: 132px !important; min-height: 132px !important;
             max-height: 132px !important; }
#video_src > * { max-height: 132px !important; }
/* 片段卡按右栏实际可用宽度排版。只让卡片内部纵滚，不把日志挤出视口。 */
#clip_info { container: clip-card / inline-size; box-sizing: border-box;
  min-width: 0 !important; overflow-x: hidden !important; padding: 7px 9px !important; }
#clip_info :is(.html-container, .prose) { min-width: 0; padding: 0 !important;
  margin: 0 !important; white-space: normal; overflow: visible !important; }
#clip_info .ci-title { margin-bottom: 2px; line-height: 18px; }
#clip_info .ci-summary { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0 8px;
  margin-bottom: 3px; font-size: 11px; line-height: 16px; color: #b3bbc6; overflow-wrap: anywhere; }
#clip_info .ci-summary span { color: inherit; word-break: normal !important;
  white-space: normal !important; overflow-wrap: anywhere; }
#clip_info table.ci-tbl { display: table; table-layout: auto; width: 100%; margin: 0 !important;
  border: 0; border-collapse: collapse; border-spacing: 0; font-size: 12px; line-height: 16px; }
#clip_info .ci-tbl :is(tr, th, td) { border: none !important; background: transparent !important; }
#clip_info .ci-tbl :is(th, td) { padding: 1px 0 !important; text-align: left; vertical-align: middle;
  font-size: 12px; line-height: 16px; color: #bac2ce; font-weight: 400; }
#clip_info .ci-tbl th:not([colspan]) { width: 1%; padding-right: 5px !important;
  white-space: nowrap; word-break: normal; }
#clip_info .ci-tbl td + th { padding-left: 8px !important; }
#clip_info .ci-tbl td:not([colspan]) { width: 49%; }
#clip_info .ci-tbl .ci-group th { padding: 3px 0 !important;
  border-top: 1px solid #343943 !important; color: #e3e7ed; font-weight: 600; }
#clip_info .ci-assess-scores { font-variant-numeric: tabular-nums; }
#clip_info .ci-assess-total { margin-left: 8px; font-weight: 600; color: #f5a623 !important;
  white-space: nowrap !important; word-break: normal !important; }
#clip_info .ci-in { display: block; box-sizing: border-box; margin: 0; min-width: 0;
  width: 100%; background: #171a1f !important; color: #eef1f5 !important;
  border: 1px solid #414853 !important; border-radius: 4px !important;
  font-family: inherit; font-size: 12px; font-weight: 400; color-scheme: dark; }
#clip_info select.ci-in { height: 22px; line-height: normal; padding: 0 2px;
  appearance: auto; cursor: pointer; white-space: nowrap; }
#clip_info .ci-in:hover { border-color: #737f90 !important; }
#clip_info .ci-in:focus { border-color: #f5a623 !important; outline: none;
  box-shadow: 0 0 0 1px #f5a62345 !important; }
#clip_info .ci-in:disabled { opacity: .55; cursor: not-allowed; }
#clip_info .ci-desc { display: grid; grid-template-columns: auto minmax(0, 1fr);
  gap: 8px; align-items: start; margin-top: 4px; }
#clip_info .ci-desc-label { font-size: 12px; line-height: 22px; color: #bac2ce !important; }
#clip_info textarea.ci-in { height: 61px; min-height: 44px; max-height: 120px;
  resize: vertical; padding: 4px 6px; line-height: 17px; overflow-y: auto; }
/* 窄栏每行一对键值，复用同一张表与原生控件；长描述多留两行。 */
@container clip-card (max-width: 300px) {
  #clip_info table.ci-tbl, #clip_info .ci-tbl tbody { display: block; }
  #clip_info .ci-tbl tr { display: grid; grid-template-columns: 66px minmax(0, 1fr);
    align-items: center; }
  #clip_info .ci-tbl :is(td, th):not([colspan]) { min-width: 0; width: auto; }
  #clip_info .ci-tbl td + th { padding-left: 0 !important; }
  #clip_info .ci-tbl [colspan='4'] { grid-column: 1 / -1; }
  #clip_info .ci-desc { grid-template-columns: minmax(0, 1fr); gap: 0; }
  #clip_info textarea.ci-in { min-height: 72px; }
}

/* 两个处理入口和参数面板共用控件，不覆盖轨道、片段表或确认框。 */
#nle-tab :is(.settings-panel, #prep_row, #route_row) {
  --panel-text: #edf0f4; --panel-muted: #aeb5c0; --panel-accent: #f5a623;
  --panel-field: #23272e; --panel-line: #3d434d; --field-height: 38px;
  --input-background-fill: var(--panel-field); --input-text-color: var(--panel-text);
  --input-border-color: var(--panel-line); --input-radius: 6px;
  --block-info-text-color: var(--panel-muted); --block-label-text-color: var(--panel-text);
  --block-background-fill: transparent; --block-padding: 0; --block-border-width: 0;
  --block-shadow: none; --input-shadow: none; --input-shadow-focus: none;
  color-scheme: dark;
}
#main_row .side-box .md :is(p, strong) {
  color: #e8ebef !important; font-size: 14px !important; font-weight: 600;
  line-height: 22px; margin: 0;
}
#main_row .side-box :is(.block, .form, .gr-group, .prose) {
  border: 0 !important; padding: 0 !important; background: transparent !important;
  min-width: 0 !important; box-shadow: none !important;
}
/* Group 的 styler 单独绘制间隙底色；只清理面板内层，不覆盖控件的选中态。 */
#main_row .side-box .styler,
#nle-tab .settings-panel .modal-body .gr-group > .styler {
  background: transparent !important;
}
#main_row :is(#prep_row, #route_row), #route_pop_wrap .model-row {
  flex-wrap: nowrap !important; align-items: flex-end !important; gap: 8px !important;
  padding: 0 !important; margin: 0 !important; min-width: 0 !important;
  border: 0 !important; background: transparent !important; overflow: visible !important;
}
#main_row :is(#prep_row, #route_row) > .form, #route_pop_wrap .model-row > .form {
  flex: 1 1 0 !important; min-width: 0 !important;
}
#main_row :is(#prep_cfg_btn, #route_cfg_btn) {
  box-sizing: border-box; display: flex !important; align-items: center; justify-content: center;
  flex: 0 0 38px !important; width: 38px !important; min-width: 38px !important;
  margin: 0 !important; padding: 0 !important; font-size: 0 !important; gap: 0 !important;
}
/* Button 的 elem_id 在按钮本身；不要覆盖折叠标题、滑杆复位或隐藏组件的 display。 */
#nle-tab .settings-panel .modal-body :is(#model_refresh, #accel_refresh, #weight_install, #weight_refresh, #weight_cancel, #ai_runtime_install) {
  box-sizing: border-box; padding: 0 10px !important; gap: 6px !important;
  font-size: 14px !important; font-weight: 500; line-height: 22px !important;
  white-space: nowrap;
}
#main_row :is(#prep_cfg_btn, #route_cfg_btn),
#nle-tab .settings-panel .modal-body :is(#model_refresh, #accel_refresh, #weight_install, #weight_refresh, #weight_cancel, #ai_runtime_install) {
  height: var(--field-height) !important; min-height: var(--field-height) !important;
  border-radius: var(--input-radius) !important; box-shadow: none !important;
}
#main_row :is(#prep_cfg_btn, #route_cfg_btn),
#nle-tab .settings-panel .modal-body :is(#model_refresh, #accel_refresh, #weight_refresh, #weight_cancel, #ai_runtime_install) {
  border: 1px solid var(--panel-line) !important;
  background: #292e35 !important; color: var(--panel-text) !important;
}
#main_row :is(#prep_cfg_btn, #route_cfg_btn):not(:disabled):hover,
#nle-tab .settings-panel .modal-body :is(#model_refresh, #accel_refresh, #weight_refresh, #weight_cancel, #ai_runtime_install):not(:disabled):hover {
  border-color: var(--panel-accent) !important; background: #353638 !important;
}
#main_row :is(#prep_cfg_btn, #route_cfg_btn) img,
#nle-tab .settings-panel :where(.pop-close, #model_refresh) img {
  width: 18px !important; height: 18px !important; margin: 0 !important;
  filter: brightness(0) invert(.91) !important; flex: none;
}
#route_pop_wrap #model_refresh {
  flex: 0 0 78px !important; min-width: 78px !important; align-self: flex-end !important;
}
/* Gradio 将 combobox 嵌在多层 wrap 内。只让最外层承担边线和焦点。 */
#nle-tab :is(.settings-panel, #prep_row, #route_row) .wrap:has([role="combobox"]) {
  display: flex; align-items: center; flex-wrap: nowrap !important; box-sizing: border-box;
  width: 100%; min-width: 0 !important; min-height: var(--field-height) !important;
  height: var(--field-height) !important; padding: 0 10px !important;
  background: var(--panel-field) !important; color: var(--panel-text) !important;
  border: 1px solid var(--panel-line) !important; border-radius: var(--input-radius) !important;
  box-shadow: none !important;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) .wrap:has([role="combobox"]):hover {
  border-color: #626c7a !important;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) .wrap:has([role="combobox"]):focus-within {
  border-color: var(--panel-accent) !important;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) :is(.wrap-inner, .secondary-wrap, .border-none, [role="combobox"]) {
  box-sizing: border-box; min-width: 0 !important; width: 100% !important;
  border: none !important; padding: 0 !important; background: transparent !important;
  box-shadow: none !important;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) input[role="combobox"] {
  font-size: 14px !important; line-height: 22px !important; color: var(--panel-text) !important;
  white-space: nowrap !important; text-overflow: ellipsis;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) :is(ul.options, [role="listbox"]) {
  background: #20242b !important; border: 1px solid #454c56 !important;
  border-radius: 7px !important; padding: 4px !important;
  box-shadow: 0 8px 24px #0007 !important;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"] + [role="option"] {
  margin-top: 6px !important;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) button:focus-visible,
#nle-tab .settings-panel input:is([type="checkbox"], [type="range"]):focus-visible {
  outline: 2px solid #ffbc51 !important; outline-offset: 2px;
}

/* 仅处理设置面板。Group 的内外两层可能有同一个 id 和 class，
   遮罩只铺一次；标题在滚动区外，内容超高时只滚动正文。 */
#nle-tab .settings-panel.pop-wrap {
  --panel-padding: 18px; --settings-gap: 8px; --panel-gap: var(--settings-gap); --layout-gap: var(--panel-gap);
  border-radius: 0 !important; overflow: visible !important;
}
#nle-tab .settings-panel .settings-panel { background: transparent !important; }
/* device_ui.CSS 在编辑器样式之后加载，通用页也使用可缩放的面板间距。 */
#nle-tab .settings-panel .modal-body { --panel-gap: var(--settings-gap) !important; }
#nle-tab .settings-panel :is(.modal-head:has(.modal-head), .modal-body:has(.modal-body)) {
  display: contents !important;
}
#nle-tab .settings-panel .modal-head {
  display: flex; flex-flow: row nowrap !important; align-items: center !important;
  box-sizing: border-box; flex: none !important; min-width: 0 !important;
  justify-content: space-between !important; gap: 10px !important;
  margin: 0 !important; padding: 8px 12px 8px var(--panel-padding) !important;
  border-bottom: 1px solid #373c44; border-radius: 12px 12px 0 0; background: #20242a;
}
#nle-tab .settings-panel :is(.panel-title, .modal-desc, .prose, .md) {
  padding: 0 !important; margin: 0 !important; white-space: normal;
  color: var(--panel-text); background: transparent !important;
}
#nle-tab .settings-panel .panel-title { flex: 1 1 0 !important; min-width: 0 !important; }
#nle-tab .settings-panel .settings-heading {
  display: flex; align-items: baseline; gap: 10px; min-width: 0; white-space: nowrap;
}
#nle-tab .settings-panel .settings-version {
  min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  color: #adb6c3; font-size: 13px; line-height: 18px; font-weight: 400; font-variant-numeric: tabular-nums;
  cursor: text; -webkit-user-select: all; user-select: all;
}
#nle-tab .settings-panel .panel-title h2 {
  font-size: 19px !important; line-height: 28px !important; font-weight: 600 !important;
  margin: 0 !important; padding: 0 !important; color: #f4f5f7 !important;
}
#nle-tab .settings-panel .pop-close {
  flex: 0 0 34px !important; min-width: 34px !important; height: 34px !important;
  min-height: 34px !important; padding: 0 !important; margin: 0 !important; gap: 0 !important;
  font-size: 0 !important; background: transparent !important; box-shadow: none !important;
  border-radius: 6px !important; border: none !important;
}
#nle-tab .settings-panel .pop-close img { width: 13px !important; height: 13px !important; opacity: .82; }
#nle-tab .settings-panel .pop-close:hover { background: #343942 !important; }
#nle-tab .settings-panel .modal-card .modal-body:not(:has(.modal-body)) {
  --block-label-background-fill: transparent !important;
  --block-title-background-fill: transparent !important;
  box-sizing: border-box; width: 100% !important; min-width: 0 !important; min-height: 0 !important;
  display: flex !important; flex: 1 1 auto !important; flex-flow: column nowrap !important;
  align-items: stretch !important; justify-content: flex-start !important; gap: var(--panel-gap) !important;
  margin: 0 !important; padding: 10px var(--panel-padding) 14px !important;
  overflow: hidden auto !important; overflow-anchor: none; scroll-padding-block: 16px; scroll-behavior: auto;
  overscroll-behavior: contain; scrollbar-width: thin; scrollbar-color: #4c5360 transparent;
}
#nle-tab .settings-panel .modal-body:not(:has(.modal-body)) > * {
  margin: 0 !important; flex: none !important; min-width: 0 !important;
}
/* 日志信箱保留在 DOM 中；不让绝对定位的输入框撑宽设置页。 */
#nle-tab .settings-panel .modal-body #weight_notice.tl-hidden {
  inset-inline-start: 0 !important; width: 1px !important; max-width: 1px !important;
  overflow: hidden !important;
}
/* Gradio 用表单间隙露出的底色做分隔条；这里留真实空白，不叠底或边线。 */
#nle-tab .settings-panel .modal-body :is(.form, .gr-form, .gr-group, .block, .gr-accordion) {
  min-width: 0 !important; border: 0 !important; padding: 0 !important; margin: 0 !important;
  background: transparent !important; box-shadow: none !important; overflow: visible !important;
}
#nle-tab .settings-panel .modal-body :is(.settings-stack, .form, .gr-form, .gr-group) {
  gap: var(--panel-gap) !important; flex-flow: column nowrap !important;
}
#nle-tab .settings-panel .modal-body :is(.settings-stack, .form, .gr-form) > * {
  flex: none !important; min-width: 0 !important; max-width: 100% !important;
}
#nle-tab .settings-panel .settings-pair { gap: 8px 20px !important; flex-wrap: wrap !important; }
/* Row 的直接子项是两列而非滑杆。按行底对齐，说明换行时不截字。 */
#nle-tab .settings-panel .settings-pair:has(#min_clip_d):has(#max_clip_d) {
  align-items: flex-end !important;
}
/* 相邻输入有时共用 Gradio 的 form；宽屏并排，窄屏按内容宽度换行。 */
#nle-tab .settings-panel .modal-body .cloud-pair,
#nle-tab .settings-panel .modal-body .cloud-pair :is(.form, .gr-form) {
  flex-flow: row wrap !important; align-items: flex-end !important; gap: 8px 14px !important;
}
#nle-tab .settings-panel .cloud-pair :is(#advanced_provider, #assess_provider) {
  flex: 1 1 190px !important;
}
#nle-tab .settings-panel .cloud-pair :is(#advanced_api_key, #assess_api_key) {
  flex: 1.2 1 254px !important;
}
#nle-tab .settings-panel .cloud-pair input[type="password"]::placeholder { color: #c4cbd6; opacity: 1; }
#nle-tab .settings-panel .cloud-pair:not(:has(input)) { display: none !important; }
#nle-tab .settings-panel .modal-body .modal-desc :is(code, code *) {
  color: #ffe1a7 !important; background: #303640 !important; overflow-wrap: anywhere;
  padding: 1px 4px; border-radius: 4px; font-size: .95em;
}
#nle-tab .settings-panel .modal-desc p {
  font-size: 14px !important; line-height: 22px !important; margin: 0 !important;
  color: var(--panel-muted) !important; text-wrap: pretty;
}
#nle-tab .settings-panel .modal-desc strong {
  color: #ffbf57 !important; font-size: 15px; font-weight: 600; margin-right: 8px;
}
#nle-tab .settings-panel .modal-body .merge-heading:not(:has(.merge-heading)) {
  border-top: 1px solid #373c44 !important; padding-top: 16px !important;
}
#nle-tab .settings-panel .modal-body :is(label, legend, .label, .block span) {
  color: var(--panel-text); font-size: 14px; line-height: 21px;
}
#nle-tab .settings-panel .modal-body :is(label, label.has-info, legend, .label):not(:has(input[type="radio"])) {
  background: transparent !important;
}
#nle-tab .settings-panel .modal-body :is(.info, .info *, .block-info, .block-info *) {
  color: var(--panel-muted) !important; font-size: 13px !important; line-height: 19px !important;
  font-weight: 400 !important; margin: 0 !important;
}
#nle-tab .settings-panel .modal-body .quality-filters:not(:has(.quality-filters)) {
  border-top: 1px solid #373c44 !important; border-radius: 0 !important;
  background: transparent !important; padding: 10px 0 0 !important;
}
#nle-tab .settings-panel .quality-filters > .label-wrap {
  padding: 6px 0 !important; background: transparent !important;
}
#nle-tab .settings-panel .quality-filters > .label-wrap span {
  font-size: 15px !important; color: #e7ebf1 !important; font-weight: 600;
}
#nle-tab .settings-panel .quality-filters > .label-wrap:hover span { color: #ffbf57 !important; }
#nle-tab .settings-panel .quality-filters .form { row-gap: 8px !important; }
#nle-tab .settings-panel .quality-filters .form .settings-slider { margin-bottom: 8px !important; }
/* 原生 radio 与复选框统一实心选中；整块 label 响应鼠标，仍能用方向键切换。 */
#nle-tab .settings-panel .modal-body input:is([type="radio"], [type="checkbox"]) {
  appearance: none !important; -webkit-appearance: none !important; box-sizing: border-box;
  flex: 0 0 14px; width: 14px !important; height: 14px !important; min-width: 14px !important;
  margin: 0 !important; padding: 0 !important; cursor: pointer; box-shadow: none !important;
  border: 1.5px solid #929ba9 !important; border-radius: 50% !important;
  background: transparent !important;
}
#nle-tab .settings-panel .modal-body input:is([type="radio"], [type="checkbox"]):checked {
  background: var(--panel-accent) !important; border-color: var(--panel-accent) !important;
}
#nle-tab .settings-panel .modal-body label:has(input[type="checkbox"]) {
  width: 100%; box-sizing: border-box; min-height: 28px; gap: 7px !important;
  cursor: pointer; font-weight: 500;
}
#nle-tab .settings-panel .modal-body label:hover input[type="checkbox"]:enabled {
  border-color: var(--panel-accent) !important;
}
#nle-tab .settings-panel .settings-choice .wrap {
  display: grid !important; grid-auto-rows: 1fr;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 164px), 1fr));
  gap: 6px !important; width: 100%; padding: 0 !important;
}
#nle-tab .settings-panel .settings-choice .wrap label,
#nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"] {
  display: flex !important; align-items: center; justify-content: flex-start;
  width: 100%; min-width: 0; min-height: 36px !important; padding: 6px 10px !important; gap: 7px !important;
  font-size: 14px !important; line-height: 22px !important; color: var(--panel-text) !important;
  white-space: normal; overflow-wrap: anywhere;
  cursor: pointer; box-sizing: border-box; margin: 0 !important;
  border: 1px solid var(--panel-line) !important; border-radius: 7px !important;
  background: var(--panel-field) !important; box-shadow: none !important;
}
#nle-tab .settings-panel .settings-choice .wrap label span,
#nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"] span {
  color: inherit !important; font: inherit !important;
}
#nle-tab .settings-panel .settings-choice .wrap label:hover,
#nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"]:is(:hover, .active, .highlighted) {
  border-color: #697483 !important; background: #343b44 !important;
}
#nle-tab .settings-panel .settings-choice .wrap label:has(input:checked),
#nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"]:is(.selected, [aria-selected="true"]) {
  background: #372e21 !important; border-color: #bc8737 !important;
  color: #ffca72 !important; font-weight: 600 !important;
}
#nle-tab .settings-panel .settings-choice .wrap label:has(input:focus-visible),
#nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"]:focus-visible {
  outline: 2px solid #ffbc51 !important; outline-offset: 2px;
}
/* 密码框和独立数字框保持原生输入，只有滑杆附带的数字框采用紧凑尺寸。 */
#nle-tab .settings-panel .modal-body :is(textarea, input[type="password"], input[type="number"]):not(.settings-slider *) {
  box-sizing: border-box; min-width: 0 !important; padding: 6px 10px !important;
  min-height: var(--field-height) !important; line-height: 22px !important;
  font-size: 14px !important; color: var(--panel-text) !important;
  border-radius: var(--input-radius) !important; box-shadow: none !important;
  background: var(--panel-field) !important; border: 1px solid var(--panel-line) !important;
}
#nle-tab .settings-panel .modal-body :is(textarea, input[type="password"], input[type="number"]):not(.settings-slider *):hover:not(:focus) {
  border-color: #626c7a !important;
}
#nle-tab .settings-panel .modal-body :is(textarea, input[type="password"], input[type="number"]):not(.settings-slider *):focus {
  border-color: var(--panel-accent) !important;
}
/* Gradio 的 24px 外壳默认会截断数字框和复位按钮，三者使用同一边框盒高度。 */
#nle-tab .settings-panel .modal-body .settings-slider .tab-like-container {
  display: flex !important; flex: none !important; align-items: center !important;
  flex-wrap: nowrap !important; gap: 4px !important; overflow: visible !important;
  box-sizing: border-box !important; height: 28px !important; min-height: 28px !important;
  max-height: none !important; width: max-content !important; padding: 0 !important;
  background: transparent !important; border: none !important; box-shadow: none !important;
}
#nle-tab .settings-panel .modal-body .settings-slider .tab-like-container input[type="number"],
#nle-tab .settings-panel .modal-body .settings-slider .tab-like-container button {
  box-sizing: border-box !important; min-height: 28px !important; height: 28px !important;
  max-height: 28px !important; flex: none !important; margin: 0 !important;
  padding: 0 4px !important; font-size: 14px !important; line-height: 26px !important;
  text-align: center !important; font-variant-numeric: tabular-nums;
  border: 1px solid var(--panel-line) !important; border-radius: 5px !important;
  background: var(--panel-field) !important; color: var(--panel-text) !important;
  box-shadow: none !important;
}
#nle-tab .settings-panel .modal-body .settings-slider .tab-like-container input[type="number"] {
  width: 64px !important; min-width: 64px !important; max-width: 64px !important;
  appearance: textfield !important; -moz-appearance: textfield !important;
}
#nle-tab .settings-panel .modal-body .settings-slider input[type="number"]::-webkit-inner-spin-button,
#nle-tab .settings-panel .modal-body .settings-slider input[type="number"]::-webkit-outer-spin-button {
  -webkit-appearance: none !important; margin: 0 !important;
}
#nle-tab .settings-panel .modal-body .settings-slider .tab-like-container button {
  width: 28px !important; min-width: 28px !important; padding: 0 !important;
  display: inline-flex !important; align-items: center; justify-content: center;
  color: #c1c8d4 !important;
}
#nle-tab .settings-panel .modal-body .settings-slider .tab-like-container :is(input[type="number"]:focus, button:hover) {
  border-color: var(--panel-accent) !important; color: #ffcb74 !important;
}
#nle-tab .settings-panel .settings-slider input[type="range"] {
  appearance: none !important; -webkit-appearance: none !important;
  flex: 1 1 auto; min-width: 0; padding: 0 !important; cursor: pointer;
  height: 20px !important; border: 0 !important; box-shadow: none !important;
  background: transparent !important; accent-color: var(--panel-accent);
}
#nle-tab .settings-panel input[type="range"]::-webkit-slider-runnable-track {
  height: 4px !important; border-radius: 2px !important; background: #4c5460 !important;
}
#nle-tab .settings-panel input[type="range"]::-webkit-slider-thumb {
  -webkit-appearance: none !important; border: 0 !important; border-radius: 50% !important;
  width: 14px !important; height: 14px !important; margin-top: -5px !important;
  background: var(--panel-accent) !important; box-shadow: none !important;
}
#nle-tab .settings-panel input[type="range"]::-moz-range-track {
  height: 4px; border-radius: 2px; background: #4c5460;
}
#nle-tab .settings-panel input[type="range"]::-moz-range-thumb {
  width: 14px; height: 14px; border: none; border-radius: 50%; background: var(--panel-accent);
}
@media (max-width: 520px), (max-height: 600px) {
  #nle-tab .settings-panel.pop-wrap { --settings-gap: 7px; --panel-padding: 12px; }
  #nle-tab .settings-panel .modal-head { padding-block: 7px !important; }
  #nle-tab .settings-panel .modal-card .modal-body:not(:has(.modal-body)) { padding-block: 8px !important; }
  #nle-tab .settings-panel .settings-choice .wrap label,
  #nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"] { padding-inline: 8px !important; gap: 6px !important; }
}

/* 只标记真实运行的按钮，交叉禁用的按钮保持静止。 */
#main_row button.nle-running {
  position: relative; overflow: hidden; isolation: isolate;
  opacity: 1 !important; cursor: progress !important;
  background: #f5b547 !important; color: #201606 !important;
  border-color: #f4be65 !important; box-shadow: inset 0 -2px 0 #966210;
}
#main_row button.nle-running::after {
  content: ''; pointer-events: none; position: absolute; inset: 0 auto 0 0;
  width: 42%; transform: translateX(-110%);
  background: linear-gradient(110deg, transparent, rgba(255,255,255,.32), transparent);
  animation: nle-sheen 1.85s ease-in-out infinite;
}
#main_row button.nle-running img {
  transform-origin: 50% 75%; animation: nle-clap 1.35s ease-in-out infinite;
}
#main_row .side-box button.btn-run.nle-running img {
  animation-name: nle-play;
}
@keyframes nle-sheen { 75%,100% { transform: translateX(260%); } }
@keyframes nle-clap {
  0%,45%,100% { transform: rotate(0); }
  18% { transform: translateY(-2px) rotate(-13deg); }
  31% { transform: rotate(6deg); }
}
@keyframes nle-play {
  0%,100% { transform: translateX(-2px); }
  50% { transform: translateX(2px) scale(1.1); }
}
@media (prefers-reduced-motion: reduce) {
  #main_row button.nle-running img, #main_row button.nle-running::after,
  #trace_log.breathing, .tl-prog-fill { animation: none !important; }
  #main_row button.nle-running::after { display: none; }
}

/* 编辑工作区：固定侧栏比例，宽屏增量留给画面与时间轴。 */
#nle-tab {
  --studio-surface: #191c20; --studio-field: #23272d; --studio-edge: #333941;
  --studio-text: #e5e9ef; --studio-dim: #a2abba; --studio-gold: #f6b34a;
  font-family: 'Segoe UI', 'Microsoft YaHei UI', 'Noto Sans CJK SC', sans-serif;
}
.main.fillable.app { padding-block: 0 !important; }
#nle-tab #main_row { height: calc(100dvh - 24px); gap: 10px !important; }
#main_row .nle-side {
  background: transparent; padding: 0; gap: 10px !important; box-sizing: border-box;
  flex: 0 0 clamp(216px, 20vw, 336px) !important;
}
#main_row .nle-side:last-child { flex-basis: clamp(250px, 25vw, 400px) !important; }
#main_row .nle-center { flex: 1 1 0 !important; min-width: 400px !important; gap: 10px !important; }
#main_row :is(#tl_container, #monitor_tl_box) { min-width: 0 !important; padding: 5px !important; }
#main_row :is(.side-box, #clip_info, #log_acc, #vid_acc, #tl_container, #monitor_tl_box) {
  background: var(--studio-surface) !important; border: 1px solid var(--studio-edge) !important;
  border-radius: 8px !important; box-shadow: none !important; box-sizing: border-box;
}
#main_row .nle-side > :is(.side-box, #vid_acc, #log_acc, #clip_info) { padding: 12px !important; }
#nle-tab #main_row .nle-side > .side-box > .side-box { border: 0 !important; background: transparent !important; padding: 0 !important; }
#main_row :is(#monitor_tl_box, #tl_container) > :is(#monitor_tl_box, #tl_container) { border: 0 !important; padding: 0 !important; }
#main_row .nle-side:has(> #assess_cfg_btn) {
  display: grid !important; grid-template-columns: minmax(0,1fr);
  grid-template-rows: auto auto auto minmax(0,1fr) auto auto auto; gap: 10px !important;
}
#main_row .nle-side > :is(.side-box, #vid_acc, #log_acc, #clip_info, #output_row) { margin: 0 !important; }
#main_row :is(.side-box .md p, .ci-title, #vid_acc > .label-wrap, #log_acc > .label-wrap) {
  padding-left: 0 !important; font-size: 14px !important; font-weight: 600 !important;
  letter-spacing: .02em; color: var(--studio-text) !important; line-height: 22px !important;
}
#main_row :is(.side-box .md p, .ci-title, #vid_acc > .label-wrap, #log_acc > .label-wrap)::before { display: none; }
#main_row :is(#prep_row, #route_row) { margin-top: 7px !important; }
#main_row .side-box button.btn-run, #main_row :is(#render_btn, #export_btn, #download_track, #assess_cfg_btn) {
  box-sizing: border-box; width: 100% !important; height: 36px !important; min-height: 36px !important;
  min-width: 0 !important; display: inline-flex; align-items: center; justify-content: center; gap: 7px;
  padding: 0 6px !important; font: 600 13px/1.3 'Segoe UI', 'Microsoft YaHei UI', sans-serif !important;
  white-space: nowrap !important; border: 1px solid #414852 !important; border-radius: 6px !important;
  box-shadow: none !important; transition: background-color .14s, border-color .14s, color .14s;
}
#main_row :is(#render_btn, #export_btn, #download_track, #assess_cfg_btn):not(.nle-running) {
  color: var(--studio-text) !important; background: var(--studio-field) !important;
}
#main_row .side-box button.btn-run:not(.nle-running):not(:disabled) {
  color: #241907 !important; background: var(--studio-gold) !important; border-color: #ffc56d !important;
}
#main_row .side-box button.btn-run:not(.nle-running):not(:disabled):hover { background: #ffc568 !important; cursor: pointer; }
#main_row .side-box button.btn-run:focus-visible { outline: 2px solid #ffcb78 !important; outline-offset: 2px; }
#main_row :is(#render_btn, #export_btn, #download_track, #assess_cfg_btn):not(:disabled):hover {
  background: #303740 !important; border-color: #76808d !important; cursor: pointer;
}
#main_row :is(#render_btn, #export_btn, #download_track, #assess_cfg_btn, .btn-run):disabled:not(.nle-running) {
  background: #1a1c20 !important; color: #828b97 !important; border-color: #2c3037 !important;
  opacity: 1 !important; cursor: not-allowed;
}
#main_row :is(#render_btn, #export_btn, #download_track, .btn-run) :is(img, svg) { width: 16px !important; height: 16px !important; }
#main_row :is(#render_btn, #export_btn):not(.nle-running) img { filter: brightness(0) invert(.88) !important; }
#main_row .side-box button.btn-run img { filter: brightness(0) !important; }
#main_row .side-box button.btn-run:disabled:not(.nle-running) img { filter: brightness(0) invert(.55) !important; }
#main_row :is(#render_btn, #export_btn):disabled img { opacity: .6; }
#main_row #output_row { display: grid !important; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 8px !important; }
#main_row #output_row .download-slot { min-width: 0 !important; padding: 0 !important; border: 0 !important; background: transparent !important; }
#main_row #output_row .html-container { width: 100% !important; padding: 0 !important; margin: 0 !important; }
#main_row .nle-side:has(> #assess_cfg_btn) button:is(#export_btn,#render_btn,#download_track) {
  height: 36px !important; min-height: 36px !important; margin: 0 !important;
}
#main_row .nle-side > #render_btn { grid-row: 5; }
#main_row .nle-side > #output_row { grid-row: 6; }
#main_row .nle-side > #assess_cfg_btn { grid-row: 7; }
#main_row .nle-side > #assess_cfg_btn { margin: 0 !important; bottom: 0; }
/* 空态不过度留白；有选区时优先给信息卡，日志始终有自己的滚动视口。 */
#main_row #clip_info { flex: 0 1 78px !important; overscroll-behavior: contain; }
#main_row #clip_info:has(.ci-tbl) { flex-basis: min(66%, 490px) !important; }
#main_row #clip_info .ci-title { display: flex; justify-content: space-between; align-items: baseline;
  gap: 8px; white-space: nowrap; margin: 0; }
#main_row #clip_info .ci-origin { color: var(--studio-dim); line-height: 18px;
  font-size: 12px; font-weight: 400; overflow: hidden; text-overflow: ellipsis; white-space: nowrap !important; }
#main_row #clip_info .ci-summary { margin: 7px 0 9px; gap: 2px 10px; line-height: 22px;
  padding-bottom: 9px; border-bottom: 1px solid #333941; justify-content: space-between; }
#main_row #clip_info .ci-summary .ci-v { color: #f1f3f6; font: 600 15px/22px Consolas, monospace; }
#main_row #clip_info .ci-summary .ci-duration { color: #ffcb78; font-size: 13px; font-weight: 500; }
#main_row #clip_info select[data-field=scene_type] { font-weight: 600; color: #ffd28a !important; }
#main_row #clip_info .ci-in:has(option[value='']:checked) { color: #a6b0be !important; font-weight: 400; }
#main_row #clip_info option { color: #edf1f5; background: #20242a; }
#main_row #clip_info .ci-tbl { border-collapse: separate; border-spacing: 0 3px; }
#main_row #clip_info .ci-tbl td + th { padding-left: 8px !important; }
#main_row #clip_info .ci-tbl th:not([colspan]) { padding-right: 6px !important; }
#main_row #clip_info .ci-tbl :is(th, td) { font-size: 12px !important; }
#main_row #clip_info .ci-title + div:not(.ci-summary) { color: #a2abba !important; margin-top: 8px; }
#main_row #clip_info .ci-tbl tbody { margin: 0 !important; padding: 0 !important; }
#main_row #clip_info .ci-group th { padding-block: 7px !important; }
#main_row #clip_info select.ci-in { height: 26px; }
#main_row #log_acc { flex: 1 1 0 !important; min-height: 132px !important; }
#main_row #log_acc:has(> .label-wrap[aria-expanded=false]) { flex: none !important; min-height: 0 !important; }
#main_row .nle-side:has(#log_acc > .label-wrap[aria-expanded=false]) #clip_info { flex-grow: 1 !important; }
#main_row :is(#vid_acc, #log_acc) > .label-wrap { background: transparent !important; }
#main_row :is(#vid_acc, #log_acc) > .label-wrap span { color: var(--studio-text); font-weight: 600; }
#main_row #clip_info :is(.ci-in, .ci-desc-label) { font-size: 13px; }
/* 仅重置场景表：Gradio 的 prose 和旧四维表会给行、单元格重复加留白。 */
#main_row #clip_info table.ci-tbl[data-ratings],
#main_row #clip_info table.ci-tbl[data-ratings] :is(tbody,tr,th,td) {
  box-sizing: border-box; padding: 0 !important; margin: 0 !important; border: 0 !important;
  border-spacing: 0 !important; min-width: 0 !important; width: auto !important;
  min-height: 0 !important; height: auto !important; line-height: 18px !important;
}
#main_row #clip_info table[data-ratings], #main_row #clip_info table[data-ratings] tbody { display: block !important; }
#main_row #clip_info table[data-ratings] tr { display: grid !important; grid-template-columns: 64px minmax(0, 1fr);
  align-items: center; gap: 8px; }
#main_row #clip_info table[data-ratings] :is(th,td) { display: block; font-size: 13px !important; color: #b7c0cb; }
#main_row #clip_info table[data-ratings] td[colspan] { grid-column: 1 / -1; }
#main_row #clip_info table[data-ratings] .ci-scene-row th { color: #eef2f7; font-weight: 600; }
#main_row #clip_info .ci-scene-row td { display: flex !important; align-items: center; gap: 4px 10px; flex-wrap: wrap; }
#main_row #clip_info .ci-scene-row select { flex: 1 1 82px; height: 30px; font-size: 14px; }
#main_row #clip_info .ci-members { font-size: 12px; color: #b1bac7; overflow-wrap: anywhere; }
#main_row #clip_info table.ci-tbl[data-ratings] tbody.ci-physical-list { padding: 7px 0 !important; }
#main_row #clip_info table.ci-tbl[data-ratings] tr.ci-physical { grid-template-rows: 24px; }
#main_row #clip_info table[data-ratings] .ci-physical td[data-level] {
  display: grid !important; grid-template-columns: 52px 2.2em; align-items: center;
  justify-content: start; gap: 10px; white-space: nowrap !important; color: #e3e8ee; }
#main_row #clip_info .ci-physical td span { display: block; width: 52px; height: 4px; border-radius: 2px;
  padding: 0 !important; margin: 0 !important;
  background: linear-gradient(90deg, #a1b2c5 var(--level,0%), #393f48 0%);
  mask-image: repeating-linear-gradient(to right,black 0px 16px, transparent 16px 18px); }
#main_row #clip_info .ci-physical td[data-level='低'] { --level: 33%; }
#main_row #clip_info .ci-physical td[data-level='中'] { --level: 66%; }
#main_row #clip_info .ci-physical td[data-level='高'] { --level: 100%; }
/* 综合独占一行，四项按两列排列；窄卡把五字标题放到下拉框上方。 */
#main_row #clip_info .ci-grades { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 6px var(--ci-gap); padding: 8px 0 0; margin: 0; border-top: 1px solid #333941; }
#main_row #clip_info .ci-grades label { display: grid; grid-template-columns: 68px minmax(0,1fr);
  align-items: center; gap: 2px 5px; min-width: 0; margin: 0 !important; padding: 0 !important;
  color: #bdc6d0; font: inherit; white-space: nowrap; }
#main_row #clip_info .ci-grades label span { font-size: 13px !important; white-space: nowrap !important; }
#main_row #clip_info .ci-grades label:not(:first-child) { display: flex; flex-wrap: wrap; }
#main_row #clip_info .ci-grades label:not(:first-child) span { flex: 0 0 68px; }
#main_row #clip_info .ci-grades label:not(:first-child) select { flex: 1 0 min(76px, 100%); }
#main_row #clip_info .ci-grades label:first-child { grid-column: 1 / -1; font-weight: 600; color: #edf0f4; }
#main_row #clip_info select[data-grade='综合']:not(:has(option[value='']:checked)) {
  color: #ffd28a !important; font-weight: 600; }
#main_row #clip_info .ci-desc { padding-top: 4px; }
#main_row #clip_info .ci-desc textarea { padding: 6px 8px; line-height: 20px; }
#main_row #clip_info [data-ratings] + .ci-desc { grid-template-columns: 64px minmax(0,1fr); }
#main_row #clip_info [data-ratings] + .ci-desc textarea { height: 76px; }
@media (max-width: 1280px) {
  #main_row #clip_info .ci-summary .ci-v { font-size: 13px; }
  #main_row #clip_info [data-ratings] + .ci-desc { grid-template-columns: minmax(0,1fr); }
}
#main_row .side-box:has(#route_row) .md p:has(strong) { color: #bdc6d0 !important; font-size: 12px !important; font-weight: 400 !important; }
@media (min-height: 891px) {
  #main_row #vid_acc #video_src, #main_row #vid_acc #video_src button.upload-container {
    height: var(--upload-height) !important; min-height: var(--upload-height) !important; max-height: var(--upload-height) !important;
  }
  #main_row .nle-side:has(> #assess_cfg_btn) { gap: clamp(10px, 1.2dvh, 14px) !important; }
}
@media (min-height: 751px) {
  #main_row #vid_acc #video_src { --upload-height: clamp(104px, calc(36dvh - 160px), 232px); }
  #main_row .nle-side:has(> #assess_cfg_btn) > .side-box { padding-block: clamp(12px, 1.8dvh, 22px) !important; }
}
@media (max-height: 630px) {
  #main_row .nle-side > :is(#clip_info, #log_acc) { padding: 8px 10px !important; }
  #main_row #clip_info:has(.ci-tbl) { flex-basis: 65% !important; }
}
#main_row #trace_log { margin-top: 8px !important; padding: 0 !important; border-radius: 5px !important;
  background: #101317 !important; border: 1px solid #303640 !important; }
#main_row #trace_log textarea { background: transparent !important; padding: 10px !important; font-size: 12px !important;
  line-height: 1.68 !important; text-align: left !important; color: #c3cbd6 !important; overflow-wrap: anywhere; }
#main_row #trace_log textarea::placeholder { color: #98a2b0; text-align: left; }
#main_row #log_acc.is-working > .label-wrap::before { content: ''; display:block !important; left: 40px; width: 7px; height: 7px; border-radius: 50%;
  background: #ffc261; box-shadow: 0 0 8px #f5a623; animation: studio-pulse 1.55s ease-in-out infinite; }
#main_row #trace_log.breathing { animation: nle-breathe 1.55s ease-in-out infinite !important;
  border-color: #996e34 !important; }
@keyframes studio-pulse { 0%,100% { opacity: .28; transform: scale(.82); } 50% { opacity: 1; transform: scale(1.08); } }
@media (prefers-reduced-motion: reduce) {
  #main_row #log_acc.is-working > .label-wrap::before, #main_row #trace_log.breathing { animation: none !important; }
}
#agent_prog { display: none !important; }
#tl_container .tl-status { padding-inline: 10px; gap: 14px; color: var(--studio-dim); background: #191c20; }
#tl_container .tl-status .nle-tc2 { flex: none; font: 500 12px/1.4 Consolas, monospace; color: #dce3ed; }
#tl_container .tl-progress-text { flex: 1 1 auto; min-width: 0; text-align: right; color: #ffcb78;
  font: 500 12px/1.4 'Segoe UI','Microsoft YaHei UI',sans-serif; font-variant-numeric: tabular-nums;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
#tl_container .tl-clip { border-radius: 4px; }
#tl_container .tl-clip:not(.sel):not(.sel-set) { box-shadow: inset 0 0 0 1px #aa8145; background: #5d4729 !important; }
#tl_container .tl-clip:not(.sel):not(.sel-set):hover { background: #7a5930 !important; }
#tl_container .tl-clip:not(.sel) span { color: #ffdfaa; }
#tl_container .tl-clip.sel { box-shadow: none; outline-width: 1px; }
#tl_container .tl-clip.sel span { color: #271a06; }
.tl-hover { pointer-events: none; width: 160px; padding: 5px; border-radius: 7px; }
.tl-hover img, .tl-hover canvas { width: 160px; height: 90px; object-fit: contain; background: #090b0d; }
.tl-hover span { font: 12px/1.6 Consolas, monospace; text-align: center; }
.tl-menu .tl-menu-item { padding: 7px 16px; font-size: 13px; }
.tl-menu [data-m=play] { font-weight: 600; border-bottom: 1px solid #363b42; }
/* 设置共用导航和尺寸，表单各自只挂载一次。 */
#nle-tab .settings-nav-wrap {
  flex: none !important; min-width: 0 !important; margin: 0 !important; padding: 0 !important;
  background: transparent !important; overflow: visible !important;
}
#nle-tab .settings-nav { display: flex; align-items: center; padding-inline: var(--panel-padding); gap: clamp(8px, 3vw, 28px);
  overflow: auto hidden; scrollbar-width: thin; border-bottom: 1px solid #343942; }
#nle-tab .settings-nav button { cursor: pointer; background: transparent; color: var(--panel-muted);
  flex: none; white-space: nowrap; line-height: 22px;
  font-size: 14px; font-weight: 500; height: 44px; padding: 0 2px; border: none; border-bottom: 2px solid transparent; }
#nle-tab .settings-panel .settings-nav button:focus-visible { outline-offset: -3px !important; }
#nle-tab .settings-nav button:hover { color: white; }
#nle-tab .settings-nav [aria-pressed=true] { color: #ffc56b; border-bottom-color: var(--panel-accent); }
#nle-tab #general_pop_wrap #undo_limit_row {
  flex: none !important; align-items: flex-start !important; min-height: max-content;
  overflow: visible !important; gap: 8px !important;
}
#nle-tab #general_pop_wrap #undo_limit { overflow: visible !important; }
#nle-tab #general_pop_wrap #undo_limit label { margin-block: 0 !important; line-height: 1.5 !important; }
#nle-tab #general_pop_wrap #undo_limit input { border-radius: 6px !important; font-variant-numeric: tabular-nums; }
#nle-tab .settings-panel .target-option .form { gap: 8px !important; }
#nle-tab .settings-panel .target-option { padding: 12px 14px; border: 1px solid #343a43; border-radius: 8px; }
#nle-tab .settings-panel .target-option:has(input[type=checkbox]:checked) { border-color: #806233; background: #29251f; }
#nle-tab .target-option:has(input[type=checkbox]:checked) .settings-slider :is(.tab-like-container, .slider_input_container) { visibility: hidden; }
#nle-tab .target-option:has(input[type=checkbox]:checked) .settings-slider::after {
  content: '由模型决定'; position: absolute; bottom: 1px; left: 0; font-size: 13px; color: #f9c475;
}
@media (max-width: 1120px) {
  #main_row #output_row { gap: 5px !important; }
  #main_row #output_row button { gap: 4px; padding: 0 2px !important; font-size: 12px !important; }
  #main_row #clip_info .ci-tbl td + th { padding-left: 0 !important; }
}
@media (max-height: 700px) {
  #main_row .nle-side:has(> #assess_cfg_btn) { gap: 5px !important; }
  #main_row .nle-side:has(> #assess_cfg_btn) > :is(.side-box, #vid_acc) { padding: 6px 9px !important; }
  #main_row :is(#prep_row, #route_row) { margin-top: 2px !important; }
  #main_row .side-box button.btn-run { margin-top: 5px !important; }
}

/* 仅已载入的视频源：保留原生文件名提示、大小下载链接和清除按钮。 */
#main_row #vid_acc #video_src:has(tr.file) {
  --upload-height: 62px; --finish-media: 32px; --media-gap: 9px;
  position: relative; box-sizing: border-box; min-width: 0 !important; padding: 0 !important;
  height: var(--upload-height) !important; min-height: var(--upload-height) !important; max-height: var(--upload-height) !important;
  background: #15181c !important; border: 1px solid var(--studio-edge) !important;
  border-radius: 6px !important; box-shadow: none !important;
}
#main_row #vid_acc #video_src:has(tr.file) > label {
  position: absolute !important; width: 1px !important; height: 1px !important;
  overflow: hidden !important; clip-path: inset(50%); pointer-events: none;
}
#main_row #vid_acc #video_src .file-preview-holder:has(tr.file) {
  position: absolute; inset: 0 38px 0 var(--media-gap); display: flex !important; align-items: center;
  width: auto !important; height: auto !important; min-height: 0 !important; padding: 0 !important;
}
#main_row #vid_acc #video_src table.file-preview,
#main_row #vid_acc #video_src table.file-preview > tbody { display: block !important; overflow: hidden !important; }
#main_row #vid_acc #video_src :is(table.file-preview, tbody, tr.file, tr.file td) {
  box-sizing: border-box; width: 100% !important; max-width: none !important;
  min-width: 0 !important; height: auto !important; min-height: 0 !important; margin: 0 !important;
  padding: 0 !important; border: 0 !important; background: transparent !important; box-shadow: none !important;
}
#main_row #vid_acc #video_src:has(tr.file) table.file-preview > tbody > tr.file {
  display: grid !important; grid-template-columns: var(--finish-media) minmax(0, 1fr);
  grid-template-rows: 20px 21px; gap: 0 var(--media-gap); align-items: center !important;
}
#main_row #vid_acc #video_src tr.file::before {
  content: ''; grid-area: 1 / 1 / 3 / 2; width: var(--finish-media); aspect-ratio: 1; border-radius: 7px;
  background: #30291f url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23ffca78' stroke-width='1.65' stroke-linejoin='round'%3E%3Crect x='2' y='4' width='20' height='16' rx='3'/%3E%3Cpath d='M10 8.5 15.5 12 10 15.5Z'/%3E%3C/svg%3E") center / 19px no-repeat;
}
#main_row #vid_acc #video_src:has(tr.file) table.file-preview > tbody > tr.file > td.filename {
  display: flex !important; flex-flow: row nowrap !important; gap: 0; overflow: hidden !important;
  color: var(--studio-text) !important; font: 600 13px/20px 'Segoe UI','Microsoft YaHei UI',sans-serif !important;
}
#main_row #vid_acc #video_src .filename span {
  font: inherit !important; color: inherit !important; white-space: nowrap !important; word-break: normal !important;
}
#main_row #vid_acc #video_src .filename .stem {
  display: block !important; flex: 0 1 auto !important; min-width: 0 !important; overflow: hidden !important; text-overflow: ellipsis !important;
}
#main_row #vid_acc #video_src .filename .ext { flex: none !important; }
#main_row #vid_acc #video_src tr.file td.download { text-align: left !important; line-height: 21px; }
#main_row #vid_acc #video_src tr.file a.download-link {
  display: inline-block !important; vertical-align: top; padding-right: 5px; border-radius: 3px;
  color: #adb8c7 !important; font: 400 12px/21px 'Segoe UI',sans-serif !important;
  font-variant-numeric: tabular-nums !important; text-decoration: none !important;
}
#main_row #vid_acc #video_src:has(tr.file) .icon-button-wrapper {
  position: absolute !important; inset: 50% 5px auto auto !important; transform: translateY(-50%);
  margin: 0 !important; padding: 0 !important; border: 0 !important; background: none !important;
  box-shadow: none !important; opacity: 1 !important;
}
#main_row #vid_acc #video_src:has(tr.file) button.icon-button {
  display: grid; place-items: center; width: 28px !important; height: 28px !important; padding: 0 !important;
  color: var(--studio-dim) !important; border-radius: 5px !important; background: transparent !important;
}
#main_row #vid_acc #video_src:has(tr.file) :is(button.icon-button, a.download-link):is(:hover,:focus-visible) {
  background: var(--studio-field) !important; color: #ffca78 !important;
}
@media (max-width: 1120px), (max-height: 700px) {
  #main_row #vid_acc #video_src:has(tr.file) { --upload-height: 54px; --finish-media: 26px; --media-gap: 6px; }
}

/* 时间轴保留原行高；用间距区分历史、切片、倍速和缩放。 */
#nle-tab .tl-toolbar {
  gap: 3px; padding-inline: 8px; border: 0; border-radius: 4px; background: #20242a;
}
#nle-tab .tl-toolbar .tl-btn,
#nle_monitor .controls .inner :is(.tl-btn, .icon) {
  box-sizing: border-box; flex: none; align-items: center; justify-content: center;
  width: 30px; height: 28px; padding: 0 !important; line-height: 1;
  color: #d5dde7; background: transparent !important; border: 0; border-radius: 5px;
  box-shadow: none; transition: background-color 120ms, color 120ms;
}
#nle-tab .tl-toolbar .tl-btn:not(:disabled) svg,
#nle_monitor .controls .nle-tc-bar .tl-btn:not(:disabled) svg { stroke: currentColor; }
#nle-tab .tl-toolbar .tl-btn svg { width: 18px; height: 18px; stroke-width: 1.8; }
#nle-tab .tl-toolbar .tl-btn:disabled svg { stroke: #737e8c !important; opacity: .72; }
#nle-tab .tl-toolbar .tl-btn:not(:disabled):hover,
#nle_monitor .controls .inner :is(.tl-btn, .icon):not(:disabled):hover {
  background: #ffffff16 !important; color: white;
}
#nle-tab .tl-toolbar .tl-btn:focus-visible,
#nle_monitor .controls .inner :is(.tl-btn, .icon):focus-visible {
  outline: 2px solid var(--studio-gold); outline-offset: -2px;
}
#nle-tab .tl-toolbar [data-act=add] { margin-left: 12px !important; }
#nle-tab .tl-toolbar [data-act=del]:not(:disabled):hover { background: #fe696921 !important; color: #ff9292; }
#nle-tab .tl-toolbar .tl-speed {
  margin-left: auto !important; margin-right: 10px !important; width: 44px; height: 24px;
  font: 600 13px/1 'Segoe UI', sans-serif; font-variant-numeric: tabular-nums;
  color: #ffca75 !important; background: #f6b34a18 !important;
}
#nle-tab .tl-toolbar .tl-speed:not(:disabled):hover { background: #f6b34a30 !important; }

/* 画面下沿的渐隐底，进度条独占上方一行。显隐、拖动和音量仍走原生播放器。 */
#nle_monitor .controls {
  inset: auto 0 0 !important; width: 100% !important; margin: 0 !important;
  box-sizing: border-box; padding: 20px 12px 7px !important;
  background: linear-gradient(0deg, rgb(0 0 0 / 85%), rgb(0 0 0 / 55%) 62%, transparent) !important;
  border: 0 !important; border-radius: 0 !important; box-shadow: none !important;
}
#nle_monitor .controls .inner {
  --finish-tools: 30px; display: flex; align-items: center; gap: 4px; position: relative;
  box-sizing: border-box; padding: 13px 0 0; border: 0; border-radius: 0;
  background: transparent !important; box-shadow: none;
}
#nle_monitor .controls .inner :is(.tl-btn, .icon) {
  display: inline-flex; width: var(--finish-tools); height: var(--finish-tools);
  margin: 0 !important; opacity: 1; cursor: pointer;
}
#nle_monitor .controls .inner :is(.tl-btn, .icon) > svg { display: block; width: 17px; height: 17px; }
#nle_monitor .controls .inner :is(.tl-btn, .icon) { color: #f2f4f7; }
#nle_monitor .controls .inner > .icon:first-child > svg { width: 20px; height: 20px; }
#nle_monitor .controls .inner .volume-control-wrapper { flex: none; margin: 0 0 0 auto; }
#nle_monitor .controls .inner progress {
  appearance: none; position: absolute; inset: 0 0 auto; width: 100%; min-width: 0;
  height: 12px; margin: 0; padding: 0; border: 0; cursor: pointer;
  background: rgb(255 255 255 / 35%); accent-color: var(--studio-gold);
  /* 只收窄绘制区域，保留整条 12px 的鼠标命中范围。 */
  mask: linear-gradient(#000 0 0) center / 100% 4px no-repeat; transition: mask-size 120ms;
}
#nle_monitor .controls .inner progress:hover { mask-size: 100% 6px; }
#nle_monitor .controls .inner progress::-webkit-progress-bar { background: transparent; }
#nle_monitor .controls .inner progress::-webkit-progress-value { background: var(--studio-gold); }
#nle_monitor .controls .inner progress::-moz-progress-bar { background: var(--studio-gold); }
#nle_monitor .controls .nle-tc-bar { flex: none; gap: 2px; margin: 0 auto 0 0; }
#nle_monitor .controls .nle-tc {
  gap: 6px; margin-left: 6px; white-space: nowrap; font: 500 12px/1.4 Consolas, monospace;
  font-variant-numeric: tabular-nums;
}
#nle_monitor .controls .nle-tc-in {
  box-sizing: border-box; width: calc(11ch + 12px); height: 24px; padding: 0 5px;
  font: inherit; text-align: center; color: #fff; background: transparent !important;
  border: 1px solid transparent; border-radius: 4px !important; caret-color: var(--studio-gold);
}
#nle_monitor .controls .nle-tc-in:hover { border-color: #ffffff60; background: #0005 !important; }
#nle_monitor .controls .nle-tc-in:focus { border-color: var(--studio-gold); background: #101419 !important; }
#nle_monitor .controls .nle-tc-sep { color: #ffffffa8; }
#nle_monitor .controls .nle-tc-dur { color: #e1e5ea; }
@media (max-width: 1100px) {
  #nle_monitor .controls { padding: 14px 8px 4px !important; }
  #nle_monitor .controls .inner { --finish-tools: 24px; gap: 1px; }
  #nle_monitor .controls .nle-tc { margin-left: 2px; gap: 3px; font-size: 11px; }
  #nle_monitor .controls .nle-tc-bar { gap: 0; }
}

/* 片段卡：共用标签列和控件基线，元信息另起一行。 */
#main_row #clip_info:has(.ci-tbl) {
  container-type: size; flex-basis: clamp(512px, 64%, 580px) !important;
  --ci-pair: 56px minmax(0, 1fr); --ci-gap: 8px; --finish-info: 30px;
}
#main_row #clip_info table[data-ratings] tr,
#main_row #clip_info .ci-grades label:first-child {
  grid-template-columns: var(--ci-pair); column-gap: var(--ci-gap);
}
#main_row #clip_info .ci-tbl select.ci-in {
  width: 100% !important; min-width: 0 !important; height: var(--finish-info);
  margin: 0; padding-inline: 5px 2px; font-size: 13px;
}
#main_row #clip_info table[data-ratings] .ci-scene-row th {
  align-self: start; line-height: var(--finish-info) !important;
}
#main_row #clip_info .ci-scene-row td {
  display: grid !important; grid-template-columns: minmax(0, 1fr); gap: 3px;
}
#main_row #clip_info .ci-members { line-height: 18px; white-space: normal; }
/* 旧四维表有五字标签；末行的单项与评分标题各自跨列。 */
#main_row #clip_info table.ci-tbl:not([data-ratings]),
#main_row #clip_info table.ci-tbl:not([data-ratings]) tbody {
  --ci-pair: 66px minmax(0, 1fr); display: grid; grid-template-columns: minmax(0, 1fr); gap: 6px;
}
#main_row #clip_info .ci-tbl:not([data-ratings]) tr {
  display: grid; grid-template-columns: repeat(2, var(--ci-pair)); align-items: center; gap: 6px var(--ci-gap);
}
#main_row #clip_info .ci-tbl:not([data-ratings]) :is(th,td):not([colspan]),
#main_row #clip_info .ci-tbl:not([data-ratings]) td[colspan] {
  width: auto; min-width: 0; padding: 0 !important; font-size: 13px !important;
}
#main_row #clip_info .ci-tbl .ci-group th { grid-column: 1 / -1; }
#main_row #clip_info .ci-tbl:not([data-ratings]) td[colspan] { grid-column: 2 / -1; }
@container clip-card (max-width: 311px) {
  #main_row #clip_info .ci-tbl:not([data-ratings]) tr { grid-template-columns: var(--ci-pair); }
}
@container clip-card (max-width: 175px) {
  #main_row #clip_info .ci-grades, #main_row #clip_info .ci-grades label:first-child { grid-template-columns: minmax(0, 1fr); }
}
/* 仅让描述吸收卡片余高；内容过长时卡片独立滚动，日志保留自己的视口。 */
#main_row #clip_info :has(> .ci-desc) {
  display: flex; flex-direction: column; gap: 0; min-height: 100cqh;
}
#main_row #clip_info .ci-desc {
  display: flex; flex-direction: column; align-items: stretch; flex: 1 0 auto;
  gap: 5px; margin: 10px 0 0; padding: 0;
}
#main_row #clip_info .ci-desc-label { font-weight: 600; line-height: 20px; color: var(--studio-text) !important; }
#main_row #clip_info .ci-desc #ci_desc {
  flex: 1 0 auto; width: 100%; min-height: 130px; height: 150px; max-height: none;
  padding: 8px 10px; font-size: 14px; line-height: 1.6; overflow-wrap: anywhere;
}
@media (max-width: 1280px) {
  #main_row #clip_info:has(.ci-tbl) { flex-basis: min(76%, 600px) !important; }
}
@media (max-height: 700px) {
  #main_row #clip_info:has(.ci-tbl) { flex-basis: 70% !important; --finish-info: 28px; }
  #main_row #clip_info .ci-desc #ci_desc { height: 130px; }
}

/* 保留上下空隙供图钉命中，左右手柄仍可修剪。 */
#tl_container .tl-srcbar { top: 16px; bottom: 16px; }
#tl_container .tl-track .tl-pin {
  position:absolute; z-index:6; transform:translateX(-50%); cursor:ew-resize;
  width:14px; height:14px; min-width:0; padding:0 !important; margin:0 !important;
  background:transparent !important; border:0; color:var(--pin) !important; line-height:0; transition:none !important;
}
#tl_container .tl-pin-top { top:1px; }
#tl_container .tl-pin-bottom { bottom:1px; }
#tl_container .tl-pin::before { content:''; display:block; width:12px; height:10px; margin:0 auto;
  background:currentColor; clip-path:polygon(0 0,100% 0,50% 100%); }
#tl_container .tl-pin-bottom::before { transform:rotate(180deg); }
#tl_container .tl-pin:hover { filter:brightness(1.22); z-index:7; }
#tl_container .tl-track .tl-pin[data-dragging] { z-index:8; }
#tl_container .tl-track .tl-pin[aria-pressed=true] { color:#3bea88 !important; filter:drop-shadow(0 0 2px #3bea8870); }
#tl_container .tl-clip { container-type:inline-size; }
#tl_container .tl-clip-remove {
  position:absolute; top:3px; right:7px; width:18px; min-width:0; height:18px;
  padding:0 !important; margin:0 !important; border-radius:5px; border:0; z-index:5;
  background:#211818bf !important; color:#fff; cursor:pointer; opacity:0; pointer-events:none;
}
#tl_container .tl-clip-remove:before, #tl_container .tl-clip-remove:after {
  content:''; background:currentColor; position:absolute; width:62%; left:19%; height:1.6px;
  top:calc(50% - .8px); transform:rotate(45deg); border-radius:2px;
}
#tl_container .tl-clip-remove:after { transform:rotate(-45deg); }
#tl_container .tl-clip:hover .tl-clip-remove:not(:disabled), #tl_container .tl-clip-remove:focus-visible {
  pointer-events:auto; opacity:1;
}
#tl_container .tl-clip-remove:hover { background:#c03f42 !important; }
@container (max-width: 34px) {
  #tl_container .tl-clip-remove { width:min(14px, 95cqw); height:14px; right:2%; top:1px; }
}
/* 仅装饰伪元素。切片下沿留出上方删除钮，窄片按自身宽度收缩，不占拖边热区。 */
@keyframes clip-analyzing { to { transform: rotate(1turn); } }
#clip_gallery .gallery-item[data-analyzing="1"]::after,
#tl_container .tl-clip[data-analyzing="1"]::after,
#main_row #clip_info .ci-title:has(~ .ci-tbl[data-analyzing="1"])::before {
  content: ''; display: block; box-sizing: border-box; width: 12px; height: 12px;
  border: 2px solid #ffcb68; border-right-color: transparent; border-radius: 50%;
  background: #282116; box-shadow: 0 0 0 2px #211b14df; pointer-events: none;
  animation: clip-analyzing .85s linear infinite;
}
#clip_gallery .gallery-item[data-analyzing="1"]::after { position: absolute; right: 6px; top: 6px; }
#tl_container .tl-clip[data-analyzing="1"]::after {
  position: absolute; bottom: 4px; left: 50%; translate: -50% 0; z-index: 2;
  width: min(12px, 85cqw); height: min(12px, 85cqw); border-width: clamp(1px, 16cqw, 2px);
}
#main_row #clip_info .ci-title:has(~ .ci-tbl[data-analyzing="1"])::before {
  /* 仅在测量期间显示，覆盖标题装饰的隐藏规则。 */
  display: block !important; position: static; inset: auto; transform: none; translate: none;
  order: 1; flex: none; margin: 0 0 0 auto; align-self: center;
}
#clip_info .ci-title:has(~ .ci-tbl[data-analyzing="1"])::after {
  content: '分析中'; order: 2; flex: none; color: #ffcb68; font: 500 12px/18px sans-serif; pointer-events: none;
}
@media (prefers-reduced-motion: reduce) {
  #clip_gallery .gallery-item[data-analyzing="1"]::after,
  #tl_container .tl-clip[data-analyzing="1"]::after,
  #main_row #clip_info .ci-title:has(~ .ci-tbl[data-analyzing="1"])::before { animation: none; }
}
#nle-tab .tl-toolbar [data-act=prev] { margin-left:10px !important; }
#nle-tab .tl-toolbar [data-act=pin] { color:#ffcb72; }
@media(max-width:1140px){
  #nle-tab .tl-toolbar { padding-inline:3px; gap:1px; }
  #nle-tab .tl-toolbar .tl-btn { width:24px; height:26px; }
  #nle-tab .tl-toolbar .tl-speed { width:32px; margin-right:2px !important; }
  #nle-tab .tl-toolbar [data-act=prev], #nle-tab .tl-toolbar [data-act=add] { margin-left:4px !important; }
}
#nle-tab #general_pop_wrap #weight_title {
  border-top: 1px solid var(--panel-line) !important; padding-top: 12px !important;
}
#nle-tab #general_pop_wrap :is(#weight_title,#weight_status,#weight_note,#weight_location,#ai_runtime_note,#weight_progress) {
  font-size: 13px; color: var(--panel-muted); line-height: 1.55; overflow-wrap: anywhere;
}
#general_pop_wrap #weight_title b { color: var(--panel-text); font-size: 16px; }
#general_pop_wrap #weight_note:not(:has(.weight-message)):not(:has(.weight-error)),
#general_pop_wrap #weight_location:not(:has(#weight_manual)),
#general_pop_wrap:has(#weight_progress .weight-stage) #weight_status,
#general_pop_wrap:has(#weight_note .weight-message) #weight_status,
#general_pop_wrap:has(#weight_note .weight-error) #weight_status {
  display: none !important;
}
#general_pop_wrap #weight_note .weight-error { color: #ffb6a6; }
#general_pop_wrap :is(#weight_location,#weight_note) a {
  color: #8dccff; text-decoration: underline; text-underline-offset: 3px;
}
#general_pop_wrap #weight_location .weight-folder {
  padding: 8px 12px; background: #1a1e24; border-radius: 6px; color: var(--panel-muted);
}
#general_pop_wrap #weight_location b { font-weight: 500; }
#general_pop_wrap #weight_location code {
  font: 13px/1.5 ui-monospace, monospace; color: var(--panel-text); background: transparent;
  white-space: pre-wrap; overflow-wrap: anywhere; -webkit-user-select: all; user-select: all;
}
#general_pop_wrap #weight_location .weight-path { display: block; cursor: text; padding: 0; }
#general_pop_wrap #weight_location summary {
  cursor: pointer; color: var(--panel-text); display: list-item; list-style-position: inside;
  padding: 5px 0; line-height: 20px;
}
#general_pop_wrap #weight_location summary::marker { color: #ffbf57; }
#general_pop_wrap #weight_location summary:hover { color: #ffcb78; }
#general_pop_wrap #weight_manual .weight-steps { padding: 6px 0; }
#general_pop_wrap #weight_others > div { padding: 3px 0; }
#general_pop_wrap #weight_files li { padding: 2px 0; }
#general_pop_wrap #weight_manual strong { color: #ffcb78; }
#general_pop_wrap #weight_files ul {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 215px), 1fr)); gap: 2px 12px;
  max-height: min(25vh, 180px); overflow-y: auto; scrollbar-width: thin;
  padding: 4px 10px; margin: 0; list-style: none; border-radius: 6px; background: #1a1e24;
}
#general_pop_wrap #weight_progress:not(:has(.weight-stage)) { display: none; }
#general_pop_wrap .weight-stage {
  display: flex; justify-content: space-between; gap: 12px; overflow-wrap: anywhere;
}
#general_pop_wrap .weight-stage strong {
  flex: none; white-space: nowrap; color: #ffcb68; font-variant-numeric: tabular-nums;
}
#general_pop_wrap .weight-stage + progress {
  display: block; width: 100%; height: 10px; margin-top: 4px; accent-color: var(--panel-accent);
}
#general_pop_wrap #weight_actions { gap: 8px; flex-wrap: wrap !important; }
""" + PROJECT_CSS + EDITOR_DIALOG_CSS + GALLERY_CSS

NLE_JS, NLE_CSS = with_ui_scale(NLE_JS, NLE_CSS + HUB_CSS)

