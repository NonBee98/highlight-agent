"""时间轴菜单、命中切片校验及新建、切分、合并、删除操作。"""

MENU_JS = r"""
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

  // 时间轴与预览共用命中快照，菜单打开后仍可能重挂或切换轨道。
  function foldedInspector() {
    var button = q('#main_row button[data-ha-fold="right"][aria-expanded="false"]');
    return button && q('#main_row > .nle-side:last-child[hidden]') ? button : null;
  }
  function inspectorTarget(w, i) {
    if (!foldedInspector() || !w || w.dataset.track !== 'edit' || !Number.isInteger(i)
        || !w.dataset.taskId || !w.dataset.trackId || editorDialog || projectOp || restorePending) return null;
    var c = edlOf(w)[i];
    if (!validBounds(c)) return null;
    return {w, i, task:w.dataset.taskId, track:w.dataset.trackId, start:c.start, end:c.end,
            block:q('.tl-clip[data-idx="' + i + '"]', w)};
  }
  var infoOption = "<div class='tl-menu-item' data-m='info'>切片信息</div>";
  function bindInspector(menu, hit) {
    var item = hit && menu.querySelector("[data-m='info']");
    if (!item) return;
    item.addEventListener('click', function () {
      if (menuEl !== menu) return;
      hideMenu();
      var w = q('.tl-wrap'), i = hit.i, now = inspectorTarget(w, i);
      if (!now || w !== hit.w || hit.task !== now.task || hit.track !== now.track
          || hit.start !== now.start || hit.end !== now.end || !hit.block || hit.block !== now.block) return;
      foldedInspector().click();
      if (foldedInspector() || w !== wrap()) return;
      // 普通点击允许取消选中；查看信息必须精准单选。
      var S = window.NLE;
      S.sel = i; S.selSet = new Set([i]); S.kfSel = -1;
      paintSel(w);
      qa('.tl-kf', w).forEach(k => k.classList.remove('sel'));
      pushIdx(i);
      var panel = q('#clip_info');
      if (panel) panel.scrollTop = 0;
    });
  }

  function clipMenuOptions(w, splitCtx) {
    var n = (window.NLE.selSet || new Set()).size;
    var html = '', clip, target, hit;
    if (splitCtx && !editingLocked()) {
      clip = edlOf(w)[splitCtx.idx];
      var v = vid();
      // 记录右键命中片，不取多选首片，也不在打开菜单时收缩选区。
      if (w.dataset.track === 'edit' && validBounds(clip) && v && typeof v.play === 'function') {
        target = sliceTarget(w, v, splitCtx.idx, clip);
        html += "<div class='tl-menu-item' data-m='play'>播放切片</div>";
      }
    }
    hit = splitCtx && inspectorTarget(w, splitCtx.idx);
    if (hit) html += infoOption;
    // 切分有距边缘 ≥2 帧的限制；评估只要求右键单选剪辑轨上的现有片段。
    if (clip && n === 1 && splitPoint(clip, splitCtx.t, fps(w)) !== null)
      html += "<div class='tl-menu-item' data-m='split'>切分切片</div>";
    if (n >= 1 && !editingLocked())
      html += "<div class='tl-menu-item' data-m='del'>删除切片</div>";
    if (canMerge() && !editingLocked())
      html += "<div class='tl-menu-item' data-m='merge'>合并切片</div>";
    if (clip && n === 1 && canAssess(w, splitCtx.idx, clip))
      html += "<div class='tl-menu-item' data-m='assess'>AI 评估</div>";
    return {html, clip, target, hit};
  }

  function showMenu(x, y, w, onClip, splitCtx, pinAt, inside) {
    var pinOption = !onClip && !editingLocked() && q('#frame_request textarea, #frame_request input') && Number.isFinite(pinAt)
      ? "<div class='tl-menu-item' data-m='pin'>添加图钉</div>" : '';
    var html, clip, target, hit;
    if (onClip) {
      ({html, clip, target, hit} = clipMenuOptions(w, splitCtx));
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
    bindInspector(menu, hit);
    bindMenuActions(menu, w, splitCtx, clip, pinOption, pinAt);
  }

  function bindMenuActions(menu, w, splitCtx, clip, pinOption, pinAt) {
    function bind(m, fn) {
      var el = menu.querySelector("[data-m='" + m + "']");
      if (el) el.addEventListener('click', function () {
        if (w !== wrap() || menu !== menuEl) return;
        if (!editingLocked()) fn();
        hideMenu();
      });
    }
    bind('split', function () { doSplit(w, splitCtx.idx, splitCtx.t); });
    bind('assess', function () { assessClip(w, splitCtx.idx, clip); });
    bind('add', function () { createClipAtPlayhead(w); });
    if (pinOption) bind('pin', function () { frameCommand(w, {op:'pin', time:pinAt}); });
    bind('del', function () { delSet(w); });
    bind('merge', function () { doMerge(w); });
  }

  function splitPoint(c, t, f) {
    if (!c || !(f > 0) || !Number.isFinite(t) || !Number.isFinite(f)) return null;
    if (t - c.start < 2 / f - 1e-9 || c.end - t < 2 / f - 1e-9) return null;
    var cut = snap(t, f);
    return cut - c.start >= 1 / f - 1e-9 && c.end - cut >= 1 / f - 1e-9 ? cut : null;
  }
  function doSplit(w, idx, t) {
    var S = window.NLE, edl = edlOf(w), c = edl[idx];
    t = splitPoint(c, t, fps(w));
    if (t === null) return;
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
    snapshot(w);
    var first = set[0], last = set[set.length - 1];
    // 不限相邻：新切片 = [第一个.start, 最后一个.end]，吸收区间内全部切片
    edl[first] = {start: edl[first].start, end: edl[last].end,
                  title: '合并片段', reason: '', scores: null};
    edl.splice(first + 1, last - first);
    S.selSet = new Set([first]); S.sel = first;
    pushEdl(w, edl);
  }

  function createClipAtPlayhead(w) {
    var v = vid(), d = dur(w), f = fps(w);
    if (!v || !(d > 0)) return;
    var vp = q('.tl-vp', w), track = q('.tl-track', w);
    var width = track && track.getBoundingClientRect().width;
    var visible = vp && Math.min(width, vp.clientWidth);
    if (!(visible > 0) || !Number.isFinite(width) || !(f > 0)) return;
    // 默认占可视区约 12%，小窗也要能分别抓住两端、点击主体。显式框选和图钉不走此处。
    var pixels = Math.min(visible, Math.max(80 * nleUiScale, visible * .12));
    var seconds = d * visible / width;
    var target = Math.max(seconds * pixels / visible, Math.min(1, seconds / 4));
    var length = Math.max(2, Math.ceil(target * f)) / f;
    var edl = edlOf(w);
    edl.sort(function (x, y) { return x.start - y.start; });
    var ct = compMode(w) ? comp2src(w, v.currentTime) : v.currentTime;
    var a = snap(Math.min(ct, d), f), previous = 0;
    // 只在播放头之后找空位；片尾不足时在最后一个空隙内向前补齐。
    for (var i = 0; i <= edl.length; i++) {
      var limit = i < edl.length ? edl[i].start : d;
      if (i === edl.length && previous < d)
        a = Math.max(previous, Math.min(a, snap(Math.max(0, d - length), f)));
      var b = Math.min(limit, a + length);
      if (b - a >= 1 / f - 1e-9) return insertClip(w, edl, a, b);
      if (i < edl.length) {
        previous = Math.max(previous, edl[i].end);
        a = Math.max(a, previous);
      }
    }
    pushIdx(-99);
  }

  function insertClip(w, edl, start, end) {
    // 工具栏、右键和拖动都在确认区间有效后再写历史。
    snapshot(w);
    edl.push({start, end, title: '新片段', reason: '', scores: {}});
    edl.sort(function (x, y) { return x.start - y.start; });
    var idx = edl.findIndex(c => c.start === start && c.end === end);
    window.NLE.sel = idx;
    window.NLE.selSet = new Set(idx >= 0 ? [idx] : []);
    // 选区只随新 EDL 一起提交，避免另发的旧下标覆盖回包。
    pushEdl(w, edl);
  }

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
        if (!editingLocked()) deleteTrack(w, name);
        hideMenu();
      });   // 时间戳防同值去重吞事件
  }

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

  function contextSplitTarget(e, w, clip) {
    // 右键命中多选中的切片时保留选区，切分和信息卡仍使用命中索引。
    var ci = parseInt(clip.dataset.idx, 10);
    if (!(window.NLE.selSet || new Set()).has(ci)) {
      window.NLE.selSet = new Set([ci]);
      window.NLE.sel = ci;
      paintSel(w);
      pushIdx(ci);
    }
    var track = e.target.closest('.tl-edit') || e.target.closest('.tl-src');
    if (!track) return null;
    seek(x2t(e, w, track));
    return {idx: ci, t: x2t(e, w, track)};
  }

  function openTimelineMenu(e, w) {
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
    var splitCtx = null, inClip = false;
    if (clip) {
      splitCtx = contextSplitTarget(e, w, clip);
    } else {
      // 缩放后视觉上的缝隙可能仍落在片内；这时只允许添加图钉。
      var tt = x2t(e, w, onTrack), ed = edlOf(w);
      for (var i = 0; i < ed.length; i++) {
        if (tt >= ed[i].start && tt < ed[i].end) {
          inClip = true;
          break;
        }
      }
      if (inClip && !q('#frame_request textarea, #frame_request input')) return;
      seek(tt);
    }
    showMenu(e.clientX, e.clientY, w, !!clip, splitCtx, x2t(e,w,onTrack), !clip && inClip);
  }

  document.addEventListener('contextmenu', function (e) {
    hideMenu();
    var tabEl = e.target.closest && e.target.closest('.task-tab');
    if (tabEl) {
      e.preventDefault();
      showRenameMenu(e.clientX, e.clientY, tabEl);
      return;
    }
    var trow = e.target.closest && e.target.closest('.tl-tracksel label');
    if (trow) {
      e.preventDefault();
      if (editingLocked()) {
        e.stopImmediatePropagation();
        hideMenu();
        return;
      }
      var tname = trow.querySelector('input')?.value;
      if (!tname || tname === '默认') return;
      showTrackMenu(e.clientX, e.clientY, tname);
      return;
    }
    var w = e.target.closest && e.target.closest('.tl-wrap');
    if (w) openTimelineMenu(e, w);
  });
"""