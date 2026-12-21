"""时间轴刻度、悬停预览、选区、拖动和重挂后的视口恢复。"""

TIMELINE_JS = r"""
  function x2t(e, w, track) {
    var r = track.getBoundingClientRect();
    var x = (e.clientX - r.left) / r.width;
    // 未加载 EDL（duration=0）时回退到视频实际时长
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
    scheduleHoverFrame(frame, monitor, img, canvas);
  }

  // 先显示稀疏缩略图，指针停稳后用独立解码器取帧，不移动主播放器。
  function scheduleHoverFrame(frame, monitor, img, canvas) {
    var {w, at, url} = frame;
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
    if (drag?.kind === 'trim') return;  // 预览实际移动的剪点，而不是精调时的原始鼠标位置。
    if (drag || q('.tl-menu')) { hideHover(); return; }
    var zone = e.target.closest && e.target.closest('.tl-track, .tl-ruler');
    var w = e.target.closest && e.target.closest('.tl-wrap');
    if (!zone || !w || !(dur(w) > 0)) { hideHover(); return; }
    previewTime(e, w, x2t(e, w, zone));
  });
  function previewTime(e, w, t) {
    var thumbs = thumbsOf(w), best = thumbs[0], bd = 1e18;
    for (var i = 0; i < thumbs.length; i++) {
      var dd = Math.abs(thumbs[i][0] - t);
      if (dd < bd) { bd = dd; best = thumbs[i]; }
    }
    if (best || vid()) showHover(e.clientX, e.clientY, best && best[1], tc(t, fps(w)), t, w);
  }
  document.addEventListener('mouseleave', hideHover, true);
  document.addEventListener('contextmenu', hideHover, true);
  document.addEventListener('wheel', hideHover, true);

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

  function attachTrackDeleteButtons() {
    // 删掉中间轨后 Gradio 会复用原 label；不能让 × 和右键菜单继续命中旧轨名。
    qa('.tl-tracksel label').forEach(function (lb) {
      var nm = lb.querySelector('input')?.value, prior = lb.querySelector('.tl-track-x');
      if (prior && lb.dataset.trackName !== nm) prior.remove();
      lb.dataset.trackName = nm || '';
      if (!nm || nm === '默认' || lb.querySelector('.tl-track-x')) return;
      var x = document.createElement('span');
      x.className = 'tl-track-x';
      x.textContent = '×';
      x.title = '删除轨道（可撤销）';
      x.setAttribute('aria-label', '删除轨道 ' + nm);
      x.addEventListener('click', function (ev) {
        ev.preventDefault(); ev.stopPropagation();
        if (editingLocked()) return;
        if (lb.querySelector('input')?.value === nm) deleteTrack(wrap(), nm);
      });
      lb.appendChild(x);
    });
  }

  function placeNewTrackButton(box) {
    if (!box) return;
    var button = box.querySelector('button');
    var options = Array.from(box.querySelectorAll('.tl-tracksel .wrap'))
      .find(function (el) { return el.querySelector('label'); });
    if (button && options && button.parentElement !== options) options.appendChild(button);
  }

  function alignTrackList(w) {
    var panelEl = w.closest('.tl-panel');
    var tsBox = panelEl && panelEl.querySelector('.tl-tracksel-box');
    placeNewTrackButton(tsBox);
    var rulerEl = q('.tl-ruler', w);
    var vpEl = q('.tl-vp', w);
    if (rulerEl && vpEl && (rulerEl !== activeRuler || vpEl !== rulerViewport)) {
      armZoomKeeper();
      reapplyZoom();
    }
    // Gradio 会重置外边距；用刻度尺和视口实测位置对齐轨道列表。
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
  }
"""

DRAG_JS = r"""
  var drag = null;

  function liveGesture(g) {
    return g.render === g.w.dataset.render && g.key === g.w.dataset.taskId + '|' + g.w.dataset.trackId;
  }

  // 锚定抓取点而非鼠标绝对坐标。只缩放本次位移，不在切换 Shift 时重算过去的路程。
  function dragMotion(e, track, ratio) {
    var r = track.getBoundingClientRect();
    return {x:e.clientX, offset:e.clientX - r.left - ratio * r.width};
  }
  function dragRatio(g, x, shift) {
    var r = g.track.getBoundingClientRect(), motion = g.motion;
    if (!(r.width > 0) || !Number.isFinite(r.width) || !Number.isFinite(r.left)) return NaN;
    if (shift && x !== motion.x) {
      motion.fine = true;
      motion.offset += (x - motion.x) * .8;
    }
    motion.x = x;
    return Math.max(0, Math.min(1, (x - motion.offset - r.left) / r.width));
  }

  function beginClipGesture(e, w, clip) {
    var index = parseInt(clip.dataset.idx, 10);
    // 以手柄自身的命中为准，让实际热区与缩放后的光标、短片主体一致。
    var grip = e.target.closest('.tl-handle');
    if (grip && !editingLocked()) {
      var edge = grip.classList.contains('tl-l') ? 'start' : 'end';
      var track = q('.tl-edit', w), edl = edlOf(w), c = edl[index];
      if (!track || !c || !(dur(w) > 0)) return;
      drag = {kind:'trim', w:w, i:index, edge:edge, clip:clip, edl:edl, track:track,
              key:window.NLE.curTrack, render:w.dataset.render,
              at:c[edge], x0:e.clientX, motion:dragMotion(e, track, c[edge] / dur(w)),
              left:clip.style.left, width:clip.style.width};
      e.preventDefault();
      return;
    }
    var player = vid();
    if (player && !player.paused && index !== window.NLE.sel) player.pause();
    select(w, index, e.shiftKey);
    if (window.NLE.sel >= 0) seekClipStart(w, window.NLE.sel, edlOf(w)[window.NLE.sel]);
  }

  function beginRange(e, w, track) {
    var ghost = document.createElement('div');
    ghost.className = 'tl-ghost';
    track.appendChild(ghost);
    drag = {kind: 'range', w: w, t0: x2t(e, w, track), ghost: ghost,
            key: window.NLE.curTrack, render: w.dataset.render, track: track, edl: edlOf(w)};
    e.preventDefault();
  }

  function beginMarquee(e, w, track, zone) {
    var player = vid();
    if (player && !player.paused && w.dataset.preview === '1') player.pause();
    var target = track || q('.tl-edit', w) || q('.tl-track', w);
    window.NLE.sel = -1;
    window.NLE.selSet = new Set();
    qa('.tl-clip', w).forEach(function (c) {
      c.classList.remove('sel');
      c.classList.remove('sel-set');
    });
    qa('.tl-kf', w).forEach(function (k) { k.classList.remove('sel'); });
    pushIdx(-1);
    // 松开后才区分点击和框选；拖动时不移动播放头。
    drag = {kind: 'marquee', w: w, t0: x2t(e, w, zone), x0: e.clientX, y0: e.clientY,
            key: window.NLE.curTrack, render: w.dataset.render, track: target, ghost: null, moved: false};
    e.preventDefault();
  }

  document.addEventListener('mousedown', function (e) {
    if (e.button !== 0) return;   // 右键/中键不动选中态（否则多选被塌缩）
    var w = e.target.closest && e.target.closest('.tl-wrap');
    if (!w) return;
    activateTimeline(w);
    var clip = e.target.closest && e.target.closest('.tl-clip');
    var kf = e.target.closest && e.target.closest('.tl-kf');
    if (clip) return beginClipGesture(e, w, clip);
    if (kf) {                                    // 选中关键帧（剪辑前轨）
      var ki = parseInt(kf.dataset.kf, 10);
      selectKf(w, ki);
      var pts = kfOf(w);
      if (ki < pts.length) seek(pts[ki]);
      return;
    }
    var track = e.target.closest && e.target.closest('.tl-track');
    var ruler = e.target.closest && e.target.closest('.tl-ruler');
    if (track && e.shiftKey && !editingLocked()) return beginRange(e, w, track);
    if (track || ruler) beginMarquee(e, w, track, track || ruler);
  });

  function paintDragSpan(w, t) {
    var start = Math.min(drag.t0, t), end = Math.max(drag.t0, t);
    drag.ghost.style.left = (start / dur(w) * 100) + '%';
    drag.ghost.style.width = ((end - start) / dur(w) * 100) + '%';
  }

  function updateMarquee(e, w, t) {
    if (!drag.moved
        && Math.abs(e.clientX - drag.x0) <= 3
        && Math.abs(e.clientY - drag.y0) <= 3) return;
    drag.moved = true;
    if (!drag.ghost) {                      // 首次真拖动才创建矩形
      drag.ghost = document.createElement('div');
      drag.ghost.className = 'tl-marquee';
      drag.track.appendChild(drag.ghost);
    }
    paintDragSpan(w, t);
    // 纵向：以轨道为坐标基（track overflow-y:visible，可伸入上方刻度尺）
    var tr = drag.track.getBoundingClientRect();
    var mTop = Math.min(drag.y0, e.clientY) - tr.top;
    var mH = Math.abs(e.clientY - drag.y0);
    drag.ghost.style.top = mTop + 'px';
    drag.ghost.style.bottom = 'auto';
    drag.ghost.style.height = Math.max(mH, 6) + 'px';
  }

  function cancelTrim() {
    if (drag?.kind !== 'trim') return;
    // Gradio 可能原位复用节点；切轨后不能把上一个手势的预览写到另一轨。
    if (liveGesture(drag) && drag.clip.isConnected) {
      drag.clip.style.left = drag.left;
      drag.clip.style.width = drag.width;
      drag.clip.dataset[drag.edge] = drag.at;
    }
    drag = null;
    hideHover();
  }
  window.addEventListener('blur', cancelTrim);
  document.addEventListener('pointercancel', cancelTrim, true);
  document.addEventListener('keydown', function (e) {
    if (drag?.kind !== 'trim' || e.key !== 'Escape') return;
    cancelTrim(); e.preventDefault(); e.stopImmediatePropagation();
  }, true);

  function updateClipEdge(e, w, f) {
    var g = drag, c = g.edl[g.i], d = dur(w);
    if (!liveGesture(g) || !Number.isFinite(e.clientX) || w !== q('.tl-wrap') || !g.clip.isConnected || editingLocked())
      return cancelTrim();
    var t = dragRatio(g, e.clientX, e.shiftKey) * d;
    if (!Number.isFinite(t)) return cancelTrim();
    if (!g.moved && Math.abs(e.clientX - g.x0) < 3) return g.at;
    g.moved = true;
    // 与服务端共用素材的一帧下限，保留未拖动一端的精确 PTS。
    var minimum = 1 / f;
    var lo = g.edge === 'start' ? (g.edl[g.i - 1]?.end ?? 0) : c.start + minimum;
    var hi = g.edge === 'start' ? c.end - minimum : (g.edl[g.i + 1]?.start ?? d);
    var value = Math.max(lo, Math.min(hi, snap(t, f)));
    var reversed = (t - g.at) * (value - g.at) < 0;  // 已有超短片向内拖时不能反向加长。
    c[g.edge] = lo > hi || reversed || Math.abs(t - g.at) < .5 / f ? g.at : value;
    g.clip.style.left = (c.start / d * 100) + '%';
    g.clip.style.width = ((c.end - c.start) / d * 100) + '%';
    g.clip.dataset[g.edge] = c[g.edge];
    return c[g.edge];
  }

  function finishTrim(e, w, f) {
    var g = drag;
    if (e.button !== 0) return cancelTrim();
    var value = updateClipEdge(e, w, f);
    if (!drag) return;
    if (value === g.at) {
      cancelTrim();
      if (!g.moved) select(w, g.i, e.shiftKey);
      return;
    }
    drag = null;
    snapshot(w);
    pushEdl(w, g.edl, {sel:g.i, selSet:[g.i]});
  }

  document.addEventListener('mousemove', function (e) {
    if (!drag) return;
    if (drag.kind === 'pin') return updatePinDrag(e, false);
    if (!liveGesture(drag)) { if (drag.kind === 'trim') cancelTrim(); return; }
    var w = drag.w, f = fps(w), t;
    if (drag.kind === 'trim') {
      if (e.buttons != null && !(e.buttons & 1)) return cancelTrim();
      t = updateClipEdge(e, w, f);
      if (!drag) return;
      previewTime(e, w, t);
    } else t = x2t(e, w, drag.track);
    var st = q('.tl-status .nle-tc2', w);
    if (st) st.textContent = tc(t, f);
    if (drag.kind === 'range') paintDragSpan(w, t);
    else if (drag.kind === 'marquee') updateMarquee(e, w, t);
  });

  function finishMarquee(w) {
    if (!drag.moved || !drag.ghost) {
      seek(drag.t0);
      return;
    }
    var start = parseFloat(drag.ghost.style.left) / 100 * dur(w);
    var width = parseFloat(drag.ghost.style.width) / 100 * dur(w);
    drag.ghost.remove();
    if (width > 0.001) {
      var edl = edlOf(w);
      window.NLE.selSet = new Set();
      edl.forEach(function (c, j) {
        if (c.start < start + width && c.end > start) window.NLE.selSet.add(j);
      });
      window.NLE.sel = -1;
      paintSel(w);
      pushIdx(-1);
    }
  }

  function finishRange(w, f) {
    var start = snap(drag.t0, f);
    var left = parseFloat(drag.ghost.style.left) / 100 * dur(w);
    var width = parseFloat(drag.ghost.style.width) / 100 * dur(w);
    var end = snap(left + width, f);
    drag.ghost.remove();
    if (end - start >= 1 / f) insertClip(w, drag.edl, start, end);
  }

  document.addEventListener('mouseup', function (e) {
    if (!drag) return;
    hideHover();
    var w = drag.w, f = fps(w);
    if (!liveGesture(drag) || w !== wrap() || (editingLocked() && drag.kind !== 'marquee')) {
      if (drag.kind === 'trim') return cancelTrim();
      if (drag.ghost) drag.ghost.remove();
      drag = null;
      return;
    }
    if (drag.kind === 'marquee') finishMarquee(w);
    else if (drag.kind === 'range') finishRange(w, f);
    else if (drag.kind === 'trim') return finishTrim(e, w, f);
    drag = null;
  });
"""

ZOOM_JS = r"""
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
"""