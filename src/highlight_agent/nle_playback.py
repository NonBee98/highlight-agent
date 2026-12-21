"""源片与成片时间映射、单片判停、多选播放和时间码。"""

PLAYBACK_JS = r"""
  // 时间轴以源时间定位；播成片时只有媒体时钟使用拼接后的时间。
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

  function seek(t) {
    if (playingSlice) releaseSlice(!playingSlice.normal);
    // 点击空隙时保留精确播放头位置，只有媒体时钟吸附到切片接缝。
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
    var v = vid(), w = wrap(); if (!v || !w) return;
    v.pause();
    seek(Math.min(Math.max(0, v.currentTime + d),
                  dur(w) || v.duration || 1e9));
  }

  function syncPlayhead(w, v, edl) {
    // 播放/暂停标签不依赖时间轴数据：未加载 EDL 时也要跟随真实播放态
    var pb = q('[data-act=play]');
    if (pb) pb.innerHTML = v.paused
      ? (window.NLE_PLAY_SVG || '▶') : (window.NLE_PAUSE_SVG || '⏸');
    if (!dur(w)) {                       // 无时间轴数据：时间码跟随视频本身
      updTc(v.currentTime, v.duration || 0, fps(w));
      return;
    }
    paintSel(w);
    var t = v.currentTime, d = dur(w), f = fps(w);
    // 暂停时使用最近的精确点击位置，播放后再跟随媒体时钟。
    var cm = compMode(w);
    var tDisp = t;
    if (cm) {
      tDisp = (!v.paused || window.NLE.dispT == null) ? comp2src(w, t) : window.NLE.dispT;
      if (!v.paused) window.NLE.dispT = null;
    }
    var total = (cm || w.dataset.preview === '1' || w.dataset.track === 'src') ? d : (v.duration || d);
    paintTimecode(w, tDisp, total, f);
    if (playingSlice) return;
    var selected = window.NLE.selSet && window.NLE.selSet.size;
    if (cm && !v.paused && selected) stopAtCompilationEnd(w, v, t, f);
    if (!v.paused && !v.seeking && edl.length && w.dataset.preview === '1' && selected) {
      followSelectedRanges(v, t, edl);
    }
  }

  function paintTimecode(w, tDisp, total, f) {
    qa('.tl-playhead', w).forEach(function (p) {
      p.style.left = 'clamp(0px, ' + (tDisp / total * 100) + '%, 100% - ' + (2 * nleUiScale) + 'px)';
    });
    var bar = q('.nle-tc');
    if (bar) updTc(tDisp, total, f);
    var st2 = q('.tl-status .nle-tc2', w);
    if (st2) st2.textContent = tc(tDisp, f);
  }

  function stopAtCompilationEnd(w, v, t, f) {
    // 判停窗口覆盖一帧和一次轮询。
    var mp = compMap(w), epsW = 1 / f + 0.06, hitEnd = false;
    window.NLE.selSet.forEach(function (j) {
      var c = mp.map[j];
      if (c && t >= c.c + c.len - 1 / f && t <= c.c + c.len + epsW)
        hitEnd = true;
    });
    if (hitEnd) v.pause();
  }

  function followSelectedRanges(v, t, edl) {
    var ranges = Array.from(window.NLE.selSet).sort(function (a, b) {
      return a - b;
    }).map(function (j) { return edl[j]; }).filter(Boolean);
    // Chrome 的 seek 落点可能向下截到微秒。只放宽起点，终点仍严格半开。
    var startLimit = t + 1e-6 + Number.EPSILON * Math.max(1, t);
    for (var clip of ranges) {
      if (startLimit >= clip.start && t < clip.end) return;
    }
    for (var next of ranges) {
      if (next.start > startLimit) {
        v.currentTime = next.start;
        return;
      }
    }
    v.pause();
  }
"""

TIMECODE_JS = r"""
  function setSpeedLabel(button, rate) {
    var label = rate + '×', title = '播放速度 ' + label;
    if (button.textContent !== label) button.textContent = label;
    var hint = title + (button.dataset?.shortcutHint || '');
    if (button.title !== hint) {
      button.title = hint;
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
    v.pause();
    seek(Math.max(0, Math.min(t, d)));   // 超范围自动 clip 到 [0, d]
    inp.blur();
  }
  document.addEventListener('keydown', function (e) {
    var inp = e.target.closest && e.target.closest('.nle-tc-in');
    if (!inp || e.isComposing || e.keyCode === 229) return;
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
"""
