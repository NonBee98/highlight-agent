"""当前剪辑轨的切片预览。JS 与时间轴共用闭包、选区和轮询。"""

GALLERY_HTML = """<div class="gallery-panel">
  <div class="gallery-head">切片预览<span class="gallery-count">0 段</span></div>
  <div class="gallery-grid" role="group" aria-label="切片预览"></div>
</div>"""

GALLERY_CSS = r"""
/* 只占左栏原有的弹性行。预览数量和 gr.HTML 内层的自然高度都不参与分配。 */
#main_row .nle-side > #clip_gallery {
  grid-row: 4; position: relative; container: gallery / size !important; align-self: stretch;
  min-height: 0 !important; min-width: 0 !important; height: auto !important;
  margin: 0 !important; padding: 0 !important; overflow: hidden !important;
  background: transparent !important; border: 0 !important; box-shadow: none !important;
}
#clip_gallery :is(.html-container,.prose) {
  position: static; min-height: 0 !important; height: 100%; width: 100%; padding: 0 !important; margin: 0 !important;
}
#clip_gallery .gallery-panel {
  position: absolute; inset: 0; display: flex; flex-direction: column; padding: 9px;
  border: 1px solid var(--studio-edge); border-radius: 8px; background: var(--studio-surface);
  color: var(--studio-text); overflow: hidden; box-sizing: border-box;
}
#clip_gallery .gallery-head {
  display: flex; align-items: center; justify-content: space-between; flex: none;
  font-size: 14px; font-weight: 600; line-height: 22px; margin: 0 3px 7px; letter-spacing: .02em;
}
#clip_gallery .gallery-count { color: var(--studio-dim); font-size: 12px; font-weight: 400; }
#clip_gallery .gallery-grid {
  position: relative; display: grid; grid-template-columns: repeat(2,minmax(0,1fr));
  grid-auto-rows: max-content; align-items: start;
  gap: 6px; align-content: start; min-height: 0; flex: 1 1 0; overflow: hidden auto;
  overscroll-behavior: contain; overflow-anchor: none; scrollbar-width: thin; scrollbar-color: #48505a transparent;
}
#clip_gallery button.gallery-item {
  display: block; position: relative; width: 100%; min-width: 0; min-height: auto; aspect-ratio: 16/9;
  padding: 0; margin: 0; overflow: hidden; border-radius: 6px; box-sizing: border-box; cursor: pointer;
  background: #101317; border: 2px solid #343a43; color: #a2abba; font: 12px/1.3 'Segoe UI',sans-serif;
}
#clip_gallery .gallery-item:hover { border-color: #85909e; }
#clip_gallery .gallery-item:focus-visible { outline: 2px solid white; outline-offset: -4px; }
#clip_gallery .gallery-item canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
#clip_gallery .gallery-item span {
  position: absolute; bottom: 3px; left: 3px; padding: 1px 5px; color: #f1f3f6; background: #090c11d9;
  font: 600 12px/16px 'Segoe UI',sans-serif; border-radius: 3px; white-space: nowrap !important;
}
#clip_gallery button.gallery-item[aria-pressed=true] { border-color: var(--studio-gold); }
#clip_gallery .gallery-item[aria-pressed=true] span { background: var(--studio-gold); color: #21190e; }
#clip_gallery .gallery-item[data-error]::before { content: '无预览'; font-size: 11px; }
@container gallery (max-height: 140px) {
  #clip_gallery .gallery-panel { padding: 5px; }
  #clip_gallery .gallery-head { margin-bottom: 3px; }
}
@container gallery (max-height: 100px) {
  #clip_gallery .gallery-head { display: none; }
  #clip_gallery .gallery-item span { font-size: 11px; line-height: 14px; }
}
@media(max-height:740px) {
  #clip_gallery .gallery-panel { padding: 5px; }
  #clip_gallery .gallery-head { display: none; }
}
"""

GALLERY_JS = r"""
  var galleryTick = (function () {
    var active = null, limit = 64;
    // 只缓存独立的缩略图像素，不保留旧按钮、选区、视频或轨道。192 张 + 在屏 64 张约 28 MiB RGBA。
    var cache = new Map(), cacheLimit = 192;
    var media = new Map(), lastTask = null, mounted = new WeakMap();

    function source(v) {
      // Gradio 可能把监视器换成尚未加载的同 URL 节点。媒体身份与可解码状态分开。
      if (!v) return '';
      var src = v.src || (v.querySelector && q('source[src]', v)?.src);
      if (src && v.currentSrc && v.currentSrc !== src) return '';
      return src || v.currentSrc || '';
    }
    window.NLE.matchesMedia = function (w, url) {
      var key = w?.dataset.mediaKey;
      if (!key) return true;
      try { return decodeURIComponent(url).replace(/\\/g, '/').includes('/' + key + '/'); }
      catch (_) { return false; }
    };
    function aligned(w, v, url) {
      if (!url || !v.readyState || v.error || v.currentSrc !== url || !w.dataset.taskId
          || !window.NLE.matchesMedia(w, url)) return false;
      var task = w.dataset.taskId, expected = media.get(task), prior = mounted.get(w);
      if (lastTask === task && url === expected && prior === url) return true;
      // Gradio 分别替换监视器和时间轴。已知项目不能拿前一个项目尚未换掉的源来命中缓存，
      // 反向也不能把先到的新监视器画到仍挂着的旧时间轴上。
      if (!w.dataset.mediaKey && task !== lastTask && url === media.get(lastTask) && url !== expected) {
        // 无内容标识的旧页面先等一轮，时长冲突则继续等换源。
        if (expected || Math.abs(v.duration - Number(w.dataset.duration)) > .25) return false;
        if (prior !== url) { mounted.set(w, url); return false; }
      }
      if (!w.dataset.mediaKey && expected && prior === expected && expected !== url && Array.from(media.values()).includes(url)) return false;
      media.delete(task); media.set(task, url);
      if (media.size > cacheLimit) media.delete(media.keys().next().value);
      lastTask = task; mounted.set(w, url);
      return true;
    }
    function live(g) {
      return !restorePending && active === g && g.confirmed && g.grid.isConnected && q('.tl-wrap') === g.w && vid() === g.v
        && g.w.dataset.track === 'edit' && g.w.dataset.taskId === g.task && g.w.dataset.trackId === g.track
        && source(g.v) === g.url && g.v.currentSrc === g.url && g.v.readyState;
    }
    function clear() {
      if (!active) return;
      release(active);
      if (active.observer) active.observer.disconnect();
      active.grid.onclick = active.grid.oncontextmenu = null;
      active.items.forEach(discard);
      active = null;
    }
    function discard(item) {
      if (item.canvas) item.canvas.width = 0;
      item.button.remove();
    }
    function release(g) {
      var p = g.player;
      if (!p) return;
      g.player = g.pending = g.resume = null;
      p.onseeked = p.onloadeddata = p.onloadedmetadata = p.onerror = null;
      p.removeAttribute('src'); p.load();
    }
    function target(c, d) {
      var a = Number(d.firstPts), b = Number(d.lastPts);
      if (d.noFrame || !d.firstPts || !d.lastPts || +d.start !== c.start || +d.end !== c.end
          || !(c.start <= a && a <= b && b < c.end)) return null;
      // 单帧片只向内避开浏览器的微秒截断，不能按名义 FPS 推算下一帧。
      return a === b ? presentationTime(a, c.end) : a + (b - a) / 2;
    }
    function frameKey(c, block, i) {
      var d = block ? block.dataset : {};
      // 不以序号或取样中点作身份。相同中点也可能属于不同帧界；缺帧、未对齐不能沿用旧图。
      var valid = +d.idx === i && target(c, d) !== null;
      return JSON.stringify([c.start, c.end, d.firstPts, d.lastPts, valid]);
    }
    function currentClip(g, item) {
      var i = item.idx, c = edlOf(g.w)[i], block = q('.tl-clip[data-idx="' + i + '"]', g.w);
      return c && item === g.items[i] && item.block === block && item.key === frameKey(c, block, i) ? c : null;
    }
    function sync(g, reordered) {
      var set = window.NLE.selSet;
      var same = g.selected && set.size === g.selected.size && Array.from(set).every(i => g.selected.has(i));
      if (same && !reordered) return;
      g.selected = new Set(set);
      g.items.forEach(function (item, i) {
        var pressed = set.has(i);
        if (item.pressed !== pressed) item.button.setAttribute('aria-pressed', String(pressed));
        item.pressed = pressed;
      });
      // 重排导致同一选中片换号，不应把正在滚动浏览的用户拉回去。
      var item = set.size === 1 ? g.items[set.values().next().value] : null, grid = g.grid;
      var follow = !same && g.focus !== item;
      g.focus = item;
      if (!follow || !item) return;
      var b = item.button, top = b.offsetTop, bottom = top + b.offsetHeight;
      if (top < grid.scrollTop || bottom > grid.scrollTop + grid.clientHeight)
        grid.scrollTop = Math.max(0, top - Math.max(0, (grid.clientHeight - b.offsetHeight) / 2));
    }
    function jump(g, event) {
      var b = event.target.closest('.gallery-item');
      if (!b || !live(g) || editorDialog || projectOp || restorePending || drag || wrap() !== g.w) return;
      var i = Number(b.dataset.idx), item = g.items[i], c = item && currentClip(g, item);
      if (!c || item.button !== b) return;
      if (g.v && !g.v.paused) g.v.pause();
      select(g.w, i);
      sync(g);
      // 复用时间轴的切换结果；取消时保留播放头和滚动位置。
      if (!window.NLE.selSet.has(i)) return;
      seekClipStart(g.w, i, c);
      var vp = q('.tl-vp', g.w), block = item.block;
      if (vp && block) {
        var rect = block.getBoundingClientRect(), x = rect.left - vp.getBoundingClientRect().left;
        if (x < 0 || x + Math.min(rect.width, vp.clientWidth) > vp.clientWidth)
          vp.scrollLeft += x - Math.max(0, Math.min(vp.clientWidth / 4, (vp.clientWidth - rect.width) / 2));
      }
    }
    function watch(g, w) {
      if (g.observer) { g.observer.disconnect(); g.observer = null; }
      g.w = w;
      // Gradio 也会原地替换块、改帧界或标题。不要在每个 50ms tick 遍历长轨的 DOM 属性。
      if (w.nodeType === 1 && typeof MutationObserver === 'function') {
        g.observer = new MutationObserver(function (records) {
          // 底部时间码每轮都写 textContent，不是切片变更。
          if (records.some(r => r.target === w || r.target.matches('.tl-vp,.tl-track,.tl-clip'))) g.dirty = true;
        });
        g.observer.observe(w, {subtree:true, childList:true, attributes:true,
          attributeFilter:['data-idx','data-start','data-end','data-first-pts','data-last-pts','data-no-frame','title']});
      }
    }
    function reconcile(g, edl) {
      var grid = g.grid, blocks = qa('.tl-clip', g.w), pool = new Map(), scroll = grid.scrollTop;
      // 每个旧节点最多领取一次；相同范围重复出现时也不能共用 canvas。
      for (var i = g.items.length - 1; i >= 0; i--) {
        var old = g.items[i];
        if (!pool.has(old.key)) pool.set(old.key, []);
        pool.get(old.key).push(old);
      }
      var items = edl.map(function (c, i) {
        var block = blocks[i], key = frameKey(c, block, i), item = pool.get(key)?.pop();
        if (!item) {
          var b = document.createElement('button'), label = document.createElement('span');
          b.className = 'gallery-item'; b.type = 'button'; b.appendChild(label);
          var at = block && +block.dataset.idx === i ? target(c, block.dataset) : null;
          if (at === null) b.dataset.error = '1';
          item = {button:b, label:label, key:key, start:c.start, end:c.end, at:at};
        }
        item.block = block;
        if (item.idx !== i) {
          item.idx = i; item.button.dataset.idx = String(i); item.label.textContent = '#' + (i + 1);
          item.button.setAttribute('aria-label', '切片 ' + (i + 1) + '，' + c.start + ' 至 ' + c.end + ' 秒');
        }
        var title = '#' + (i + 1) + ' · ' + (block ? block.title : c.start + 's – ' + c.end + 's');
        if (item.button.title !== title) item.button.title = title;
        return item;
      });
      var reordered = g.items.length !== items.length || items.some((item, i) => g.items[i] !== item);
      pool.forEach(rows => rows.forEach(function (item) {
        if (item === g.pending) release(g);
        g.frames.delete(item); discard(item);
      }));
      // 先删过期片，再只插入新增或移动的按钮，不拆下其余节点。
      items.forEach(function (item, i) {
        var next = grid.children[i];
        if (!next) grid.appendChild(item.button);
        else if (next !== item.button) grid.insertBefore(item.button, next);
      });
      g.items = items; g.dirty = false;
      if (reordered) {
        g.height = null; g.queue = []; g.failures = 0;
        grid.scrollTop = scroll;
        q('#clip_gallery .gallery-count').textContent = items.length + ' 段';
      }
      sync(g, reordered);
    }
    function paint(g, item, frame) {
      var canvas = document.createElement('canvas');
      canvas.width = frame.width; canvas.height = frame.height;
      canvas.getContext('2d').drawImage(frame, 0, 0);
      delete item.button.dataset.error;
      item.button.prepend(canvas); item.canvas = canvas; g.frames.add(item);
      if (g.frames.size > limit) {
        var far = item;
        g.frames.forEach(function (other) {
          if (Math.abs(other.idx - g.center) > Math.abs(far.idx - g.center)) far = other;
        });
        far.canvas.width = 0; far.canvas.remove(); far.canvas = null; g.frames.delete(far);
      }
    }
    function remember(g, item, p) {
      // 缓存画布永不挂载；即使两片边界完全相同，也分别复制到自己的显示画布。
      var frame = document.createElement('canvas');
      frame.width = 224; frame.height = 126;
      var scale = Math.min(frame.width / p.videoWidth, frame.height / p.videoHeight);
      var width = p.videoWidth * scale, height = p.videoHeight * scale;
      frame.getContext('2d').drawImage(p, (frame.width - width) / 2, (frame.height - height) / 2, width, height);
      paint(g, item, frame);
      cache.set(JSON.stringify([g.url, item.key]), frame);
      if (cache.size > cacheLimit) {
        var oldest = cache.keys().next().value;
        cache.get(oldest).width = 0; cache.delete(oldest);
      }
    }
    function restore(g, item) {
      if (item.at === null || item.canvas) return true;
      var key = JSON.stringify([g.url, item.key]), frame = cache.get(key);
      if (!frame) return false;
      cache.delete(key);
      try { paint(g, item, frame); } catch (_) { return false; }
      cache.set(key, frame);
      return true;
    }
    function decode(g, item, now) {
      var p = g.player || document.createElement('video');
      g.pending = item; g.deadline = now + 8000;
      function valid() { return g.player === p && g.pending === item && active === g; }
      function fail() {
        if (!valid()) return;
        item.button.dataset.error = '1'; item.at = null; g.failures++;
        if (g.failures >= 2) g.items.forEach(function (row) { if (!row.canvas) row.button.dataset.error = '1'; });
        release(g);
      }
      function seekFrame() {
        if (!valid()) return;
        try { p.currentTime = item.at; } catch (_) { fail(); }
      }
      p.onloadeddata = p.onseeked = function done() {
        if (!valid() || p.seeking || p.readyState < 2 || Math.abs(p.currentTime - item.at) > .00001) return;
        // 渲染先于轮询时先留住已解码的帧。下次对齐仍是同一片才允许画到按钮。
        if (!live(g) || !currentClip(g, item)) { g.resume = done; return; }
        g.resume = null;
        try { remember(g, item, p); } catch (_) { fail(); return; }
        g.pending = null; g.failures = 0; g.deadline = Date.now() + 1200;
      };
      p.onerror = fail;
      if (g.player) seekFrame();
      else {
        g.player = p; p.muted = true; p.playsInline = true; p.preload = 'metadata';
        p.onloadedmetadata = seekFrame; p.src = g.url;
      }
    }
    function pump(g) {
      // 每轮最多发一个 seek。按当前滚动位置重排，长轨不为屏外几百片预先解码。
      var now = Date.now();
      if (g.pending) {
        if (g.resume) g.resume();
        if (g.pending && now >= g.deadline) g.player.onerror();
        return;
      }
      if (g.failures >= 2 || !g.url || document.hidden) { release(g); return; }
      if (!g.confirmed) return;
      var grid = g.grid, items = g.items, height = grid.clientHeight, top = grid.scrollTop;
      if (height && (height !== g.height || top !== g.top || grid.clientWidth !== g.width)) {
        g.height = height; g.top = top; g.width = grid.clientWidth;
        var step = items.length > 2 ? items[2].button.offsetTop : items[0].button.offsetHeight;
        var first = 2 * Math.floor(top / Math.max(1, step));
        var last = 2 * Math.ceil((top + height) / Math.max(1, step));
        g.center = (first + last - 1) / 2;
        g.queue = items.slice(first, last).concat(items.slice(last, last + 4), items.slice(Math.max(0, first - 4), first));
        if (items.length <= limit) g.queue.push(...items);
        // 同一轮先填齐所有命中，首片需要解码时也不阻塞其余缩略图。
        g.queue = g.queue.filter(item => !restore(g, item));
      }
      while (height && g.queue.length) {
        var item = g.queue.shift();
        if (!restore(g, item)) { decode(g, item, now); return; }
      }
      if (g.player && now >= g.deadline) release(g);
    }
    return function (w, v, edl) {
      var grid = q('#clip_gallery .gallery-grid');
      // 源轨和空轨也参与项目与监视器的对齐；工程恢复由 projectTick 单独核对媒体。
      if (restorePending) { media.clear(); lastTask = null; }
      var url = source(v), confirmed = !restorePending && w && aligned(w, v, url);
      if (!grid || !grid.children || restorePending || !w || w.dataset.track !== 'edit' || !Array.isArray(edl) || !edl.length) {
        if (active) {
          clear();
          if (grid) q('#clip_gallery .gallery-count').textContent = '0 段';
        }
        return;
      }
      var g = active;
      if (!g || g.url !== url || g.task !== w.dataset.taskId || g.track !== w.dataset.trackId) {
        clear();
        g = active = {url:url, task:w.dataset.taskId, track:w.dataset.trackId,
                      frames:new Set(), items:[], failures:0};
      }
      if (g.grid !== grid) {
        if (g.grid) g.grid.onclick = g.grid.oncontextmenu = null;
        g.grid = grid;
        g.items.forEach(item => grid.appendChild(item.button));
        grid.scrollTop = g.top || 0;
        q('#clip_gallery .gallery-count').textContent = g.items.length + ' 段';
        grid.onclick = event => jump(g, event);
        grid.oncontextmenu = function (event) {
          var b = event.target.closest('.gallery-item');
          if (!b || !live(g) || drag || wrap() !== g.w) return;
          var i = Number(b.dataset.idx), item = g.items[i];
          if (!item || item.button !== b || !currentClip(g, item)) return;
          var hit = inspectorTarget(g.w, i);
          if (!hit || hit.block !== item.block) return;
          event.preventDefault(); event.stopPropagation();
          g.v.pause();
          hideMenu();
          mountMenu(event.clientX, event.clientY, infoOption);
          bindInspector(menuEl, hit);
        };
      }
      g.v = v; g.confirmed = confirmed;
      if (g.w !== w) { watch(g, w); g.dirty = true; }
      if (g.dirty || !g.observer || g.items.length !== edl.length
          || edl.some((c,i) => c.start !== g.items[i].start || c.end !== g.items[i].end)) {
        reconcile(g, edl);
      } else sync(g);
      pump(g);
    };
  })();
"""
