"""逐帧命令、图钉选择、拖动与异步回执。"""

PINS_JS = r"""
  // 图钉及其选中态均属于当前项目的当前轨。只传时间和目标标识，不接受浏览器给出的元数据。
  var framePending = null, stepQueue = [], pinScope = '', chosenPins = [], paintedPins;
  function frameWritePending(switching) {
    return !!historyPending || (!switching && changingTrack()) ||
      (framePending && framePending.key === window.NLE.curTrack && framePending.op !== 'step');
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
            at:at, x0:e.clientX, y0:e.clientY, pair:pair, left:pair.map(p => p.style.left),
            motion:dragMotion(e, track, at / dur(w))};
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
    // 普通拖动回到起点附近时撤回；切换过 Shift 后，鼠标回到原位不代表图钉也回到原位。
    var ratio = dragRatio(g, x, e.shiftKey);
    if (!Number.isFinite(ratio)) return cancelPinDrag();
    if ((!g.moved || !g.motion.fine) && Math.abs(x - g.x0) <= 3) {
      if (g.moved) resetPinPreview(g);
      if (end) drag = null;
      return;
    }
    g.moved = skipPinClick = true;
    if (Math.abs(ratio * g.duration - g.at) < 1e-9) {
      resetPinPreview(g);
      if (end) drag = null;
      return;
    }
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
"""