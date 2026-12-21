"""项目标签、工具栏、键盘事件与编辑器刷新调度。"""

PROJECT_TABS_JS = r"""
  function handleProjectDelete(e) {
    var x = e.target.closest && e.target.closest('.task-x');
    if (x) {
      window.NLE.taskX = x.dataset.x;
      var msg = document.getElementById('task_del_msg');
      if (msg) msg.textContent = '「' + (x.dataset.name || '该项目')
        + '」的轨道和切片将一并删除，未保存的修改会丢失。';
      popSet('task_del_pop_wrap', true);
      return true;
    }
    if (e.target.closest && e.target.closest('#task_del_ok')) {
      popSet('task_del_pop_wrap', false);
      if (window.NLE.taskX)
        push('task_del', window.NLE.taskX + '|' + Date.now());
      return true;
    }
    if (e.target.closest && e.target.closest('#task_del_cancel')) {
      popSet('task_del_pop_wrap', false);
      return true;
    }
    return false;
  }

  function handleProjectRename(e) {
    if (e.target.closest && e.target.closest('#task_rename_ok')) {
      popSet('task_rename_pop_wrap', false);
      var rin = q('#task_rename_input textarea, #task_rename_input input');
      var nm = rin ? rin.value.trim() : '';
      if (nm && window.NLE.taskRn)
        push('task_rename',
             JSON.stringify({id: window.NLE.taskRn, name: nm,
                             n: Date.now()}));   // 防同值去重
      return true;
    }
    if (e.target.closest && e.target.closest('#task_rename_cancel')) {
      popSet('task_rename_pop_wrap', false);
      return true;
    }
    return false;
  }

  document.addEventListener('click', function (e) {
    var menu = e.target.closest && e.target.closest('.tl-menu');
    if (!menu) hideMenu();
    else if (menu === menuEl && e.target.closest("[data-m='play']")) {
      hideMenu();
      if (!editingLocked()) playSlice(menu.playTarget);
      return;
    }
    if (handleProjectDelete(e) || handleProjectRename(e)) return;
    var tb = e.target.closest && e.target.closest('[data-task]');
    if (tb) {
      var vSw = vid();
      if (vSw && !vSw.paused) vSw.pause();
      // 不用旧 innerHTML 预填新轨：内容和外层的 task/track ID 必须同时更新。
      push('task_idx', tb.dataset.task);
    }
    var addTab = e.target.closest && e.target.closest('.task-add');
    if (addTab) { push('task_add', String(Date.now())); return; }
  });
"""

TOOLBAR_JS = r"""
  function cyclePlaybackRate(b, v) {
    var cur = window.NLE.rate || (v ? v.playbackRate : 1) || 1;
    var next = cur < 1.5 ? 2 : (cur < 2.5 ? 3 : 1);
    window.NLE.rate = next;
    if (v) v.playbackRate = next;
    setSpeedLabel(b, next);
    b.classList.remove('on');
  }

  document.addEventListener('click', function (e) {
    var b = e.target.closest && e.target.closest('[data-act]');
    if (!b) return;
    var act = b.dataset.act, w = wrap(), v = vid();
    if (act === 'undo') doUndo();
    else if (act === 'redo') doRedo();
    else if (act === 'select-all' && !b.disabled) selectAllClips(w);
    else if (act === 'add' && w && !editingLocked()) {
      createClipAtPlayhead(w);          // ＋：在播放头位置建最小切片
    }
    else if (act === 'speed') {
      cyclePlaybackRate(b, v);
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

  function syncToolbar(v, busyNow) {
    if (window.NLE.rate) {
      if (v && Math.abs((v.playbackRate || 1) - window.NLE.rate) > 0.01)
        v.playbackRate = window.NLE.rate;
      var sb = q(".tl-btn[data-act='speed']");
      if (sb) setSpeedLabel(sb, window.NLE.rate);
    }
    var delBtn = q(".tl-btn[data-act='del']");
    if (delBtn) delBtn.disabled = busyNow || !!frameWritePending() || (!window.NLE.selSet.size && window.NLE.kfSel < 0);
    var undoBtn = q(".tl-btn[data-act='undo']");
    var redoBtn = q(".tl-btn[data-act='redo']");
    var canUndo = !busyNow && !framePending && window.NLE.undo.length > 0;
    var canRedo = !busyNow && !framePending && window.NLE.redo.length > 0;
    if (undoBtn && undoBtn.disabled === canUndo) undoBtn.disabled = !canUndo;
    if (redoBtn && redoBtn.disabled === canRedo) redoBtn.disabled = !canRedo;
  }

  function syncZoomAndHover(w, v) {
    var zrBtn = q(".tl-btn[data-act='zoom-reset']");
    if (zrBtn) zrBtn.style.display =
      ((window.NLE.zoom || 1) !== 1) ? '' : 'none';
    if (hoverFrame && (!hoverFrame.w.isConnected || hoverFrame.w !== w ||
        (v && hoverFrame.url !== v.currentSrc))) hideHover();
  }
"""

EDITOR_EVENTS_JS = r"""
  function textTarget(t, selectingClips) {
    // 切轨后 radio 仍可持有焦点；它没有待全选的文本。其他快捷键仍按原规则避开表单。
    if (selectingClips && t && t.type === 'radio' && t.closest && t.closest('.tl-tracksel')) return false;
    return t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT'
              || t.tagName === 'OPTION' || t.isContentEditable);
  }

  function handleSelectionKey(e, t) {
    var w = q('.tl-wrap');
    if (!w || menuEl || textTarget(t, true) || textTarget(document.activeElement, true)) return;
    var key = w.dataset.taskId + '|' + w.dataset.trackId;
    if ((timelineHover === key || timelineClick === key || timelineZone(t) === key)
        && selectAllClips(w, e.repeat)) { e.preventDefault(); e.stopImmediatePropagation(); }
  }

  function handleTimelineKey(e, t) {
    if (e.code === 'Space' && t && (['prep_cfg_btn', 'route_cfg_btn', 'assess_cfg_btn'].includes(t.id)
        || (t.closest && t.closest('.tl-clip-remove')))) return;
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && !e.isComposing && !e.defaultPrevented
        && (e.code === 'KeyA' || (e.key || '').toLowerCase() === 'a')) {
      handleSelectionKey(e, t);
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
  }

  function handleEditorKey(e) {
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
    handleTimelineKey(e, t);
  }

  document.addEventListener('keydown', handleEditorKey, true);

  function editorTick() {
    projectTick();
    receiveFileNotice();
    followTraceTail();
    consumeEdlReply();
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
    syncToolbar(v, busyNow);
    attachTrackDeleteButtons();
    syncZoomAndHover(w, v);
    syncTrackDownload(w, running);
    syncTaskProgress(w, running, busyNow);
    alignTrackList(w);
    if (v) syncPlayhead(w, v, edl);
  }

  setInterval(editorTick, 50);
"""
