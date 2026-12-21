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
      push('task_idx', tb.dataset.task + '|' + Date.now());
    }
    var addTab = e.target.closest && e.target.closest('.task-add');
    if (addTab) {
      var player = vid();
      if (player) player.pause();
      push('task_add', String(Date.now()));
    }
  });
"""

TOOLBAR_JS = r"""
  function cyclePlaybackRate(b, v, act) {
    var cur = window.NLE.rate || (v ? v.playbackRate : 1) || 1;
    var next = cur < 1.5 ? 2 : (cur < 2.5 ? 3 : 1);
    if (act === 'normal') next = 1;
    else if (act === 'faster') next = Math.min(3, cur + 1);
    else if (act === 'slower') next = Math.max(1, cur - 1);
    window.NLE.rate = next;
    if (v) v.playbackRate = next;
    setSpeedLabel(b, next);
    b.classList.remove('on');
  }

  document.addEventListener('click', function (e) {
    var b = e.target.closest && e.target.closest('[data-act]');
    if (!b) return;
    runToolbar(b.dataset.act, b, e.clientX);
  });

  function runToolbar(act, b, clientX) {
    var w = wrap(), v = vid();
    if (act === 'undo') doUndo();
    else if (act === 'redo') doRedo();
    else if (act === 'select-all' && !b.disabled) selectAllClips(w);
    else if (act === 'add' && w && !editingLocked()) {
      createClipAtPlayhead(w);          // ＋：在播放头位置建最小切片
    }
    else if (['speed','faster','slower','normal'].includes(act)) {
      cyclePlaybackRate(b, v, act);
    } else if (act === 'del' || act === 'del-row') {
      var dw2 = wrap(); if (dw2) delSet(dw2);
    }
    else if (act === 'zoom-in' || act === 'zoom-out') {
      if (w) zoomAt(w, window.NLE.zoom * (act === 'zoom-in' ? 1.5 : 1 / 1.5), clientX);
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
  }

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
    var canUndo = !busyNow && !framePending && (historyPending
      ? canQueueUndo(historyPending) && !historyPending.edit.undo : window.NLE.undo.length > 0);
    var canRedo = !busyNow && !framePending && !historyPending && window.NLE.redo.length > 0;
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
    // 切轨后的 radio 不包含文本；仅允许在鼠标所在的时间轴上全选。
    if (selectingClips && t?.type === 'radio' && t.closest?.('.tl-tracksel')) return false;
    return t && (['INPUT','TEXTAREA','SELECT','OPTION'].includes(t.tagName) || t.isContentEditable ||
      t.closest?.('[role=textbox], [role=searchbox], [role=combobox], [role=listbox], [role=slider], [role=spinbutton]'));
  }

  function consumeKey(e) {
    e.preventDefault();
    e.stopImmediatePropagation?.();
  }

  function selectByKey(e, t) {
    var w = q('.tl-wrap');
    if (!w) return;
    var key = w.dataset.taskId + '|' + w.dataset.trackId;
    if ((timelineHover === key || timelineClick === key || timelineZone(t) === key)
        && selectAllClips(w, e.repeat)) consumeKey(e);
  }

  function canImport(task) {
    return currentTaskId() === task && !drag && !editingLocked() && !window.NLE.replacingSource &&
      !projectOp && !restorePending && !editorDialog && !menuEl && !q('.pop-wrap:not(.pop-hidden), dialog[open]') &&
      !pendingUploads.some(item => item.task === task);
  }

  function openVideo() {
    const task = currentTaskId(), input = q('#video_src input[type=file]');
    if (!canImport(task)) return;
    if (input) {
      if (!input.disabled && !input.closest('[inert], [aria-disabled=true]')) input.click();
      return;
    }
    // Gradio 卸载了有片源的选择器。先选文件、再确认；取消不清空当前片源。
    if (!task || !q('#video_src .filename')) return;
    const picker = document.createElement('input');
    picker.type = 'file'; picker.accept = 'video/*'; picker.hidden = true;
    picker.oncancel = () => picker.remove();
    picker.onchange = () => {
      const file = picker.files[0];
      picker.remove();
      if (!file || !canImport(task)) return;
      showEditorDialog({title:'更换当前项目的视频？', detail:file.name, accept:'导入视频',
        message:'原有轨道、切片与编辑记录将被替换。'}, ok => {
        if (ok && canImport(task)) window.NLE.importVideo(file);
      });
    };
    document.body.appendChild(picker);
    picker.click();
  }

  function handleTimelineKey(e, t, saveKey) {
    const active = document.activeElement;
    const editing = textTarget(t) || textTarget(active);
    // 保留在描述框直接保存工作区的入口；自定义单键绝不能截走文字。
    const saveDescription = saveKey && t === active && t?.id === 'ci_desc';
    if (editing && !saveDescription && (textTarget(t, true) || textTarget(active, true))) return;
    if ((e.code === 'Space' || e.key === ' ') && [t, active].some(el =>
      el?.closest?.('button, a[href], summary, [role=button], [role=checkbox], [role=switch], [role=menuitem]'))) return;
    const act = shortcuts.action(e);
    if (!act || (editing && act !== (saveDescription ? 'save' : 'select-all'))) return;
    if (act === 'select-all') {
      if (!window.NLE.replacingSource) selectByKey(e, t);
      return;
    }
    const project = act === 'save' || act === 'open';
    if (!project && act !== 'import' && !q('.tl-wrap')) return;
    consumeKey(e);
    if (e.repeat || drag || window.NLE.replacingSource) return;
    // 撤销自己检查写锁：普通编辑在途时只登记意图，不读取上一条历史。
    if (act === 'undo') return doUndo();
    if (editingLocked()) return;
    if (project) {
      const button = q('#' + act + '_project');
      if (button && !button.disabled && !processing()) button.click();
      return;
    }
    if (act === 'import') return openVideo();
    const w = wrap();
    if (!w || !dur(w)) return;
    const key = ['slower','faster','normal'].includes(act) ? 'speed' : act;
    const b = q('.tl-btn[data-act="' + key + '"]');
    if (b?.disabled || (key === 'speed' && !b)) return;
    runToolbar(act, b);
  }

  function handleEditorKey(e) {
    if (e.defaultPrevented || e.isComposing || e.keyCode === 229 || e.getModifierState?.('AltGraph')) return;
    const t = e.composedPath?.()[0] || e.target;
    if (drag && drag.kind === 'pin' && (e.key === 'Escape' || e.code === 'Escape')) {
      cancelPinDrag(); consumeKey(e); return;
    }
    const saveKey = (e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey &&
      (e.code === 'KeyS' || (!e.code && /^s$/i.test(e.key)));
    if (editorDialog) {
      // 不妨碍原生 dialog 的 Tab、Esc、Enter 与空格。
      e.stopImmediatePropagation();
      if (saveKey || (e.code === 'Space' && t?.tagName !== 'BUTTON')) e.preventDefault();
      return;
    }
    if (projectOp || restorePending || q('dialog[open]')) {
      if (saveKey) consumeKey(e);
      return;
    }
    var popup = q('.pop-wrap:not(.pop-hidden)');
    if (shortcuts.capture(e, popup)) return;
    if (popup) {
      if (saveKey) return consumeKey(e);
      if (settingsHub.key(e, popup)) return;
      if (e.key === 'Escape') {
        if (!q('[role="combobox"][aria-expanded="true"], [aria-haspopup="listbox"][aria-expanded="true"]', popup)) {
          if (settingsOrigin) consumeKey(e);
          popSet(popup.id, false, true);
        }
      } else stepSettingRadio(e, popup);
      return;
    }
    if (menuEl || q('[role="combobox"][aria-expanded="true"]')) {
      if (menuEl && e.key === 'Escape') { hideMenu(); consumeKey(e); }
      if (saveKey) consumeKey(e);
      return;
    }
    handleTimelineKey(e, t, saveKey);
  }

  document.addEventListener('keydown', handleEditorKey, true);

  function editorTick() {
    shortcuts.sync();
    projectTick();
    receiveFileNotice();
    followTraceTail();
    consumeEdlReply();
    var running = processing(), busyNow = running && ownsProcessing();
    setEditBusy(busyNow);
    var w = wrap(), v = vid();
    if (!w || !dur(w)) {
      var newTrack = q('#new_edit_track');
      if (newTrack) newTrack.disabled = true;
      updTc(0, 0, 25);
      v = null;
    }
    syncPageClock(w, v);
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
