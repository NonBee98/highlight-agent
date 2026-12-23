"""File dialogs and playback restoration, included inside the timeline closure."""

PROJECT_JS = r"""
  var projectDialog = null, projectOp = null, systemSave = false, restorePending = null;
  var lastProject = '', recentEdit = 0;
  function confirmLeave(e) {
    if (!currentTaskId() && !projectOp && !window.NLE.busy && !pendingUploads?.length &&
        !q('#video_src .filename')) return;
    // Gradio closes event streams before the browser asks. Only pagehide commits a departure.
    e.stopImmediatePropagation();
    e.preventDefault(); e.returnValue = true;
  }
  window.NLE.confirmLeave = confirmLeave;
  if (window.addEventListener) window.addEventListener('beforeunload', confirmLeave, true);

  function noteFile(message) {
    var textarea = q('#trace_log textarea');
    if (!textarea) return;
    textarea.value += (textarea.value ? '\n' : '') + message;
    textarea.scrollTop = textarea.scrollHeight;
    window.NLE._lastLogVal = textarea.value;
  }
  function takeView(w, passive) {
    receiveHistory(true);  // 提交前按已应用上限裁剪所有项目的轨道
    var v = vid(), S = window.NLE, vp = q('.tl-vp', w);
    if (v && !passive) v.pause();
    return {task_id:w.dataset.taskId, track_id:w.dataset.trackId,
      t:v ? Math.min(dur(w), v.currentTime) : 0, zoom:S.zoom || 1,
      scroll:vp ? Math.max(0,vp.scrollLeft) : 0, rate:S.rate || 1, loop:!!S.loop,
      sel:S.sel, selSet:Array.from(S.selSet), kfSel:S.kfSel, mem:S.mem};
  }
  function committing() { return !!(restorePending || (projectOp && projectOp.pending === 'commit')); }
  function lockWorkspace(job, lock) {
    // dialog.close() 与 close 事件之间也不能允许写入。
    var main = q('#main_row');
    if (lock && main && !main.inert) { job.locked = main; main.inert = true; }
    if (!lock && job.locked) { job.locked.inert = false; job.locked = null; }
  }
  // 全页拖放上传由外层监听器处理，不受模态框的 inert 限制。
  document.addEventListener('drop', function (e) {
    if (editorDialog || (projectOp && projectOp.action === 'open')) { e.preventDefault(); e.stopImmediatePropagation(); }
  }, true);
  function releaseProbe(job) {
    var v = job.probe; job.probe = null;
    if (v) { v.removeAttribute('src'); v.load(); }
  }
  function discardOpen(job) {
    if (job.pending !== 'open' && job.pending !== 'probe') return;
    releaseProbe(job);
    push('project_command', JSON.stringify({action:'discard', n:++bridgeSeq}));
  }
  function openError(job, message) {
    discardOpen(job); lockWorkspace(job, false);
    job.pending = ''; job.prepared = null;
    projectControls(job, false);
    projectField('cancel').disabled = false;
    projectField('message').textContent = message;
  }
  function closeProjectDialog() {
    if (committing()) {
      if (!projectDialog.open) projectDialog.showModal();
      return;
    }
    var job = projectOp; projectOp = null;
    if (job) discardOpen(job);
    if (job && job.recovery && workspace.pending()) noteFile('暂存已保留。可从「打开项目」恢复或放弃，处理前暂停自动暂存。');
    if (projectDialog.open) projectDialog.close();
  }
  function positioned(v, data) {
    if (v.error) throw new Error('media');
    if (!v.readyState || v.seeking) return false;
    if (!Number.isFinite(v.duration) || v.duration <= 0 || Math.abs(v.duration - data.duration) > .25 ||
        data.view.t > v.duration + .001) throw new Error('duration');
    v.pause(); v.playbackRate = data.view.rate;
    var t = Math.min(data.view.t, v.duration);
    if (Math.abs(v.currentTime - t) > .001) { v.currentTime = t; return false; }
    return v.readyState >= 2 && v.videoWidth > 0 && Number.isFinite(v.currentTime);
  }
  function checkProbe(job) {
    var data = job.prepared, w = q('.tl-wrap');
    if (Date.now() - job.sent > 30000) return openError(job, '视频预检超时，原工作区未更改。请重试。');
    try { if (data.url && !positioned(job.probe, data)) return; }
    catch (e) { return openError(job, '无法读取视频或定位到保存的帧，原工作区未更改。'); }
    if (projectOp !== job || !projectDialog.open || job.pending !== 'probe' || data.n !== job.n ||
        bridgeSeq !== job.n || drag || processing() || window.NLE.busy || recentEdit !== job.edit ||
        w !== job.wrap || currentTaskId() !== job.task || ((w && w.dataset.trackId) || '') !== job.track ||
        job.edits !== JSON.stringify(w ? [edlOf(w), kfOf(w)] : [[], []]) ||
        data.saved !== projectField('choices').value) {
      return openError(job, '工作区已变化，请取消后重新打开。');
    }
    var input = q('#project_commit textarea, #project_commit input');
    if (!input) return openError(job, '提交控件尚未就绪，请重试。');
    // 只发一次非空 change；此后即使响应延迟也不能假定提交已取消。
    releaseProbe(job); lockWorkspace(job, true);
    job.pending = 'commit'; job.sent = Date.now(); job.n = ++bridgeSeq;
    projectField('cancel').disabled = true;
    projectField('message').textContent = '正在切换工作区…';
    input.value = JSON.stringify({n:job.n, open_n:data.n, ticket:data.ticket, task_id:job.task, track_id:job.track});
    input.dispatchEvent(new Event('input', {bubbles:true}));
    input.dispatchEvent(new Event('change', {bubbles:true}));
  }
  function restoreWorkspace(w, v) {
    var pending = restorePending, data = pending.view, S = window.NLE;
    var matched = w && w.dataset.taskId === data.task_id && w.dataset.trackId === data.track_id;
    if (!matched) {
      if (Date.now() > pending.deadline) projectField('message').textContent = '项目已打开，正在加载时间轴…';
      return;
    }
    // 历史绑定只依赖新时间轴，不能因为监视器加载较慢而丢弃。
    if (pending.mounted !== w) {
      pending.mounted = w; pending.stable = 0;
      if (playingSlice) releaseSlice(true);
      hideHover(); hideMenu(); historyCard = null; pendingCardEdits.clear();
      S.mem = Object.assign(Object.create(null), data.mem);
      syncHistoryLimit(true);
      var entry = historyFor(data.task_id, data.track_id);
      entry.t = data.t;
      S.curTrack = data.task_id + '|' + data.track_id;
      S.mounted = w; S.mountId = w.dataset.render; S.undo = entry.undo; S.redo = entry.redo;
      S.sel = data.sel; S.selSet = new Set(data.selSet); S.kfSel = data.kfSel;
      if (S.sel >= 0) S.selSet.add(S.sel);
      S.pendingClock = null; S.dispT = null; S.loop = data.loop; S.rate = data.rate;
      S._tlIdent = (w.dataset.duration || '') + '|' + (w.dataset.thumbs || '').slice(0,160);
      S.zoom = data.zoom; editScrollLeft = data.scroll;
      reapplyZoom(); paintSel(w); syncClipCard();
      var vp = q('.tl-vp',w); if (vp) vp.scrollLeft = data.scroll;
      var repeat = q('[data-act="loop"]'); if (repeat) repeat.classList.toggle('on', S.loop);
      var mailbox = q('#undo_push textarea') || q('#undo_push input'); S.puNonce = mailbox && mailbox.value;
    }
    var ready = false;
    try {
      // 不能用时长相等代替同一素材：旧监视器可能晚于时间轴被替换。
      var url = v && v.currentSrc && new URL(v.currentSrc, location.href);
      ready = !pending.url ? !v || (!v.currentSrc && !v.src)
        : url && url.origin === location.origin && decodeURIComponent(url.pathname) === decodeURIComponent(pending.url)
              && positioned(v, pending);
    } catch (e) { pending.deadline = 0; }
    if (!ready) {
      pending.stable = 0;
      if (Date.now() > pending.deadline) {
        projectField('message').textContent = '编辑记录已恢复，视频定位失败。';
        projectField('confirm').textContent = '重试加载'; projectField('confirm').disabled = !v;
      }
      return;
    }
    if (++pending.stable < 3) return;
    restorePending = null; lockWorkspace(projectOp, false); projectOp.pending = '';
    workspace.mounted(projectOp.recovery);
    lastProject = projectOp.recovery ? '' : pending.saved.replace(/\.hproj$/i,'');
    closeProjectDialog(); noteFile('已打开项目：' + pending.saved);
  }

  var operations = {save:'保存项目',open:'打开项目',edl:'导出剪辑表',video:'下载视频',monitor:'保存当前播放的视频'};
  var actionHints = {
    prep_start:'重跑会替换当前剪辑轨的切片',
    advanced_start:'从当前剪辑轨选片',
    prep_cfg_btn:'预处理设置',
    route_cfg_btn:'高级处理设置',
    render_btn:'在新标签预览成片',
    export_btn:'导出剪辑表（JSON）',
    new_edit_track:'新建剪辑轨',
    assess_cfg_btn:'设置',
    model_refresh:'刷新模型列表'
  };
  var extensions = {save:'.hproj',edl:'.json',video:'.mp4',monitor:'.mp4'};
  function projectField(id) { return projectDialog.querySelector('#project_' + id); }
  function projectControls(job, busy) {
    var browse = projectField('browse'), reset = projectField('default');
    if (browse) browse.disabled = busy;
    if (reset) { reset.hidden = !job.folder; reset.disabled = busy; }
    projectField('other').disabled = projectField('choices').disabled = busy;
    projectField('confirm').disabled = busy || !job.ready;
  }
  function sendCommand(cmd) {
    projectOp.n = cmd.n = ++bridgeSeq;
    projectOp.pending = cmd.action;
    if (cmd.action === 'open' && projectOp.recovery) cmd.recovery = projectOp.recovery.ticket;
    projectOp.sent = Date.now();
    projectControls(projectOp, true);
    if (cmd.action === 'list' || cmd.action === 'browse') {
      projectField('message').textContent = cmd.action === 'browse' ? '请选择文件夹…' : '正在读取工作目录…';
    } else {
      projectField('cancel').disabled = cmd.action !== 'open';
      projectField('message').textContent = ({save:'正在保存工作区与素材…',open:'正在校验项目与素材…',
        edl:'正在导出剪辑表…',video:'正在把切片合成视频…',monitor:'正在保存视频…'})[cmd.action];
      if (cmd.action === 'video') { projectOp.rendering = true; beginProcessing(cmd.task_id); }
    }
    if (cmd.recovery) cmd.action = 'recover';
    push('project_command', JSON.stringify(cmd));
  }
  function createDialog() {
    var el = document.createElement('dialog');
    el.id = 'project_dialog'; el.setAttribute('aria-labelledby','project_title');
    el.innerHTML = `<form id="project_form">
      <h2 id="project_title"></h2>
      <div class="project-directory"><span>位置</span><strong id="project_root"></strong>
        <button type="button" id="project_browse" title="选择其他文件夹">更改</button>
        <button type="button" id="project_default" hidden>恢复默认</button></div>
      <label id="project_filename">文件名<div class="name-box"><input required id="project_name" autocomplete="off" maxlength="120"><span id="project_suffix"></span></div></label>
      <label id="project_files">已保存的项目<select id="project_choices" size="6"></select></label>
      <p id="project_message" role="status"></p>
      <div class="project-foot"><button type="button" id="project_other">另存到其他位置</button>
      <button type="button" id="project_cancel">取消</button><button type="submit" id="project_confirm">保存</button></div>
    </form>`;
    document.body.appendChild(el);
    el.addEventListener('cancel', function (e) {
      e.preventDefault();
      if (!projectField('cancel').disabled) closeProjectDialog();
    });
    el.addEventListener('close', function () { if (!el.open) closeProjectDialog(); });
    q('#project_cancel',el).onclick = closeProjectDialog;
    var browse = q('#project_browse',el), reset = q('#project_default',el);
    if (browse) browse.onclick = function () {
      if (projectOp && el.open && !projectOp.pending && !browse.disabled) sendCommand({action:'browse'});
    };
    if (reset) reset.onclick = function () {
      if (projectOp && el.open && projectOp.folder && !projectOp.pending && !reset.disabled) sendCommand({action:'list'});
    };
    q('#project_other',el).onclick = function () {
      if (!projectOp || this.hidden || this.disabled) return;
      if (projectOp.recovery) return workspace.discard(projectOp);
      if (projectOp.action === 'open') { closeProjectDialog(); return workspace.show(); }
      var source = projectOp.origin; closeProjectDialog();
      systemSave = true;
      try { source.click(); } finally { systemSave = false; }
    };
    q('#project_choices', el).ondblclick = function () {
      if (!projectField('confirm').disabled) projectField('confirm').click();
    };
    q('form',el).onsubmit = function (e) {
      e.preventDefault();
      var job = projectOp;
      if (!job || !el.open || editorDialog || projectField('confirm').disabled) return;
      if (restorePending) {
        var player = vid();
        if (player && q('.tl-wrap') === restorePending.mounted) {
          projectField('confirm').disabled = true; restorePending.deadline = Date.now() + 30000;
          projectField('message').textContent = '正在重新加载视频…';
          player.src = restorePending.url; player.load();
        }
        return;
      }
      if (job.pending) return;
      var action = job.action, input = projectField('name'), name = input.value.trim();
      if (action === 'open') name = projectField('choices').value;
      if (!name || /[\\/:*?"<>|]/.test(name) || /^[.]/.test(name)) {
        projectField('message').textContent = '文件名无效，请勿包含路径。'; return;
      }
      var cmd = {action:action, name:name, task_id:job.task, track_id:job.track};
      if (job.folder) cmd.folder = job.folder;
      if (action === 'open') {
        var target = dialogTarget(wrap()), listId = job.n;
        function openSelected(ok) {
          if (!ok || projectOp !== job || !el.open || job.pending || restorePending || job.n !== listId) return;
          var current = wrap();
          if (!job.ready || projectField('confirm').disabled || projectField('choices').value !== name
              || job.folder !== (cmd.folder || '') || currentTaskId() !== job.task
              || ((current && current.dataset.trackId) || '') !== job.track || drag || processing() || window.NLE.busy
              || (job.task && (!target || target !== dialogTarget(current)))) {
            return openError(job, '工作区或所选项目已变化，请重新确认。');
          }
          job.edit = recentEdit; job.wrap = current;
          cmd.edl = current ? edlOf(current) : []; cmd.kf = current ? kfOf(current) : [];
          job.edits = JSON.stringify([cmd.edl, cmd.kf]);
          sendCommand(cmd);
        }
        if (!job.task) return openSelected(true);
        return showEditorDialog({title:'替换当前工作区？', detail:name, accept:'打开项目',
          message:'未保存的修改会丢失。'}, openSelected);
      }
      if (action === 'video' || action === 'edl') cmd.bounds = job.bounds;
      if (action !== 'save') { sendCommand(cmd); return; }
      // Ctrl+S 也要等正在输入的描述失焦、写回并收到最后一次撤销快照。
      projectControls(job, true);
      function collect() {
        if (projectOp !== job || !el.open) return;
        var w = wrap();
        if (!w || job.task !== w.dataset.taskId || job.track !== w.dataset.trackId || (editingLocked() && !framePending && !historyPending)) {
          projectField('message').textContent = '工作区已变化，请取消后重试。'; return;
        }
        if (framePending || historyPending || Date.now() - recentEdit < 400 || (vid() && vid().seeking)) {
          projectField('message').textContent = '正在同步最后一次编辑…';
          setTimeout(collect, 75); return;
        }
        cmd.view = takeView(w); cmd.edl = edlOf(w);
        sendCommand(cmd);
      }
      collect();
    };
    return el;
  }
  function showFileDialog(action, origin, recovery) {
    if (editorDialog || projectOp || restorePending || drag || processing()) return;
    var w = wrap(), data = w && w.dataset;
    if (action !== 'open' && (!data || !data.taskId)) return;
    if (document.activeElement && document.activeElement.blur) document.activeElement.blur();
    var movie = vid(); if (movie) movie.pause();
    hideMenu(); hideHover();
    var el = projectDialog || (projectDialog = createDialog());
    projectOp = {action:action, origin:origin, folder:'', ready:false, task:(data && data.taskId) || '', track:(data && data.trackId) || '',
      bounds:w ? edlOf(w).map(function (c) {return [c.start,c.end];}) : []};
    var opening = action === 'open';
    projectOp.recovery = recovery;
    q('.project-directory',el).hidden = !!recovery;
    projectField('title').textContent = operations[action];
    projectField('root').title = '';
    projectField('root').textContent = '工作目录';
    projectField('filename').hidden = opening; projectField('files').hidden = !opening;
    projectField('choices').replaceChildren();
    projectField('other').hidden = !['edl','video','monitor'].includes(action) && !(opening && workspace.pending());
    projectField('other').textContent = opening ? '临时项目' : '另存到其他位置';
    projectField('cancel').textContent = '取消';
    projectField('cancel').disabled = false;
    projectControls(projectOp, true);
    projectField('confirm').textContent = opening ? '打开' : '保存';
    projectField('message').textContent = '';
    var input = projectField('name'); input.disabled = opening;
    input.value = action === 'save' ? (lastProject || nleSrcBase()) : nleSrcBase() + (action === 'monitor' ? '' : '_clip');
    projectField('suffix').textContent = extensions[action] || '';
    if (recovery) {
      projectOp.ready = true;
      projectField('title').textContent = '恢复临时项目？';
      projectField('files').hidden = true;
      projectField('choices').add(new Option('临时项目','临时项目',true,true));
      projectField('message').textContent = '暂存于 ' + new Date(recovery.saved*1000).toLocaleString()
        + '。保留至 ' + new Date(recovery.expires*1000).toLocaleString() + '。';
      projectField('confirm').textContent = '恢复项目';
      projectField('other').textContent = '放弃暂存';
      projectField('cancel').textContent = '稍后';
      projectControls(projectOp, false);
      el.showModal(); projectField('confirm').focus(); return;
    }
    el.showModal();
    if (!opening) { input.focus(); input.select(); }
    sendCommand({action:'list'});
  }
  function projectTick() {
    // Gradio 按钮重建后也要有原生悬停提示，不根据按钮文字猜用途。
    for (var id in actionHints) {
      var actionButton = document.getElementById(id);
      if (actionButton && actionButton.title !== actionHints[id]) actionButton.title = actionHints[id];
    }
    qa('#nle_monitor a[download], #nle_monitor button[aria-label="Download"]').forEach(function (button) {
      if (button.title !== operations.monitor) button.title = operations.monitor;
    });
    var save = q('#save_project'), open = q('#open_project');
    var busy = !!(window.NLE.busy || projectOp || restorePending);
    if (save) save.disabled = busy || !currentTaskId();
    if (open) open.disabled = busy;
    if (projectOp && !projectDialog.open) closeProjectDialog();
    if (restorePending) { restoreWorkspace(q('.tl-wrap'),vid()); return; }
    var job = projectOp;
    if (!job || !job.pending) return;
    if (job.pending === 'probe') return checkProbe(job);
    var commit = job.pending === 'commit', elapsed = Date.now() - job.sent;
    if (job.pending === 'open' && elapsed > 120000) return openError(job, '项目校验超时，原工作区未更改。请重试。');
    var box = q(commit ? '#project_committed textarea, #project_committed input' : '#project_reply textarea, #project_reply input');
    // 新 task_id 只由本次提交发布。回执控件重挂丢值时，已经落地的时间轴也是提交凭据。
    if (commit && elapsed > 30000 && currentTaskId() === job.prepared.view.task_id && currentTaskId() !== job.task) {
      return mountProject(job);
    }
    if (!box || !box.value || box.value === job.last) {
      if (elapsed > 30000) {
        projectField('cancel').disabled = commit;
        projectField('message').textContent = commit ? '正在打开项目，请勿关闭页面。' :
          job.pending === 'browse' ? '请在系统窗口中选择文件夹。' :
          job.pending === 'list' ? '仍在读取工作目录，可取消后重试。' :
          job.action === 'open' ? '仍在读取项目，可取消。' : '关闭窗口不会取消后台任务。';
      }
      return;
    }
    job.last = box.value;
    var data;
    try { data = JSON.parse(box.value); } catch (e) { return; }
    if (!data || data.n !== job.n) return;
    if (commit) {
      if (data.error) return openError(job, data.error);
      if (data.ticket !== job.prepared.ticket) return;
      return mountProject(job);
    }
    if (job.pending === 'open') {
      if (data.error) return openError(job, data.error);
      if (!data.ticket || !data.view || !Number.isFinite(data.view.t) || !Number.isFinite(data.duration) ||
          typeof data.url !== 'string' || (data.duration === 0
            ? data.url !== '' || data.view.t !== 0 || data.view.track_id !== 'source'
            : data.duration < 0 || !/^\/gradio_api\/file=(?:\/|[a-z]%3A(?:%5C|\/))/i.test(data.url))) {
        return openError(job, '项目预检数据无效，请重试。');
      }
      job.pending = 'probe'; job.sent = Date.now(); job.prepared = data;
      if (!data.url) return checkProbe(job);
      projectField('message').textContent = '正在验证视频与保存的帧位置…';
      var probe = job.probe = document.createElement('video');
      probe.muted = true; probe.preload = 'auto'; probe.src = data.url;
      return;
    }
    var pending = job.pending; job.pending = ''; job.rendering = false;
    projectField('cancel').disabled = false;
    var directory = pending === 'list' || pending === 'browse';
    // 只有完整的目录回执才能一起替换显示路径、文件列表和本次弹窗的目录票据。
    if (directory && !data.cancelled && !data.error &&
        (typeof data.root !== 'string' || !data.root || !Array.isArray(data.names) ||
         (typeof data.folder !== 'string' && !(pending === 'list' && data.folder === undefined)))) {
      data.error = '无法读取文件夹，请重试。';
    }
    if (data.error || data.cancelled) {
      projectControls(job, false);
      projectField('message').textContent = data.error || '已取消选择，位置未更改。';
      return;
    }
    if (directory) {
      job.folder = data.folder || '';
      job.ready = job.action !== 'open' || data.names.length > 0;
      projectField('root').textContent = projectField('root').title = data.root;
      projectControls(job, false);
      if (job.action === 'open') {
        var selectBox = projectField('choices');
        selectBox.replaceChildren();
        data.names.forEach(function (name) { selectBox.add(new Option(name,name)); });
        projectField('message').textContent = data.names.length ? '' : '未找到项目，请更改位置。';
        if (data.names.length) { selectBox.selectedIndex = 0; selectBox.focus(); }
      } else {
        projectField('message').textContent = job.action === 'save' ? '同名另存。迁移时请带上 project_media 文件夹。' :
          job.action === 'monitor' ? '不合并切片。' :
          job.action === 'edl' ? job.bounds.length + ' 段 · JSON，不含视频' :
          '当前轨 ' + job.bounds.length + ' 段 · 合成 MP4';
      }
      return;
    }
    if (pending === 'save') { workspace.clean(); lastProject = data.saved.replace(/\.hproj$/i,''); }
    noteFile(operations[pending] + '完成：' + data.saved);
    closeProjectDialog();
  }
  function mountProject(job) {
    job.pending = 'mount';
    projectField('message').textContent = '正在恢复编辑历史与播放位置…';
    restorePending = Object.assign(job.prepared, {deadline:Date.now()+30000, stable:0});
    restoreWorkspace(q('.tl-wrap'), vid());
  }
  document.addEventListener('click', function (e) {
    if (systemSave || !e.target.closest || typeof HTMLDialogElement === 'undefined') return;
    var button = e.target.closest('#save_project, #open_project, #export_btn, #download_track, #nle_monitor a[download], #nle_monitor button[aria-label="Download"]');
    if (!button || button.disabled) return;
    e.preventDefault(); e.stopImmediatePropagation();
    var action = {save_project:'save',open_project:'open',export_btn:'edl',download_track:'video'}[button.id] || 'monitor';
    showFileDialog(action, button);
  }, true);
"""

PROJECT_CSS = """
#main_row .nle-side:has(> #assess_cfg_btn) { grid-template-rows: auto auto auto minmax(0,1fr) repeat(4, auto); }
#main_row .nle-side > #project_row { grid-row: 7; border: none !important; background: transparent !important; }
#main_row .nle-side > #assess_cfg_btn { grid-row: 8; }
#main_row #project_row, #main_row #project_row :is(.html-container, .prose) {
  padding: 0 !important; margin: 0 !important; min-width: 0 !important; width: 100% !important;
}
#main_row .project-actions { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 8px; }
#main_row .project-actions button, #project_dialog button {
  display: inline-flex; justify-content: center; align-items: center; height: 36px; min-width: 0;
  font: 600 13px 'Segoe UI','Microsoft YaHei UI',sans-serif; border-radius: 6px;
  padding: 0 8px; color: #e5e9ef; background: #23272d; cursor: pointer; border: 1px solid #414852;
}
#main_row .project-actions button:hover, #project_dialog button:hover { border-color: #778392; background: #303740; }
#main_row .project-actions button:disabled, #project_dialog button:disabled { opacity: .5; cursor: not-allowed; }
#project_dialog { width: min(480px, 100vw - 40px); max-height: calc(100dvh - 24px); box-sizing: border-box;
  margin: auto; padding: 24px; color-scheme: dark; color: #e9edf2; border: 1px solid #414954; border-radius: 12px;
  background: #1b1e23; box-shadow: 0 20px 68px #0009; font: 14px/1.55 'Segoe UI','Microsoft YaHei UI',sans-serif; }
#project_dialog::backdrop { background: #05080b9c; }
#project_dialog [hidden] { display: none !important; }
#project_dialog h2 { font-size: 19px; margin: 0 0 20px; font-weight: 600; }
#project_dialog .project-directory { display: flex; gap: 8px; align-items: center; color: #9fa9b7; margin-bottom: 16px; }
#project_dialog .project-directory strong { flex: 1; min-width: 0; font-weight: 500; color: #e5e9ef;
  overflow-wrap: anywhere; overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }
#project_dialog .project-directory button { flex: none; height: 29px; padding: 0 10px; white-space: nowrap; }
#project_dialog #project_browse { border-color: #89673c; color: #ffd390; background: #382f23; }
#project_dialog #project_browse:hover { border-color: #eab35b; background: #4a3923; }
#project_dialog label { color: #cdd4df; }
#project_dialog :is(.name-box, select) { display: flex; box-sizing: border-box; align-items: center; width: 100%; padding: 0 12px;
  background: #111419; border: 1px solid #414953; margin-top: 6px; border-radius: 6px; }
#project_dialog .name-box:focus-within, #project_dialog select:focus { border-color: #eab35b; outline: none; }
#project_dialog input { flex: 1; min-width: 0; color: #edf1f5; font-size: 15px; background: transparent; height: 40px; border: 0; outline: none; }
#project_dialog select { display: block; padding: 4px; color: #edf1f5; font-size: 14px; }
#project_dialog option { padding: 7px; border-radius: 4px; }
#project_dialog option:checked { background: #574324; color: #ffd390; }
#project_suffix, #project_message { color: #abb5c3; font-size: 13px; }
#project_message { margin: 10px 0 20px; min-height: 22px; overflow-wrap: anywhere; }
#project_dialog .project-foot { display: flex; align-items: center; justify-content: flex-end; gap: 10px; }
#project_dialog button { padding: 0 18px; }
#project_dialog #project_other { margin-right: auto; background: transparent; padding: 0; border: 0; color: #bdc7d5; }
#project_dialog #project_confirm { background: #f6b34a; color: #221806; border-color: transparent; }
#project_dialog #project_confirm:hover { background: #ffc267; }
@media (max-height: 630px) {
  #main_row .nle-side:has(> #assess_cfg_btn) { gap: 4px !important; }
  #main_row #vid_acc #video_src { --upload-height: 80px; }
  #main_row :is(#prep_row,#route_row) { --field-height: 32px; margin: 0 !important; }
  #main_row .nle-side:has(> #assess_cfg_btn) button.btn-run { height: 32px !important; min-height: 32px !important; }
  #main_row .nle-side:has(> #assess_cfg_btn) > :is(.side-box,#vid_acc) { padding: 4px 8px !important; }
}
@media (max-width: 1120px) { #main_row .project-actions { gap: 5px; } }
"""