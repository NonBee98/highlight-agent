"""任务启动互斥、编辑锁、进度条和日志回执。"""

PROCESSING_CSS = r"""
#main_row .side-box button.btn-run.nle-running { cursor: pointer !important; }
#main_row .side-box button.btn-run.nle-running[aria-disabled=true] { opacity: .55 !important; cursor: not-allowed !important; }
#main_row .side-box button.btn-run.nle-running img, #main_row [data-ha-rail] button.job-stop svg { display: none !important; }
#main_row .side-box button.btn-run.nle-running::before, #main_row [data-ha-rail] button.job-stop::before {
  content: ''; display: block; width: .85em; height: .85em; border-radius: .15em; background: currentColor;
}
#main_row [data-ha-rail] button.job-stop[data-ha-action] { background: var(--studio-gold, #f6b34a); color: #241907; }
"""

PROCESSING_JS = r"""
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

  // 启动点击 → 服务器首帧 → 按钮复位。不能把轮询缓存当作事件发生时的锁。
  var busyTask = '', launchUntil = 0, lastAssessTask = '';
  window.NLE.finishLaunch = function () { launchUntil = 0; };
  var cancelRequested = '';
  function cancelAction(button) {
    var text = (button.textContent || '').trim();
    if (button.id === 'prep_start' && text === '取消预处理') return 'prep';
    if (button.id === 'advanced_start' && text === '取消高级处理') return 'advanced';
    return '';
  }
  function jobTicket(action) {
    var raw = q('#job_ticket textarea, #job_ticket input')?.value;
    if (!raw) return null;
    try {
      var data = JSON.parse(raw);
      if (Array.isArray(data) && data.length === 3 && data[0] === action && data[1] && data[2])
        return {raw:raw, task:data[1]};
    } catch (_) {}
    return null;
  }
  function syncRunControl(button, action) {
    var kind = button.id === 'prep_start' ? 'prep' : 'advanced';
    var ticket = action && jobTicket(action);
    if (ticket) busyTask = ticket.task;
    var away = action && (!ticket || ticket.task !== currentTaskId());
    if (away && button.getAttribute('aria-disabled') !== 'true') {
      button.dataset.jobAway = '1'; button.setAttribute('aria-disabled', 'true');
    } else if (!away && button.dataset.jobAway) {
      delete button.dataset.jobAway; button.removeAttribute('aria-disabled');
    }
    var name = kind === 'prep' ? '预处理' : '高级处理';
    var label = (action ? '取消' : '开始') + name;
    var rail = q('[data-ha-rail] button[data-ha-action=' + kind + ']');
    if (rail && rail.title !== label) {
      rail.title = label;
      rail.setAttribute('aria-label', label);
      rail.classList.toggle('job-stop', !!action);
    }
    if (typeof actionHints !== 'undefined') {
      actionHints[button.id] = away ? '请返回处理中的项目取消' : action ? label :
          kind === 'prep' ? '重跑会替换当前剪辑轨的切片' : '从当前剪辑轨选片';
    }
    return ticket;
  }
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
      var action = cancelAction(b);
      var active = !!action || (b.textContent || '').trim().indexOf('⏳') === 0;
      if (b.id === 'prep_start' || b.id === 'advanced_start') syncRunControl(b, action);
      if (b.classList && b.classList.contains('nle-running') !== active) {
        b.classList.toggle('nle-running', active);
        // 折叠栏会禁用 aria-busy 的按钮；可取消的按钮仍是可交互动作。
        if (active && !action) b.setAttribute('aria-busy', 'true');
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
    cancelRequested = '';
    return false;
  }

  function editingLocked(switching) {
    // 图钉操作由服务端确认入栈。短写未返回前不能抢先提交下一次本地快照。
    return (drag && drag.kind === 'pin') || frameWritePending(switching) || ((processing() || window.NLE.busy) && ownsProcessing());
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
    // 折叠栏只有外层是真实点击。把同一份首帧锁留给这一层，转发的 click 不再加锁。
    if (button?.dataset?.haAction === 'prep' || button?.dataset?.haAction === 'advanced') {
      if (editorDialog || projectOp || restorePending || q('.pop-wrap:not(.pop-hidden)')) return;
      run = q(button.dataset.haAction === 'prep' ? '#prep_start' : '#advanced_start');
    }
    if (run && cancelAction(run)) {
      // 在 Gradio 的启动事件以及折叠栏转发前截获。票据在点击时复制，不能让迟到请求读取新票。
      e.preventDefault(); e.stopImmediatePropagation();
      var ticket = jobTicket(cancelAction(run));
      if (!ticket || ticket.task !== currentTaskId() || run.disabled || editorDialog || projectOp || restorePending) return;
      var input = q('#job_cancel_request textarea, #job_cancel_request input');
      if (input) {
        cancelRequested = input.value = ticket.raw;
        input.dispatchEvent(new Event('input', {bubbles:true}));
      }
      return;
    }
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
    if (editingLocked(trackLabel && !e.target.closest('.tl-track-x'))) {
      e.preventDefault();
      e.stopImmediatePropagation();
      hideMenu();
      return;
    }
    if (addTrack) {
      expectTrack();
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

  function followTraceTail() {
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
  }

  function paintProgressBar(progressActive, pct) {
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
  }

  function syncTaskProgress(w, running, busyNow) {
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
      if (cancelRequested && q('#job_ticket textarea, #job_ticket input')?.value === cancelRequested) {
        message = '正在取消…'; pct = null;
      }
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
    paintProgressBar(progressActive, pct);
    if (logEl) syncTaskLog(logEl, running);
  }

  function syncTaskLog(logEl, running) {
    // 服务端可能整块替换任务日志；把启动时的快照补回，并接上模型消息。
    var snap = window.NLE.logSnap;
    if (snap && window.NLE.logBusy && logEl.value && !logEl.value.startsWith(snap)) {
      logEl.value = snap + '\n\n────────────────\n\n' + logEl.value;
    }
    window.NLE.logBusy = running;
    if (!running) window.NLE.logSnap = '';
    receiveWeightNotices();
    if (logEl.value !== window.NLE._lastLogVal) {
      window.NLE._lastLogVal = logEl.value;
      logEl.scrollTop = logEl.scrollHeight;
    }
  }
"""