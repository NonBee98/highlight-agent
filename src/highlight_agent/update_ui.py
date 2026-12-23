"""Settings, non-modal download completion and the short restart barrier."""

PANEL = '''<div class="update-line"><div><strong>软件更新</strong>
<p role="status" data-update-status>GitHub · main</p></div>
<button type="button" data-update-action="check">检测更新</button>
<button type="button" hidden data-update-action="apply">重启并更新</button></div>'''

UPDATE_JS = r"""
  (function () {
    if (!window.addEventListener || typeof window.fetch !== 'function') return;
    let state = null, later = '', polling = false, waiting = false, next = 0, seenPage = '';
    const busy = new Set(['checking', 'downloading', 'verifying', 'staging']);
    const wait = delay => new Promise(resolve => setTimeout(resolve, delay));
    function notify(text, ready) {
      let box = document.getElementById('update_notice');
      if (!box) {
        box = document.createElement('aside');
        box.id = 'update_notice';
        box.setAttribute('role', 'status');
        box.innerHTML = '<span></span><button type="button" data-update-action="later">稍后</button>' +
          '<button type="button" data-update-action="apply">重启并更新</button>';
        document.body.append(box);
      }
      box.firstChild.textContent = text;
      box.lastChild.hidden = !ready;
      box.children[1].textContent = ready ? '稍后' : '知道了';
      box.hidden = false;
    }
    function draw(message) {
      const panel = q('#editor_update');
      if (!panel || !state) return;
      const line = q('[data-update-status]', panel), check = q('[data-update-action="check"]', panel);
      const apply = q('[data-update-action="apply"]', panel);
      if (!line || !check || !apply) return;
      const ready = state.phase === 'ready';
      const version = state.available && state.available !== state.current ? ' → v' + state.available : '';
      const current = /^\d/.test(state.current) ? '当前 v' + state.current : state.current;
      line.textContent = current + version + ' · ' + (message || state.message || 'GitHub · main');
      line.title = state.commit || '';
      check.textContent = state.phase === 'failed' ? '重新检测' : '检测更新';
      check.hidden = ready;
      apply.hidden = !ready;
      check.disabled = busy.has(state.phase) || waiting;
      apply.disabled = waiting;
    }
    async function command(action, page, ticket) {
      const payload = {action, page};
      if (ticket) payload.ticket = ticket;
      const response = await fetch('/editor/update', {method:'POST', cache:'no-store', redirect:'error',
        credentials:'same-origin', headers:{'Content-Type':'application/json'},
        body:JSON.stringify(payload), signal:AbortSignal.timeout(15000)});
      const data = await response.json();
      if (!response.ok) throw {blocked: data.message || '无法检测，请在本机编辑器中刷新后重试。'};
      return data;
    }
    async function poll(action) {
      const page = uploadPage();
      if (waiting || !page) return;
      if (polling) {
        if (action === 'check' && !busy.has(state?.phase)) {
          while (polling) await wait(100);
          if (page === uploadPage() && state?.phase !== 'ready' && !busy.has(state?.phase)) poll('check');
        }
        return;
      }
      polling = true;
      try {
        const old = state;
        const result = await command(action, page);
        if (waiting || page !== uploadPage()) return;
        state = result;
        seenPage = page;
        draw();
        if (state.phase === 'ready' && later !== state.ticket && old?.ticket !== state.ticket) {
          notify('v' + state.available + ' 更新已就绪', true);
        } else if (state.phase === 'failed' && old?.phase !== 'failed') {
          notify(state.message, false);
        }
      } catch (e) {
        const message = e.blocked || '无法连接编辑器，请重试。';
        draw(message);
        if (action === 'check') notify(message, false);
      } finally {
        polling = false;
        next = Date.now() + (busy.has(state?.phase) ? 900 : 6000);
      }
    }
    function blocked() {
      if (currentTaskId() || q('.task-tab') || q('#video_src .filename')) return '请先保存项目并关闭所有项目标签，再重试。';
      if (workspace.pending()) return '请先处理暂存项目。';
      if (projectOp || restorePending || editorDialog || drag || historyPending || framePending ||
          window.NLE.busy || pendingUploads.length || readyUpload || processing()) return '编辑器正忙，请稍后重试。';
      return '';
    }
    async function healthy(target) {
      const until = Date.now() + 155000;
      while (Date.now() < until) {
        await wait(800);
        try {
          const response = await fetch('/editor/update/health', {cache:'no-store', redirect:'error',
            credentials:'same-origin', signal:AbortSignal.timeout(2500)});
          if (!response.ok) continue;
          const h = await response.json();
          if (h.ticket !== target.ticket || h.ready !== true) continue;
          if (h.rolled_back === true && h.current === target.current) return 'rollback';
          if (h.rolled_back === false && h.current === target.available && h.commit === target.commit) return 'updated';
        } catch (e) {}  // The old listener closes before its replacement binds the same port.
      }
      return '';
    }
    async function apply() {
      if (waiting || state?.phase !== 'ready') return;
      const reason = blocked();
      if (reason) { draw(reason); notify(reason, false); return; }
      const target = state;
      waiting = true;
      const dialog = document.createElement('dialog');
      dialog.id = 'update_wait';
      dialog.setAttribute('aria-label', '正在重启编辑器');
      dialog.textContent = '正在重启编辑器，等待新版本就绪…';
      dialog.addEventListener('cancel', event => event.preventDefault());
      editorDialog = dialog;
      document.body.append(dialog);
      dialog.showModal();
      try {
        try {
          const response = await command('apply', uploadPage(), target.ticket);
          if (response.phase !== 'restarting') {
            state = response;
            throw {blocked:response.message || '未能更新，请重试。'};
          }
        } catch (e) {
          if (e.blocked) throw e;
          // A dropped response does not prove that the server rejected the restart.
        }
        const outcome = await healthy(target);
        if (!outcome) throw {blocked:'未能确认服务状态，请检查端口或手动启动编辑器。'};
        if (outcome === 'rollback') {
          dialog.textContent = '新版启动失败，已回滚，正在恢复原版本…';
          await wait(1800);
        }
        location.reload();
        return;
      } catch (e) {
        const message = e.blocked || '未能更新，请重试。';
        dialog.close(); dialog.remove(); editorDialog = null;
        waiting = false;
        draw(message); notify(message, false);
      }
    }
    document.addEventListener('click', event => {
      const button = event.target.closest?.('[data-update-action]');
      if (!button || !button.closest('#editor_update, #update_notice') || !event.isTrusted) return;
      event.preventDefault();
      event.stopPropagation();
      const action = button.dataset.updateAction;
      if (action === 'later') {
        later = state?.ticket;
        button.closest('#update_notice').hidden = true;
      } else if (action === 'apply') apply();
      else if (action === 'check') {
        if (!uploadPage()) notify('编辑器尚未连接，请稍后重试。', false);
        else poll('check');
      }
    }, true);
    setInterval(() => {
      if (waiting || polling || Date.now() < next || !uploadPage()) return;
      if (seenPage !== uploadPage() || busy.has(state?.phase) || q('#general_pop_wrap:not(.pop-hidden)')) poll('status');
    }, 450);
  })();
"""

UPDATE_CSS = """
#nle-tab #editor_update .update-line, #update_notice {
  display: flex; align-items: center; gap: 12px; color: #edf1f7; line-height: 1.55;
}
#nle-tab #editor_update .update-line > div { flex: 1; min-width: 0; }
#nle-tab #editor_update [data-update-status] { color: #b5becc; font-size: 13px; margin: 4px 0 0; }
#nle-tab #editor_update button, #update_notice button {
  flex: none; background: #333a44; color: #e9edf3; border: 1px solid #515a66; border-radius: 8px;
  cursor: pointer; padding: 7px 13px; font: inherit; font-weight: 600; white-space: nowrap;
}
#nle-tab #editor_update [data-update-action=apply], #update_notice [data-update-action=apply] {
  color: #211804; border-color: transparent; background: #f6b34a;
}
#nle-tab #editor_update button:disabled { opacity: .55; cursor: wait; }
#nle-tab #editor_update button:hover, #update_notice button:hover { filter: brightness(1.15); }
#nle-tab #editor_update [hidden], #update_notice[hidden], #update_notice [hidden] { display: none !important; }
#update_notice, #update_wait {
  position: fixed; background: #20252d; color: #edf1f7; box-shadow: 0 12px 42px #0008;
  font: 14px/1.5 'Segoe UI','Microsoft YaHei UI',sans-serif; padding: 14px 18px;
  border: 1px solid #434c58; border-radius: 12px; max-width: min(480px, 90vw); box-sizing: border-box;
}
#update_notice { right: 18px; bottom: 22px; z-index: 2147483640; flex-wrap: wrap; }
#update_wait { inset: 0; margin: auto; padding: 24px; }
#update_wait::backdrop { background: #06080cb3; }
"""
