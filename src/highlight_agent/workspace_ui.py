"""Per-document heartbeat and recovery. Shares the editor's closure and project modal."""

WORKSPACE_JS = r"""
  var workspace = (function () {
    var page = '', secret = '', attached = false, closing = false, busy = false;
    var pending = null, offered = false, last = '', next = 0, pulse = 0, notified = false;
    var releaseSlot = null, storageKey = 'highlight.editor.recovery.v1';
    function token() {
      var bits = crypto.getRandomValues(new Uint8Array(32));
      return Array.from(bits, n => n.toString(16).padStart(2, '0')).join('');
    }
    function claim() {
      var slot = sessionStorage.getItem(storageKey);
      if (!/^[a-f0-9]{64}$/.test(slot || '')) slot = token();
      function own(key) { sessionStorage.setItem(storageKey, key); secret = key; }
      if (!navigator.locks) {
        if (window.opener && performance.getEntriesByType('navigation')[0]?.type === 'navigate') slot = token();
        return own(slot);
      }
      // Duplicating a tab can copy sessionStorage. Never give it the live tab's slot.
      async function reserve(key) {
        // Lock names are visible via navigator.locks.query(). Never publish the capability there.
        var digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(key));
        var name = Array.from(new Uint8Array(digest), n => n.toString(16).padStart(2, '0')).join('');
        await navigator.locks.request('highlight:' + name, {ifAvailable:true}, function (lock) {
          if (!lock) return reserve(token());
          if (closing) return;
          own(key);
          return new Promise(resolve => { releaseSlot = resolve; });
        });
      }
      reserve(slot).catch(unavailable);
    }
    function unavailable() {
      if (!notified) noteFile('临时项目未保存，请使用「保存项目」。');
      notified = true;
    }
    async function request(action, options) {
      var response = await fetch('/editor/page', {method:'POST', credentials:'same-origin',
        cache:'no-store', headers:{'Content-Type':'application/json'},
        body: JSON.stringify(Object.assign({action:action,page:page},options))});
      if (!response.ok) throw response.status;
      return response.json();
    }
    // Same-depth edits (e.g. replacing a redo step between ticks) also count.
    // Retain references to the immutable snapshot strings, not another JSON copy.
    var priorHistory = new Map(), historyVersion = 0;
    function historyMark() {
      var count = 0, changed = false;
      function same(a,b) { return a.length === b.length && a.every((v,i)=>v === b[i]); }
      for (var [key,h] of Object.entries(window.NLE.mem)) {
        if (!h.undo.length && !h.redo.length) continue;
        count++;
        var previous = priorHistory.get(key);
        if (!previous || !same(h.undo, previous.undo) || !same(h.redo, previous.redo)) {
          changed = true; break;
        }
      }
      if (changed || count !== priorHistory.size) {
        priorHistory.clear();
        for (var [key,h] of Object.entries(window.NLE.mem)) {
          if (h.undo.length || h.redo.length) priorHistory.set(key, {undo:h.undo.slice(), redo:h.redo.slice()});
        }
        historyVersion++;
      }
      return historyVersion;
    }
    function signature(w) {
      if (!w || !w.dataset.taskId) return '';
      var tabs = qa('.task-tab').map(t=>[t.dataset.task, t.textContent]);
      var pins = qa('.tl-pin', w).map(t=>t.dataset.at);
      var histories = historyMark();
      var nonce = /"nonce"\s*:\s*(\d+)/.exec(window.NLE.puNonce || '');
      return JSON.stringify([tabs, nonce && nonce[1], w.dataset.taskId, w.dataset.trackIds, w.dataset.trackId,
          w.dataset.mediaKey, w.dataset.summaryKey, q('.tl-data',w)?.textContent,
          q('.tl-kfdata',w)?.textContent, pins, histories,
          q('#workspace_revision textarea, #workspace_revision input')?.value || '']);
    }
    function snapshot(w) {
      return {n:++bridgeSeq, view:takeView(w, true), edl:edlOf(w), kf:kfOf(w)};
    }
    function clean() {
      last = signature(q('.tl-wrap'));
      notified = false;
      var button = q('#save_project'); if (button) delete button.dataset.draftTime;
    }
    function mounted(recovery) {
      if (recovery) { pending = null; offered = false; }
      clean();
    }
    async function attach() {
      busy = true;
      try {
        pending = (await request('attach',{secret:secret})).offer;
        attached = true;
      } catch (e) {
        next = Date.now() + (e === 409 ? 750 : 5000);
        if (e !== 409) unavailable();
      } finally { busy = false; }
    }
    function showRecovery() {
      if (!pending || projectOp || editorDialog || restorePending) return;
      offered = true;
      showFileDialog('open', q('#open_project'), pending);
    }
    async function discard(job) {
      if (!pending || projectOp !== job || job.recovery !== pending || job.pending || job.discarding) return;
      job.discarding = true;
      projectControls(job, true); projectField('cancel').disabled = true;
      try {
        const result = await request('discard', {ticket:pending.ticket, n:++bridgeSeq});
        if (!result.cleared) throw Error();
        if (pending !== job.recovery) return;
        pending = null; offered = false;
        if (projectOp === job) closeProjectDialog();
        noteFile('已放弃临时项目。');
      } catch (e) {
        if (projectOp !== job) return;
        job.discarding = false;
        projectField('message').textContent = '清理失败，请重试。';
        projectControls(job, false); projectField('cancel').disabled = false;
      }
    }
    async function save(w, mark) {
      busy = true;
      try {
        var data = mark ? await request('save', {snapshot:snapshot(w)}) :
          await request('empty', {ticket:null,n:++bridgeSeq});
        if (!(data.saved || data.cleared)) return;
        if (!data.expires) clean();
        if (mark && data.expires) {
          var button = q('#save_project');
          if (!last || notified || (button && !button.dataset.draftTime)) {
            noteFile('已暂存临时项目 · 保留 24 小时。长期保留请保存项目。');
          }
          if (button) button.dataset.draftTime = new Date(data.expires*1000).toLocaleString();
        }
        last = mark; notified = false;
      } catch (e) { unavailable(); next = Date.now() + 5000; }
      finally { busy = false; }
    }
    function tick() {
      if (closing || typeof window.fetch !== 'function') return;
      if (!page) {
        var value = q('#workspace_page textarea, #workspace_page input')?.value;
        if (!/^[a-f0-9]{64}$/.test(value || '')) return;
        page = value;
        try { claim(); } catch (e) { unavailable(); }
      }
      var now = Date.now();
      if (now >= pulse) {
        pulse = now + 20000;
        request('ping').catch(function (e) {
          pulse = Date.now() + 5000;
          if (e === 400 && !notified) { noteFile('工作区已断开，请刷新页面恢复临时项目。'); notified = true; }
        });
      }
      if (!secret || busy || now < next) return;
      if (!attached) return attach();
      if (projectOp || restorePending || editorDialog || drag || framePending || historyPending ||
          now - recentEdit < 450 || q('.pop-wrap:not(.pop-hidden)')) return;
      if (pending && now >= pending.expires * 1000) { pending = null; offered = false; }
      if (pending) {
        if (!offered && !window.NLE.busy) showRecovery();
        return;
      }
      next = now + 1000;
      var w = q('.tl-wrap');
      if (!w || w !== window.NLE.mounted || currentTaskId() !== (w.dataset.taskId || '')) return;
      var mark = signature(w);
      if (mark !== last) save(w, mark);
    }
    function leave() {
      if (!page || closing) return;
      closing = true;
      if (releaseSlot) releaseSlot();
      var cmd = {action:'close', page:page};
      // Keepalive has a small shared quota. Never let an oversized history
      // suppress the close signal; regular autosaves carry the full history.
      try {
        var w = q('.tl-wrap');
        if (attached && !pending && !projectOp && !restorePending && !framePending && !historyPending && !drag &&
            w && w.dataset.taskId && signature(w) !== last) cmd.snapshot = snapshot(w);
        var body = JSON.stringify(cmd);
        if (new Blob([body]).size < 56000 && navigator.sendBeacon('/editor/page', body)) return;
      } catch (e) {}
      delete cmd.snapshot;
      fetch('/editor/page',{method:'POST',body:JSON.stringify(cmd),keepalive:true}).catch(()=>{});
    }
    if (window.addEventListener) {
      window.addEventListener('pagehide', leave);
      window.addEventListener('pageshow', function (event) { if (event.persisted && closing) location.reload(); });
      document.addEventListener('visibilitychange', function () { pulse = next = 0; tick(); });
      setInterval(tick, 300);
    }
    return {clean:clean, mounted:mounted, discard:discard, pending:()=>pending, show:showRecovery};
  })();
"""