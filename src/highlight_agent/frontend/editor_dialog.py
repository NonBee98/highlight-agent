"""Shared confirmation and error dialog, mounted outside Gradio's replaceable panels."""

EDITOR_DIALOG_JS = r"""
  var editorDialog = null;
  function showEditorDialog({title, detail, message, accept, origin}, done) {
    if (editorDialog) { if (done) done(false); return; }
    var previous = origin || document.activeElement;
    var el = document.createElement('dialog');
    el.id = 'editor_dialog';
    el.setAttribute('aria-labelledby', 'editor_title');
    el.setAttribute('aria-describedby', detail ? 'editor_detail editor_message' : 'editor_message');
    el.innerHTML = `<h2 id="editor_title"></h2><p id="editor_detail"></p><p id="editor_message"></p>
      <div class="editor-actions"><button type="button" id="editor_cancel">取消</button>
      <button type="button" id="editor_accept"></button></div>`;
    q('#editor_title', el).textContent = title;
    q('#editor_detail', el).hidden = !detail;
    q('#editor_detail', el).textContent = detail || '';
    q('#editor_message', el).textContent = message;
    var yes = q('#editor_accept', el), no = q('#editor_cancel', el);
    yes.textContent = accept || '知道了';
    no.hidden = !done;
    function finish(ok) {
      // close 事件可能比下一次打开更晚，旧按钮也不能再提交。
      if (editorDialog !== el) return;
      var accepted = ok && el.open;
      editorDialog = null;
      if (el.open) el.close();
      el.remove();
      if (previous && previous.isConnected) previous.focus({preventScroll:true});
      if (done) done(accepted);
    }
    yes.onclick = () => finish(true);
    no.onclick = () => finish(false);
    el.addEventListener('cancel', function (e) { e.preventDefault(); finish(false); });
    el.addEventListener('close', () => finish(false));
    el.addEventListener('click', function (e) {
      if (e.target !== el) return;
      var r = el.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX >= r.right || e.clientY < r.top || e.clientY >= r.bottom) finish(false);
    });
    editorDialog = el;
    document.body.appendChild(el);
    el.showModal();
    (done ? no : yes).focus({preventScroll:true});
  }
"""

EDITOR_DIALOG_CSS = """
#editor_dialog {
  position: fixed; inset: 0; margin: auto; box-sizing: border-box;
  width: min(430px, 100vw - 32px); max-height: calc(100dvh - 24px); overflow: auto;
  padding: 24px; border: 1px solid #414954; border-radius: 12px; box-shadow: 0 20px 68px #0009;
  color-scheme: dark; color: #e9edf2; background: #1b1e23;
  font: 14px/1.6 'Segoe UI','Microsoft YaHei UI',sans-serif; overflow-wrap: anywhere;
}
#editor_dialog::backdrop { background: #05080baa; }
#editor_dialog [hidden] { display: none !important; }
#editor_title { margin: 0; font-size: 19px; font-weight: 600; }
#editor_detail { margin: 14px 0 0; padding: 10px 12px; border-radius: 6px;
  background: #111419; color: #ffd390; font-variant-numeric: tabular-nums; white-space: pre-wrap; }
#editor_message { margin: 12px 0 0; color: #cdd4df; white-space: pre-line; }
#editor_dialog .editor-actions { display: flex; justify-content: flex-end; gap: 10px; margin-top: 22px; }
#editor_dialog button { height: 36px; padding: 0 18px; cursor: pointer; border: 1px solid #414852;
  border-radius: 6px; font: inherit; font-weight: 600; color: #e5e9ef; background: #23272d; }
#editor_dialog button:hover { border-color: #778392; background: #303740; }
#editor_dialog button:focus-visible { outline: 2px solid #eab35b; outline-offset: 3px; }
#editor_dialog #editor_accept { background: #f6b34a; color: #221806; border-color: transparent; }
#editor_dialog #editor_accept:hover { background: #ffc267; }
"""
