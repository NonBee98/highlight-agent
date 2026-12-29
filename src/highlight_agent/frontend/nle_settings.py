"""通用、预处理与高级处理共用的弹窗、导航和表单样式。"""

SETTINGS_JS = r"""
  // 切换服务商、切页或关闭设置时丢弃未确认的输入；不读值，也不触发 submit。
  window.NLE.clearKey = function (id) {
    var field = q('#' + id + ' input[type="password"]');
    if (!field) return;
    field.value = '';
    field.dispatchEvent(new Event('input', {bubbles:true}));
  };
  // 只记住此浏览器手动选择的模型标识。读设置不写回，也不触发安装。
  window.NLE.modelChoice = function (choice) {
    var key = 'highlight-agent.weight-model.v1', choices = ['mobile', 'viclip', 'wemm'];
    if (window.top !== window || !['localhost','127.0.0.1','[::1]'].includes(window.location?.hostname)) return null;
    try {
      if (arguments.length) {
        if (choices.includes(choice)) window.localStorage.setItem(key, choice);
      } else {
        var saved = window.localStorage.getItem(key);
        if (choices.includes(saved)) return saved;
      }
    } catch (_) {}  // 禁用本地存储时仍能正常检查和选择模型。
    return null;
  };

  function showPopup(id, show) {
    // Safari 点击按钮未必先转移焦点。先让当前数字框自然失焦，再隐藏面板。
    var field = document.activeElement;
    if (!show && settingsOrigin && field?.closest?.('.pop-wrap')?.id === id &&
        field.matches('input[type="number"], input[inputmode="decimal"], input[inputmode="numeric"], #undo_limit input'))
      field.blur();
    if (!show && id === 'general_pop_wrap') {
      shortcuts.cancel();
      window.NLE.clearKey('assess_api_key');
    }
    if (!show && id === 'route_pop_wrap') window.NLE.clearKey('advanced_api_key');
    // Gradio 的内外层 Group 可能同名，两层必须同步显隐。
    document.querySelectorAll('#' + CSS.escape(id)).forEach(function (el) {
      el.classList.toggle('pop-hidden', !show);
    });
  }
  function popSet(id, show, keyboard) {
    showPopup(id, show);
    if (!settingsOrigin) return;
    if (!show) {
      if (keyboard) settingsOrigin?.focus({preventScroll:true});
      settingsOrigin = null;
      return;
    }
    if (id === 'general_pop_wrap') {
      // Only a newly arriving failure may scroll the open panel, not an old receipt.
      shownWeightError = q('#weight_note .weight-error');
      q('#weight_refresh')?.click();
    }
    if (keyboard) q('#' + id + ' .settings-nav [aria-pressed="true"]')?.focus({preventScroll:true});
    else if (settingsOrigin && document.activeElement === settingsOrigin) settingsOrigin.blur();
    function resetTop() {
      qa('#' + id + ':not(.pop-hidden) .modal-body').forEach(function (body) { body.scrollTop = 0; });
    }
    resetTop();
    window.requestAnimationFrame?.(resetTop);
  }
  function popToggle(id, keyboard) {
    var els = document.querySelectorAll('#' + CSS.escape(id));
    if (!els.length) return;
    popSet(id, els[0].classList.contains('pop-hidden'), keyboard);
  }

  document.addEventListener('click', function (e) {
    var gear = e.target.closest &&
      (e.target.closest('#route_cfg_btn')
       || e.target.closest('#prep_cfg_btn')
       || e.target.closest('#assess_cfg_btn'));
    if (gear) {
      if (!gear.disabled) {
        if (settingsHub.open(gear, e.detail === 0)) return;
        settingsOrigin = gear;
        // 保留总入口的历史 ID，右键切片评估使用通用面板中的同一份设置。
        popToggle(gear.id === 'assess_cfg_btn'
                  ? 'general_pop_wrap' : gear.id.replace('_cfg_btn', '_pop_wrap'), e.detail === 0);
      }
      return;
    }
    var tab = e.target.closest && e.target.closest('button[data-settings]');
    if (settingsOrigin && tab && tab.closest('.settings-nav')) {
      var from = tab.closest('.pop-wrap'), to = tab.dataset.settings + '_pop_wrap';
      if (!from || from.id === to || !qa('#' + CSS.escape(to)).length) return;
      showPopup(from.id, false);
      popSet(to, true, e.detail === 0);
      return;
    }
    var closeBtn = e.target.closest && e.target.closest('.pop-close');
    if (closeBtn) {
      var wc = closeBtn.closest('.pop-wrap');
      if (wc && wc.id) popSet(wc.id, false, e.detail === 0);
      return;
    }
    var wrap = e.target.closest && e.target.closest('.pop-wrap');
    if (wrap && !wrap.classList.contains('pop-hidden')
        && !(e.target.closest && e.target.closest('.modal-card'))) {
      if (wrap.id) popSet(wrap.id, false);   // 点遮罩 = 点外部
    }
  });

  // Gradio 给同一组的 radio 分配了不同的 name。为设置单选组补方向键；
  // 交给原生 click 触发既有 input 保存和显隐逻辑，不直接写 checked。
  function stepSettingRadio(e, popup) {
    var t = e.target;
    if (!t || t.tagName !== 'INPUT' || t.type !== 'radio' || e.defaultPrevented ||
        e.isComposing || e.ctrlKey || e.altKey || e.metaKey || e.shiftKey) return;
    var key = e.key || e.code;
    var step = key === 'ArrowRight' || key === 'ArrowDown' ? 1 :
               key === 'ArrowLeft' || key === 'ArrowUp' ? -1 : 0;
    if (!step) return;
    var group = t.closest('#assess_mode, #merge_encoder, #advanced_mode, #wemm_selection');
    if (!group || !popup.contains(group)) return;
    var options = qa('input[type="radio"]', group).filter(function (input) {
      return !input.disabled && !input.closest('[aria-disabled="true"], [hidden], [inert]') &&
             input.getClientRects().length && (!input.checkVisibility || input.checkVisibility({visibilityProperty: true}));
    });
    var i = options.indexOf(t);
    if (i < 0) return;
    e.preventDefault(); e.stopImmediatePropagation();
    if (options.length < 2) return;
    var next = options[(i + step + options.length) % options.length];
    next.focus();
    next.click();
  }
"""

SETTINGS_CSS = r"""
/* 两个处理入口和参数面板共用控件，不覆盖轨道、片段表或确认框。 */
#nle-tab :is(.settings-panel, #prep_row, #route_row) {
  --panel-text: #edf0f4; --panel-muted: #aeb5c0; --panel-accent: #f5a623;
  --panel-field: #23272e; --panel-line: #3d434d; --field-height: 38px;
  --input-background-fill: var(--panel-field); --input-text-color: var(--panel-text);
  --input-border-color: var(--panel-line); --input-radius: 6px;
  --block-info-text-color: var(--panel-muted); --block-label-text-color: var(--panel-text);
  --block-background-fill: transparent; --block-padding: 0; --block-border-width: 0;
  --block-shadow: none; --input-shadow: none; --input-shadow-focus: none;
  color-scheme: dark;
}
#main_row .side-box .md :is(p, strong) {
  color: #e8ebef !important; font-size: 14px !important; font-weight: 600;
  line-height: 22px; margin: 0;
}
#main_row .side-box :is(.block, .form, .gr-group, .prose) {
  border: 0 !important; padding: 0 !important; background: transparent !important;
  min-width: 0 !important; box-shadow: none !important;
}
/* Group 的 styler 单独绘制间隙底色；只清理面板内层，不覆盖控件的选中态。 */
#main_row .side-box .styler,
#nle-tab .settings-panel .modal-body .gr-group > .styler {
  background: transparent !important;
}
#main_row :is(#prep_row, #route_row), #route_pop_wrap .model-row {
  flex-wrap: nowrap !important; align-items: flex-end !important; gap: 8px !important;
  padding: 0 !important; margin: 0 !important; min-width: 0 !important;
  border: 0 !important; background: transparent !important; overflow: visible !important;
}
#main_row :is(#prep_row, #route_row) > .form, #route_pop_wrap .model-row > .form {
  flex: 1 1 0 !important; min-width: 0 !important;
}
#main_row :is(#prep_cfg_btn, #route_cfg_btn) {
  box-sizing: border-box; display: flex !important; align-items: center; justify-content: center;
  flex: 0 0 38px !important; width: 38px !important; min-width: 38px !important;
  margin: 0 !important; padding: 0 !important; font-size: 0 !important; gap: 0 !important;
}
/* Button 的 elem_id 在按钮本身；不要覆盖折叠标题、滑杆复位或隐藏组件的 display。 */
#nle-tab .settings-panel .modal-body :is(#model_refresh, #accel_refresh, #weight_install, #weight_refresh, #weight_cancel, #ai_runtime_install) {
  box-sizing: border-box; padding: 0 10px !important; gap: 6px !important;
  font-size: 14px !important; font-weight: 500; line-height: 22px !important;
  white-space: nowrap;
}
#main_row :is(#prep_cfg_btn, #route_cfg_btn),
#nle-tab .settings-panel .modal-body :is(#model_refresh, #accel_refresh, #weight_install, #weight_refresh, #weight_cancel, #ai_runtime_install) {
  height: var(--field-height) !important; min-height: var(--field-height) !important;
  border-radius: var(--input-radius) !important; box-shadow: none !important;
}
#main_row :is(#prep_cfg_btn, #route_cfg_btn),
#nle-tab .settings-panel .modal-body :is(#model_refresh, #accel_refresh, #weight_refresh, #weight_cancel, #ai_runtime_install) {
  border: 1px solid var(--panel-line) !important;
  background: #292e35 !important; color: var(--panel-text) !important;
}
#main_row :is(#prep_cfg_btn, #route_cfg_btn):not(:disabled):hover,
#nle-tab .settings-panel .modal-body :is(#model_refresh, #accel_refresh, #weight_refresh, #weight_cancel, #ai_runtime_install):not(:disabled):hover {
  border-color: var(--panel-accent) !important; background: #353638 !important;
}
#main_row :is(#prep_cfg_btn, #route_cfg_btn) img,
#nle-tab .settings-panel :where(.pop-close, #model_refresh) img {
  width: 18px !important; height: 18px !important; margin: 0 !important;
  filter: brightness(0) invert(.91) !important; flex: none;
}
#route_pop_wrap #model_refresh {
  flex: 0 0 78px !important; min-width: 78px !important; align-self: flex-end !important;
}
/* Gradio 将 combobox 嵌在多层 wrap 内。只让最外层承担边线和焦点。 */
#nle-tab :is(.settings-panel, #prep_row, #route_row) .wrap:has([role="combobox"]) {
  display: flex; align-items: center; flex-wrap: nowrap !important; box-sizing: border-box;
  width: 100%; min-width: 0 !important; min-height: var(--field-height) !important;
  height: var(--field-height) !important; padding: 0 10px !important;
  background: var(--panel-field) !important; color: var(--panel-text) !important;
  border: 1px solid var(--panel-line) !important; border-radius: var(--input-radius) !important;
  box-shadow: none !important;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) .wrap:has([role="combobox"]):hover {
  border-color: #626c7a !important;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) .wrap:has([role="combobox"]):focus-within {
  border-color: var(--panel-accent) !important;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) :is(.wrap-inner, .secondary-wrap, .border-none, [role="combobox"]) {
  box-sizing: border-box; min-width: 0 !important; width: 100% !important;
  border: none !important; padding: 0 !important; background: transparent !important;
  box-shadow: none !important;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) input[role="combobox"] {
  font-size: 14px !important; line-height: 22px !important; color: var(--panel-text) !important;
  white-space: nowrap !important; text-overflow: ellipsis;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) :is(ul.options, [role="listbox"]) {
  background: #20242b !important; border: 1px solid #454c56 !important;
  border-radius: 7px !important; padding: 4px !important;
  box-shadow: 0 8px 24px #0007 !important;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"] + [role="option"] {
  margin-top: 6px !important;
}
#nle-tab :is(.settings-panel, #prep_row, #route_row) button:focus-visible,
#nle-tab .settings-panel input:is([type="checkbox"], [type="range"]):focus-visible {
  outline: 2px solid #ffbc51 !important; outline-offset: 2px;
}

/* 仅处理设置面板。Group 的内外两层可能有同一个 id 和 class，
   遮罩只铺一次；标题在滚动区外，内容超高时只滚动正文。 */
#nle-tab .settings-panel.pop-wrap {
  --panel-padding: 18px; --settings-gap: 8px; --panel-gap: var(--settings-gap); --layout-gap: var(--panel-gap);
  border-radius: 0 !important; overflow: visible !important;
}
#nle-tab .settings-panel .settings-panel { background: transparent !important; }
/* device_ui.CSS 在编辑器样式之后加载，通用页也使用可缩放的面板间距。 */
#nle-tab .settings-panel .modal-body { --panel-gap: var(--settings-gap) !important; }
#nle-tab .settings-panel :is(.modal-head:has(.modal-head), .modal-body:has(.modal-body)) {
  display: contents !important;
}
#nle-tab .settings-panel .modal-head {
  display: flex; flex-flow: row nowrap !important; align-items: center !important;
  box-sizing: border-box; flex: none !important; min-width: 0 !important;
  justify-content: space-between !important; gap: 10px !important;
  margin: 0 !important; padding: 8px 12px 8px var(--panel-padding) !important;
  border-bottom: 1px solid #373c44; border-radius: 12px 12px 0 0; background: #20242a;
}
#nle-tab .settings-panel :is(.panel-title, .modal-desc, .prose, .md) {
  padding: 0 !important; margin: 0 !important; white-space: normal;
  color: var(--panel-text); background: transparent !important;
}
#nle-tab .settings-panel .panel-title { flex: 1 1 0 !important; min-width: 0 !important; }
#nle-tab .settings-panel .settings-heading {
  display: flex; align-items: baseline; gap: 10px; min-width: 0; white-space: nowrap;
}
#nle-tab .settings-panel .settings-version {
  min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  color: #adb6c3; font-size: 13px; line-height: 18px; font-weight: 400; font-variant-numeric: tabular-nums;
  cursor: text; -webkit-user-select: all; user-select: all;
}
#nle-tab .settings-panel .panel-title h2 {
  font-size: 19px !important; line-height: 28px !important; font-weight: 600 !important;
  margin: 0 !important; padding: 0 !important; color: #f4f5f7 !important;
}
#nle-tab .settings-panel .pop-close {
  flex: 0 0 34px !important; min-width: 34px !important; height: 34px !important;
  min-height: 34px !important; padding: 0 !important; margin: 0 !important; gap: 0 !important;
  font-size: 0 !important; background: transparent !important; box-shadow: none !important;
  border-radius: 6px !important; border: none !important;
}
#nle-tab .settings-panel .pop-close img { width: 13px !important; height: 13px !important; opacity: .82; }
#nle-tab .settings-panel .pop-close:hover { background: #343942 !important; }
#nle-tab .settings-panel .modal-card .modal-body:not(:has(.modal-body)) {
  --block-label-background-fill: transparent !important;
  --block-title-background-fill: transparent !important;
  box-sizing: border-box; width: 100% !important; min-width: 0 !important; min-height: 0 !important;
  display: flex !important; flex: 1 1 auto !important; flex-flow: column nowrap !important;
  align-items: stretch !important; justify-content: flex-start !important; gap: var(--panel-gap) !important;
  margin: 0 !important; padding: 10px var(--panel-padding) 14px !important;
  overflow: hidden auto !important; overflow-anchor: none; scroll-padding-block: 16px; scroll-behavior: auto;
  overscroll-behavior: contain; scrollbar-width: thin; scrollbar-color: #4c5360 transparent;
}
#nle-tab .settings-panel .modal-body:not(:has(.modal-body)) > * {
  margin: 0 !important; flex: none !important; min-width: 0 !important;
}
/* 日志信箱保留在 DOM 中；不让绝对定位的输入框撑宽设置页。 */
#nle-tab .settings-panel .modal-body #weight_notice.tl-hidden {
  inset-inline-start: 0 !important; width: 1px !important; max-width: 1px !important;
  overflow: hidden !important;
}
/* Gradio 用表单间隙露出的底色做分隔条；这里留真实空白，不叠底或边线。 */
#nle-tab .settings-panel .modal-body :is(.form, .gr-form, .gr-group, .block, .gr-accordion) {
  min-width: 0 !important; border: 0 !important; padding: 0 !important; margin: 0 !important;
  background: transparent !important; box-shadow: none !important; overflow: visible !important;
}
#nle-tab .settings-panel .modal-body :is(.settings-stack, .form, .gr-form, .gr-group) {
  gap: var(--panel-gap) !important; flex-flow: column nowrap !important;
}
#nle-tab .settings-panel .modal-body :is(.settings-stack, .form, .gr-form) > * {
  flex: none !important; min-width: 0 !important; max-width: 100% !important;
}
#nle-tab .settings-panel .settings-pair { gap: 8px 20px !important; flex-wrap: wrap !important; }
/* Row 的直接子项是两列而非滑杆。按行底对齐，说明换行时不截字。 */
#nle-tab .settings-panel .settings-pair:has(#min_clip_d):has(#max_clip_d) {
  align-items: flex-end !important;
}
/* 相邻输入有时共用 Gradio 的 form；宽屏并排，窄屏按内容宽度换行。 */
#nle-tab .settings-panel .modal-body .cloud-pair,
#nle-tab .settings-panel .modal-body .cloud-pair :is(.form, .gr-form) {
  flex-flow: row wrap !important; align-items: flex-end !important; gap: 8px 14px !important;
}
#nle-tab .settings-panel .cloud-pair :is(#advanced_provider, #assess_provider) {
  flex: 1 1 190px !important;
}
#nle-tab .settings-panel .cloud-pair :is(#advanced_api_key, #assess_api_key) {
  flex: 1.2 1 254px !important;
}
#nle-tab .settings-panel .cloud-pair input[type="password"]::placeholder { color: #c4cbd6; opacity: 1; }
#nle-tab .settings-panel .cloud-pair:not(:has(input)) { display: none !important; }
#nle-tab .settings-panel .modal-body .modal-desc :is(code, code *) {
  color: #ffe1a7 !important; background: #303640 !important; overflow-wrap: anywhere;
  padding: 1px 4px; border-radius: 4px; font-size: .95em;
}
#nle-tab .settings-panel .modal-desc p {
  font-size: 14px !important; line-height: 22px !important; margin: 0 !important;
  color: var(--panel-muted) !important; text-wrap: pretty;
}
#nle-tab .settings-panel .modal-desc strong {
  color: #ffbf57 !important; font-size: 15px; font-weight: 600; margin-right: 8px;
}
#nle-tab .settings-panel .modal-body .merge-heading:not(:has(.merge-heading)) {
  border-top: 1px solid #373c44 !important; padding-top: 16px !important;
}
#nle-tab .settings-panel .modal-body :is(label, legend, .label, .block span) {
  color: var(--panel-text); font-size: 14px; line-height: 21px;
}
#nle-tab .settings-panel .modal-body :is(label, label.has-info, legend, .label):not(:has(input[type="radio"])) {
  background: transparent !important;
}
#nle-tab .settings-panel .modal-body :is(.info, .info *, .block-info, .block-info *) {
  color: var(--panel-muted) !important; font-size: 13px !important; line-height: 19px !important;
  font-weight: 400 !important; margin: 0 !important;
}
#nle-tab .settings-panel .modal-body .quality-filters:not(:has(.quality-filters)) {
  border-top: 1px solid #373c44 !important; border-radius: 0 !important;
  background: transparent !important; padding: 10px 0 0 !important;
}
#nle-tab .settings-panel .quality-filters > .label-wrap {
  padding: 6px 0 !important; background: transparent !important;
}
#nle-tab .settings-panel .quality-filters > .label-wrap span {
  font-size: 15px !important; color: #e7ebf1 !important; font-weight: 600;
}
#nle-tab .settings-panel .quality-filters > .label-wrap:hover span { color: #ffbf57 !important; }
#nle-tab .settings-panel .quality-filters .form { row-gap: 8px !important; }
#nle-tab .settings-panel .quality-filters .form .settings-slider { margin-bottom: 8px !important; }
/* 原生 radio 与复选框统一实心选中；整块 label 响应鼠标，仍能用方向键切换。 */
#nle-tab .settings-panel .modal-body input:is([type="radio"], [type="checkbox"]) {
  appearance: none !important; -webkit-appearance: none !important; box-sizing: border-box;
  flex: 0 0 14px; width: 14px !important; height: 14px !important; min-width: 14px !important;
  margin: 0 !important; padding: 0 !important; cursor: pointer; box-shadow: none !important;
  border: 1.5px solid #929ba9 !important; border-radius: 50% !important;
  background: transparent !important;
}
#nle-tab .settings-panel .modal-body input:is([type="radio"], [type="checkbox"]):checked {
  background: var(--panel-accent) !important; border-color: var(--panel-accent) !important;
}
#nle-tab .settings-panel .modal-body label:has(input[type="checkbox"]) {
  width: 100%; box-sizing: border-box; min-height: 28px; gap: 7px !important;
  cursor: pointer; font-weight: 500;
}
#nle-tab .settings-panel .modal-body label:hover input[type="checkbox"]:enabled {
  border-color: var(--panel-accent) !important;
}
#nle-tab .settings-panel .settings-choice .wrap {
  display: grid !important; grid-auto-rows: 1fr;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 164px), 1fr));
  gap: 6px !important; width: 100%; padding: 0 !important;
}
#nle-tab .settings-panel .settings-choice .wrap label,
#nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"] {
  display: flex !important; align-items: center; justify-content: flex-start;
  width: 100%; min-width: 0; min-height: 36px !important; padding: 6px 10px !important; gap: 7px !important;
  font-size: 14px !important; line-height: 22px !important; color: var(--panel-text) !important;
  white-space: normal; overflow-wrap: anywhere;
  cursor: pointer; box-sizing: border-box; margin: 0 !important;
  border: 1px solid var(--panel-line) !important; border-radius: 7px !important;
  background: var(--panel-field) !important; box-shadow: none !important;
}
#nle-tab .settings-panel .settings-choice .wrap label span,
#nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"] span {
  color: inherit !important; font: inherit !important;
}
#nle-tab .settings-panel .settings-choice .wrap label:hover,
#nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"]:is(:hover, .active, .highlighted) {
  border-color: #697483 !important; background: #343b44 !important;
}
#nle-tab .settings-panel .settings-choice .wrap label:has(input:checked),
#nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"]:is(.selected, [aria-selected="true"]) {
  background: #372e21 !important; border-color: #bc8737 !important;
  color: #ffca72 !important; font-weight: 600 !important;
}
#nle-tab .settings-panel .settings-choice .wrap label:has(input:focus-visible),
#nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"]:focus-visible {
  outline: 2px solid #ffbc51 !important; outline-offset: 2px;
}
/* 密码框和独立数字框保持原生输入，只有滑杆附带的数字框采用紧凑尺寸。 */
#nle-tab .settings-panel .modal-body :is(textarea, input[type="password"], input[type="number"]):not(.settings-slider *) {
  box-sizing: border-box; min-width: 0 !important; padding: 6px 10px !important;
  min-height: var(--field-height) !important; line-height: 22px !important;
  font-size: 14px !important; color: var(--panel-text) !important;
  border-radius: var(--input-radius) !important; box-shadow: none !important;
  background: var(--panel-field) !important; border: 1px solid var(--panel-line) !important;
}
#nle-tab .settings-panel .modal-body :is(textarea, input[type="password"], input[type="number"]):not(.settings-slider *):hover:not(:focus) {
  border-color: #626c7a !important;
}
#nle-tab .settings-panel .modal-body :is(textarea, input[type="password"], input[type="number"]):not(.settings-slider *):focus {
  border-color: var(--panel-accent) !important;
}
/* Gradio 的 24px 外壳默认会截断数字框和复位按钮，三者使用同一边框盒高度。 */
#nle-tab .settings-panel .modal-body .settings-slider .tab-like-container {
  display: flex !important; flex: none !important; align-items: center !important;
  flex-wrap: nowrap !important; gap: 4px !important; overflow: visible !important;
  box-sizing: border-box !important; height: 28px !important; min-height: 28px !important;
  max-height: none !important; width: max-content !important; padding: 0 !important;
  background: transparent !important; border: none !important; box-shadow: none !important;
}
#nle-tab .settings-panel .modal-body .settings-slider .tab-like-container input[type="number"],
#nle-tab .settings-panel .modal-body .settings-slider .tab-like-container button {
  box-sizing: border-box !important; min-height: 28px !important; height: 28px !important;
  max-height: 28px !important; flex: none !important; margin: 0 !important;
  padding: 0 4px !important; font-size: 14px !important; line-height: 26px !important;
  text-align: center !important; font-variant-numeric: tabular-nums;
  border: 1px solid var(--panel-line) !important; border-radius: 5px !important;
  background: var(--panel-field) !important; color: var(--panel-text) !important;
  box-shadow: none !important;
}
#nle-tab .settings-panel .modal-body .settings-slider .tab-like-container input[type="number"] {
  width: 64px !important; min-width: 64px !important; max-width: 64px !important;
  appearance: textfield !important; -moz-appearance: textfield !important;
}
#nle-tab .settings-panel .modal-body .settings-slider input[type="number"]::-webkit-inner-spin-button,
#nle-tab .settings-panel .modal-body .settings-slider input[type="number"]::-webkit-outer-spin-button {
  -webkit-appearance: none !important; margin: 0 !important;
}
#nle-tab .settings-panel .modal-body .settings-slider .tab-like-container button {
  width: 28px !important; min-width: 28px !important; padding: 0 !important;
  display: inline-flex !important; align-items: center; justify-content: center;
  color: #c1c8d4 !important;
}
#nle-tab .settings-panel .modal-body .settings-slider .tab-like-container :is(input[type="number"]:focus, button:hover) {
  border-color: var(--panel-accent) !important; color: #ffcb74 !important;
}
#nle-tab .settings-panel .settings-slider input[type="range"] {
  appearance: none !important; -webkit-appearance: none !important;
  flex: 1 1 auto; min-width: 0; padding: 0 !important; cursor: pointer;
  height: 20px !important; border: 0 !important; box-shadow: none !important;
  background: transparent !important; accent-color: var(--panel-accent);
}
#nle-tab .settings-panel input[type="range"]::-webkit-slider-runnable-track {
  height: 4px !important; border-radius: 2px !important; background: #4c5460 !important;
}
#nle-tab .settings-panel input[type="range"]::-webkit-slider-thumb {
  -webkit-appearance: none !important; border: 0 !important; border-radius: 50% !important;
  width: 14px !important; height: 14px !important; margin-top: -5px !important;
  background: var(--panel-accent) !important; box-shadow: none !important;
}
#nle-tab .settings-panel input[type="range"]::-moz-range-track {
  height: 4px; border-radius: 2px; background: #4c5460;
}
#nle-tab .settings-panel input[type="range"]::-moz-range-thumb {
  width: 14px; height: 14px; border: none; border-radius: 50%; background: var(--panel-accent);
}
@media (max-width: 520px), (max-height: 600px) {
  #nle-tab .settings-panel.pop-wrap { --settings-gap: 7px; --panel-padding: 12px; }
  #nle-tab .settings-panel .modal-head { padding-block: 7px !important; }
  #nle-tab .settings-panel .modal-card .modal-body:not(:has(.modal-body)) { padding-block: 8px !important; }
  #nle-tab .settings-panel .settings-choice .wrap label,
  #nle-tab :is(.settings-panel, #prep_row, #route_row) [role="option"] { padding-inline: 8px !important; gap: 6px !important; }
}
"""

SETTINGS_NAV_CSS = r"""
/* 设置共用导航和尺寸，表单各自只挂载一次。 */
#nle-tab .settings-nav-wrap {
  flex: none !important; min-width: 0 !important; margin: 0 !important; padding: 0 !important;
  background: transparent !important; overflow: visible !important;
}
#nle-tab .settings-nav { display: flex; align-items: center; padding-inline: var(--panel-padding); gap: clamp(8px, 3vw, 28px);
  overflow: auto hidden; scrollbar-width: thin; border-bottom: 1px solid #343942; }
#nle-tab .settings-nav button { cursor: pointer; background: transparent; color: var(--panel-muted);
  flex: none; white-space: nowrap; line-height: 22px;
  font-size: 14px; font-weight: 500; height: 44px; padding: 0 2px; border: none; border-bottom: 2px solid transparent; }
#nle-tab .settings-panel .settings-nav button:focus-visible { outline-offset: -3px !important; }
#nle-tab .settings-nav button:hover { color: white; }
#nle-tab .settings-nav [aria-pressed=true] { color: #ffc56b; border-bottom-color: var(--panel-accent); }
#nle-tab #general_pop_wrap #undo_limit_row {
  flex: none !important; align-items: flex-start !important; min-height: max-content;
  overflow: visible !important; gap: 8px !important;
}
#nle-tab #general_pop_wrap #undo_limit { overflow: visible !important; }
#nle-tab #general_pop_wrap #undo_limit label { margin-block: 0 !important; line-height: 1.5 !important; }
#nle-tab #general_pop_wrap #undo_limit input { border-radius: 6px !important; font-variant-numeric: tabular-nums; }
#nle-tab .settings-panel .target-option .form { gap: 8px !important; }
#nle-tab .settings-panel .target-option { padding: 12px 14px; border: 1px solid #343a43; border-radius: 8px; }
#nle-tab .settings-panel .target-option:has(input[type=checkbox]:checked) { border-color: #806233; background: #29251f; }
#nle-tab .target-option:has(input[type=checkbox]:checked) .settings-slider :is(.tab-like-container, .slider_input_container) { visibility: hidden; }
#nle-tab .target-option:has(input[type=checkbox]:checked) .settings-slider::after {
  content: '由模型决定'; position: absolute; bottom: 1px; left: 0; font-size: 13px; color: #f9c475;
}
"""

WEIGHT_PANEL_CSS = r"""
#nle-tab #general_pop_wrap #weight_title {
  border-top: 1px solid var(--panel-line) !important; padding-top: 12px !important;
}
#nle-tab #general_pop_wrap :is(#weight_title,#weight_status,#weight_note,#weight_location,#ai_runtime_note,#weight_progress) {
  font-size: 13px; color: var(--panel-muted); line-height: 1.55; overflow-wrap: anywhere;
}
#general_pop_wrap #weight_title b { color: var(--panel-text); font-size: 16px; }
#general_pop_wrap #weight_note:not(:has(.weight-message)):not(:has(.weight-error)),
#general_pop_wrap #weight_location:not(:has(#weight_manual)),
#general_pop_wrap:has(#weight_progress .weight-stage) #weight_status,
#general_pop_wrap:has(#weight_note .weight-message) #weight_status,
#general_pop_wrap:has(#weight_note .weight-error) #weight_status {
  display: none !important;
}
#general_pop_wrap #weight_note .weight-error { color: #ffb6a6; }
#general_pop_wrap :is(#weight_location,#weight_note) a {
  color: #8dccff; text-decoration: underline; text-underline-offset: 3px;
}
#general_pop_wrap #weight_location .weight-folder {
  padding: 8px 12px; background: #1a1e24; border-radius: 6px; color: var(--panel-muted);
}
#general_pop_wrap #weight_location b { font-weight: 500; }
#general_pop_wrap #weight_location code {
  font: 13px/1.5 ui-monospace, monospace; color: var(--panel-text); background: transparent;
  white-space: pre-wrap; overflow-wrap: anywhere; -webkit-user-select: all; user-select: all;
}
#general_pop_wrap #weight_location .weight-path { display: block; cursor: text; padding: 0; }
#general_pop_wrap #weight_location summary {
  cursor: pointer; color: var(--panel-text); display: list-item; list-style-position: inside;
  padding: 5px 0; line-height: 20px;
}
#general_pop_wrap #weight_location summary::marker { color: #ffbf57; }
#general_pop_wrap #weight_location summary:hover { color: #ffcb78; }
#general_pop_wrap #weight_manual .weight-steps { padding: 6px 0; }
#general_pop_wrap #weight_others > div { padding: 3px 0; }
#general_pop_wrap #weight_files li { padding: 2px 0; }
#general_pop_wrap #weight_manual strong { color: #ffcb78; }
#general_pop_wrap #weight_files ul {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 215px), 1fr)); gap: 2px 12px;
  max-height: min(25vh, 180px); overflow-y: auto; scrollbar-width: thin;
  padding: 4px 10px; margin: 0; list-style: none; border-radius: 6px; background: #1a1e24;
}
#general_pop_wrap #weight_progress:not(:has(.weight-stage)) { display: none; }
#general_pop_wrap .weight-stage {
  display: flex; justify-content: space-between; gap: 12px; overflow-wrap: anywhere;
}
#general_pop_wrap .weight-stage strong {
  flex: none; white-space: nowrap; color: #ffcb68; font-variant-numeric: tabular-nums;
}
#general_pop_wrap .weight-stage + progress {
  display: block; width: 100%; height: 10px; margin-top: 4px; accent-color: var(--panel-accent);
}
#general_pop_wrap #weight_actions { gap: 8px; flex-wrap: wrap !important; }
"""
