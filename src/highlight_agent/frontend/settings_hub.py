"""Settings index for the NLE closure. The three Gradio panels own all form state.

Include HUB_JS beside popToggle. In the gear handler, before assigning settingsOrigin,
return if settingsHub.open(gear, e.detail === 0); in bindKeys' popup branch return
if settingsHub.key(e, popup). Append HUB_CSS before applying with_ui_scale.
"""

HUB_JS = r"""
  const settingsHub = (() => {
    const pages = [
      ['general', '通用', [
        ['#assess_mode', 'scan', '右键切片评估', '本地与云端评估模型', '单片 视觉 服务商 API 密钥'],
        ['#undo_limit_row', 'undo', '撤销记录', '每轨撤销步数', '历史 编辑'],
        ['#accel_row', 'chip', '加速设备', '自动、GPU 或 CPU', '显卡 硬件 重新检测'],
        ['.detail-keyboard .label-wrap', 'keyboard', '快捷键', '项目、时间轴与播放', '键盘 按键 快捷键设置 打开项目 导入视频 保存 撤销 重做 全选 删除 空格 倍速 逐秒 逐帧 步进 图钉'],
        ['#editor_update', 'update', '检测更新', '从 GitHub 获取新版本', '升级 版本 软件 后台 重启 main'],
        ['#wemm_lora_select', 'lora', 'WeMM LoRA', '选择、替换或卸载', '本地模型 适配器 文件 权重 safetensors'],
        ['#weight_model', 'download', '本地模型', '下载与状态检查', '安装 权重 WeMM ViCLIP CPUBone-Nano'],
        ['#model_system_proxy', 'network', '系统代理', '模型下载代理', '网络']
      ]],
      ['prep', '预处理', [
        ['#scene_th, #smart_th, #max_clip_d', 'cut', '切分与片长', '切分参数、每段最长时长', '场景 画面变化 敏感度 镜头 关键帧 切片'],
        ['#merge_enabled', 'merge', '合并相邻切片', '合并模型、目标切片数与相似度', '最短 阈值 ViCLIP CPUBone-Nano'],
        ['.quality-filters .label-wrap', 'filter', '质量筛选', '黑屏、静止、模糊、晃动与去重', '重复 过滤 剔除']
      ]],
      ['route', '高级处理', [
        ['#advanced_mode, #local_model, #advanced_provider', 'layers', '处理方式', '本地小模型与云端服务商', '选片 API 密钥 WeMM 原版 扩展版 补片'],
        ['#advanced_overwrite_track', 'track', '轨道写入', '替换当前轨全部切片', '覆盖 编辑轨'],
        ['#auto_clips', 'limits', '选片上限', '片段数量与总时长', '自动 目标 数量上限 时长上限'],
        ['.quality-filters .label-wrap', 'speed', '性能', '批量生成', 'WeMM 本地']
      ]]
    ];
    const paths = {
      scan:'M8 3H4a1 1 0 0 0-1 1v4m13-5h4a1 1 0 0 1 1 1v4M3 16v4a1 1 0 0 0 1 1h4m8 0h4a1 1 0 0 0 1-1v-4M10 8l6 4-6 4z',
      undo:'M3 10l5-5m-5 5 5 5m-5-5h12a6 6 0 0 1 0 12h-4',
      keyboard:'M4 5h16a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2zM6 9h.1M10 9h.1M14 9h.1M18 9h.1M6 12h.1M10 12h.1M14 12h.1M18 12h.1M8 15h8',
      lora:'M12 3 2 8l10 5 10-5-10-5ZM2 12l10 5 10-5M2 16l10 5 10-5',
      chip:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
      update:'M20 8a9 9 0 1 0 1 6M20 3v6h-6M12 17V8m-4 4 4-4 4 4',
      download:'M12 3v12m-5-5 5 5 5-5M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4',
      network:'M2 12h20M12 2a10 10 0 1 0 0 20 10 10 0 1 0 0-20M12 2q-9 10 0 20 9-10 0-20',
      cut:'M8 8l13 13M8 16l4-4m4-4 5-5M9 6a3 3 0 1 1-6 0 3 3 0 1 1 6 0M9 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
      merge:'M5 21v-2c0-5 7-5 7-10V3m7 18v-2c0-5-7-5-7-10M7 8l5-5 5 5',
      filter:'M3 4h18l-7 9v6l-4 2v-8z',
      layers:'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
      track:'M3 4h7v6H3zm11 0h7v6h-7zM3 14h18v6H3z',
      limits:'M4 4v16M20 4v16M8 12h8m-5-3-3 3 3 3m2-6 3 3-3 3',
      speed:'M3 18a10 10 0 1 1 18 0H3zm9-4 5-6',
      search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6',
      back:'M20 12H4m7-7-7 7 7 7', next:'M9 6l6 6-6 6', close:'M6 6l12 12M6 18 18 6'
    };
    let home, search, body, lastItem, fromHome;
    function node(tag, cls, text) {
      const el = document.createElement(tag);
      if (cls) el.className = cls;
      if (text) el.textContent = text;
      if (tag === 'button') el.type = 'button';
      return el;
    }
    function icon(name) {
      const ns = 'http://www.w3.org/2000/svg';
      const svg = document.createElementNS(ns, 'svg'), path = document.createElementNS(ns, 'path');
      svg.setAttribute('viewBox', '0 0 24 24');
      svg.setAttribute('aria-hidden', 'true');
      path.setAttribute('d', paths[name]);
      svg.append(path);
      return svg;
    }
    function action(cls, name, label) {
      const button = node('button', cls);
      button.setAttribute('aria-label', label);
      button.title = label;
      button.append(icon(name));
      return button;
    }
    function dialog(card, name) {
      card.setAttribute('role', 'dialog');
      card.setAttribute('aria-modal', 'true');
      card.setAttribute('aria-label', name);
    }
    function build(root) {
      home = node('div', 'pop-wrap pop-hidden settings-panel');
      home.id = 'settings_hub';
      const card = node('div', 'modal-card'), head = node('div', 'modal-head');
      dialog(card, '设置');
      const title = node('div', 'panel-title settings-heading');
      title.append(node('h2', '', '设置'), node('span', 'settings-version', q('.settings-version', root)?.textContent));
      const field = node('label', 'hub-field');
      search = node('input');
      search.type = 'search';
      search.id = 'settings_search';
      search.autocomplete = 'off';
      search.placeholder = '搜索设置';
      search.setAttribute('aria-label', search.placeholder);
      search.setAttribute('aria-keyshortcuts', 'Control+k Meta+k');
      search.addEventListener('input', filter);
      const shortcut = typeof navigator !== 'undefined' && /Mac/.test(navigator.platform || '') ? '⌘ K' : 'Ctrl K';
      field.append(icon('search'), search, node('kbd', '', shortcut));
      head.append(title, field, action('pop-close', 'close', '关闭设置'));
      body = node('div', 'modal-body');
      card.append(head, body);
      home.append(card);
      root.append(home);
    }
    function index() {
      body.replaceChildren();
      for (const [page, heading, items] of pages) {
        const panel = q('#' + page + '_pop_wrap');
        if (!panel) continue;
        const section = node('section'), list = node('div', 'hub-list');
        section.append(node('h3', '', heading), list);
        for (const [selector, glyph, title, hint, keywords] of items) {
          // Only link to mounted groups. Never switch a route or read form data to build the index.
          const group = q(selector, panel);
          if (!group || (glyph === 'speed' && group.closest('[hidden], .hide'))) continue;
          const row = node('button', 'hub-row'), text = node('span', 'hub-copy');
          row.dataset.item = glyph;
          row.dataset.target = selector;
          row.dataset.index = [heading, title, hint, keywords].join(' ').toLowerCase();
          text.append(node('strong', '', title), node('small', '', hint));
          row.append(icon(glyph), text, icon('next'));
          row.addEventListener('click', () => visit(panel, row));
          list.append(row);
        }
        if (list.childElementCount) body.append(section);
      }
      const empty = node('p', 'hub-empty', '未找到匹配的设置');
      empty.setAttribute('role', 'status');
      body.append(empty);
      filter();
    }
    function filter() {
      const words = search.value.trim().toLowerCase().split(/\s+/);
      // Keep the search field stationary as the result list shrinks.
      const card = body.parentElement;
      if (!words[0]) card.style.removeProperty('--hub-top');
      else if (!home.classList.contains('pop-hidden') && !card.style.getPropertyValue('--hub-top')) {
        card.style.setProperty('--hub-top', card.getBoundingClientRect().top + 'px');
      }
      for (const row of qa('.hub-row', body)) row.hidden = !words.every(w => row.dataset.index.includes(w));
      for (const section of qa('section', body)) section.hidden = !q('.hub-row:not([hidden])', section);
      q('.hub-empty', body).hidden = !!q('section:not([hidden])', body);
      body.scrollTop = 0;
    }
    function visible(el) {
      return el.getClientRects().length && getComputedStyle(el).visibility === 'visible';
    }
    function visit(panel, row) {
      if (!home.contains(row) || home.classList.contains('pop-hidden') || !panel.isConnected) return;
      lastItem = row.dataset.item;
      fromHome = true;
      showPopup(home.id, false);
      popSet(panel.id, true, true);
      const target = qa(row.dataset.target, panel).find(visible);
      if (!target) return;
      // Some Gradio versions unmount collapsed content without setting aria-expanded.
      if (target.matches('.label-wrap[aria-expanded="false"]') ||
          (lastItem === 'keyboard' && !q('#shortcut_editor', panel))) target.click();
      // popSet resets scroll on the next frame. Position afterwards, inside the body only.
      window.requestAnimationFrame(() => {
        if (panel.classList.contains('pop-hidden') || !visible(target)) return;
        const scroller = target.closest('.modal-body');
        if (!scroller) return;
        scroller.scrollTop += target.getBoundingClientRect().top - scroller.getBoundingClientRect().top
          - parseFloat(getComputedStyle(scroller).paddingTop);
        if (target.tabIndex < 0) target.tabIndex = -1;
        target.classList.add('hub-target');
        target.addEventListener('blur', () => target.classList.remove('hub-target'), {once:true});
        target.focus({preventScroll:true});
      });
    }
    function overview(panel, find) {
      if (panel) showPopup(panel.id, false);
      index();
      popSet(home.id, true, false);
      search.focus({preventScroll:true});
      if (find) search.select();
      if (panel && !find && lastItem) window.requestAnimationFrame(() => {
        if (document.activeElement !== search || home.classList.contains('pop-hidden')) return;
        qa('.hub-row:not([hidden])', body).find(r => r.dataset.item === lastItem)?.focus();
      });
    }
    function open(gear, keyboard) {
      // The editor also runs without a mounted browser UI (headless event tests).
      if (typeof document === 'undefined' || !document.createElementNS) return false;
      const root = q('#nle-tab');
      if (!root) return false;
      if (editorDialog || projectOp || restorePending || q('.pop-wrap:not(.pop-hidden), dialog[open]')) return true;
      if (!home?.isConnected) build(root);
      for (const card of qa('.detail-card:not(:has(.detail-card))', root)) {
        if (q('.detail-symbol', card)) continue;
        const name = Object.keys(paths).find(k => card.classList.contains('detail-' + k));
        if (!name) continue;
        const symbol = icon(name);
        symbol.classList.add('detail-symbol');
        card.append(symbol);
      }
      for (const [page, heading] of pages) {
        const title = q('#' + page + '_pop_wrap .settings-heading');
        if (!title || q('.hub-back', title)) continue;
        const panel = title.closest('.pop-wrap');
        dialog(title.closest('.modal-card'), '设置 · ' + heading);
        const back = action('hub-back', 'back', '返回设置概览');
        back.addEventListener('click', () => overview(panel, false));
        title.prepend(back);
      }
      lastItem = null;
      search.value = '';
      settingsOrigin = gear;
      fromHome = gear.id === 'assess_cfg_btn';
      if (fromHome) overview(null, true);
      else popToggle(gear.id.replace('_cfg_btn', '_pop_wrap'), keyboard);
      return true;
    }
    function key(e, popup) {
      if (!home || !settingsOrigin || !popup.classList.contains('settings-panel') || e.isComposing || e.defaultPrevented) return false;
      const onHome = popup === home;
      if (e.key === 'Tab') {
        const controls = qa('button, input, select, textarea, a[href], summary, [tabindex]', popup)
          .filter(el => el.tabIndex >= 0 && !el.disabled && visible(el) && (el.type !== 'radio' || el.checked));
        const first = controls[0], last = controls.at(-1);
        if (popup.contains(e.target) && e.target !== (e.shiftKey ? first : last)) return false;
        (e.shiftKey ? last : first)?.focus();
      } else if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && (e.code === 'KeyK' || /^k$/i.test(e.key))) {
        if (!onHome) overview(popup, true);
        else { search.focus(); search.select(); }
      } else if (e.key === 'Escape') {
        if (onHome && search.value) { search.value = ''; filter(); search.focus(); }
        else if (!onHome && fromHome && !q('[role="combobox"][aria-expanded="true"], [aria-haspopup="listbox"][aria-expanded="true"]', popup)) {
          overview(popup, false);
        } else return false; // ESC on a gear shortcut, an open menu or the index belongs to the existing handler.
      } else if (onHome && !e.ctrlKey && !e.metaKey && !e.altKey && !e.shiftKey) {
        const rows = qa('.hub-row:not([hidden])', body);
        const pos = rows.indexOf(e.target);
        if (e.key === 'Enter' && e.target === search) rows[0]?.click();
        else if ((e.target === search || pos >= 0) && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) {
          const next = e.key === 'ArrowDown' ? pos + 1 : pos < 0 ? rows.length - 1 : pos - 1;
          (rows[next] || search).focus();
        } else return false;
      } else return false;
      e.preventDefault(); e.stopImmediatePropagation();
      return true;
    }
    return {open, key};
  })();
"""

HUB_CSS = r"""
/* One shell, with an intrinsic height on shorter detail pages. No transformed dropdown ancestor. */
#nle-tab .settings-panel.pop-wrap {
  --panel-width: 736px; --panel-padding: clamp(14px, 3vw, 30px); --settings-gap: 13px;
  --hub-edge: #363b43; --hub-subtle: #aab2bf; --hub-highlight: #ffc16a;
  --panel-field: #24282f; --input-radius: 8px;
}
#nle-tab .settings-panel.pop-wrap .modal-card:not(:has(.modal-card)) {
  box-sizing: border-box; position: fixed !important; inset: 0 !important; transform: none !important;
  margin: auto !important; padding: 0 !important; gap: 0 !important; min-width: 0 !important;
  width: min(var(--panel-width), 100vw - 24px) !important; height: fit-content !important;
  max-height: min(920px, 100dvh - 28px) !important; overflow: visible !important;
  background: #191c21 !important; color: var(--panel-text); border: 1px solid #40454f !important;
  border-radius: 17px !important; box-shadow: 0 20px 65px #0009 !important;
}
#nle-tab .settings-panel.pop-wrap .modal-head {
  padding: 18px var(--panel-padding) 10px !important; border: none !important;
  border-radius: 17px 17px 0 0; background: transparent !important;
}
#nle-tab .settings-panel .modal-head .settings-heading { align-items: center; gap: 12px; }
#nle-tab .settings-panel .modal-head .panel-title h2 {
  font-size: 24px !important; font-weight: 650 !important; line-height: 34px !important;
}
#nle-tab .settings-panel .modal-head :is(.hub-back, .pop-close) {
  display: grid !important; place-items: center; cursor: pointer; padding: 0 !important;
  color: var(--hub-subtle); width: 34px; height: 34px; flex: none; border: 0; border-radius: 8px; background: none;
}
#nle-tab .settings-panel .modal-head :is(.hub-back, .pop-close):hover { color: white; background: #30353e !important; }
#nle-tab .settings-panel .hub-back svg, #nle-tab #settings_hub svg {
  flex: none; width: 20px; height: 20px; fill: none; stroke: currentColor;
  stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; pointer-events: none;
}
#nle-tab .settings-panel .settings-nav { border-color: var(--hub-edge); gap: 28px; }
#nle-tab .settings-panel .settings-nav button { font-size: 15px; height: 42px; }
#nle-tab .settings-panel.pop-wrap .modal-card .modal-body:not(:has(.modal-body)) {
  padding: 18px var(--panel-padding) 24px !important; border-radius: 0 0 17px 17px;
}
/* Detail pages use the same list surfaces, typography and icon rail as the index.
   Gradio sometimes emits an extra wrapper with the same class; paint the inner one only. */
#nle-tab .settings-panel .modal-body .detail-card:has(.detail-card) { display: contents !important; }
#nle-tab .settings-panel:is(#general_pop_wrap,#prep_pop_wrap,#route_pop_wrap) .modal-body .detail-card:not(:has(.detail-card)) {
  --panel-field: #1a1e24; --panel-line: #414854; --panel-gap: 12px; --layout-gap: 12px;
  position: relative; box-sizing: border-box !important; flex: none !important; width: 100%; min-width: 0 !important;
  padding: 16px 19px 16px 50px !important; border: 0 !important; border-radius: 13px !important;
  margin: 0 !important; gap: var(--panel-gap) !important; background: #24282f !important;
  overflow: visible !important; box-shadow: none !important;
}
#nle-tab .settings-panel .detail-card > .detail-symbol {
  position: absolute; left: 17px; top: 18px; width: 20px; height: 20px;
  color: #bdc6d1; fill: none; stroke: currentColor; stroke-width: 1.65; stroke-linecap: round;
  stroke-linejoin: round; pointer-events: none;
}
#nle-tab .settings-panel .detail-card:focus-within > .detail-symbol { color: var(--hub-highlight); }
#nle-tab .settings-panel .detail-card :is(.detail-heading h3,#assess_heading strong,#weight_title b,#merge_enabled label span,#advanced_mode legend,.label-wrap span) {
  font: 600 15px/23px system-ui, 'PingFang SC', 'Microsoft YaHei UI', sans-serif !important;
  color: #f0f2f5 !important; margin: 0 !important; padding: 0 !important;
}
#nle-tab .settings-panel .detail-card .detail-heading { min-height: 0; }
#nle-tab .settings-panel .detail-card #weight_title { margin: 0 !important; padding: 0 !important; border: 0 !important; }
#nle-tab .settings-panel .detail-card :is(.modal-desc p,.block-info,.info) { color: var(--hub-subtle) !important; }
#nle-tab .settings-panel .modal-body .detail-card .settings-choice .wrap label {
  background: #1b1f25 !important; border: 1px solid #424852 !important; justify-content: center;
}
#nle-tab .settings-panel .modal-body .detail-card .settings-choice .wrap label:has(input:checked) {
  color: #ffd590 !important; background: #3e3425 !important; border-color: #bf9144 !important;
}
#nle-tab .settings-panel .modal-body .detail-card .settings-choice .wrap label:hover { border-color: #aa8a54 !important; }
#nle-tab .settings-panel .modal-body .detail-card label:has(input[type="checkbox"]) {
  display: flex !important; flex-flow: row-reverse nowrap !important; align-items: center !important;
  justify-content: space-between !important; min-height: 27px; width: 100%; padding: 0 !important;
}
#nle-tab .settings-panel:is(#general_pop_wrap,#prep_pop_wrap,#route_pop_wrap) .detail-card label input[type="checkbox"] {
  --dot: #ebeff5; flex: none; cursor: pointer; min-width: 34px !important; width: 34px !important;
  height: 20px !important; border: 0 !important; border-radius: 12px !important; box-shadow: none !important;
  background: radial-gradient(circle at 10px 50%, var(--dot) 6px, transparent 7px), #545e6c !important;
  transition: filter .14s;
}
#nle-tab .settings-panel:is(#general_pop_wrap,#prep_pop_wrap,#route_pop_wrap) .detail-card label input[type="checkbox"]:checked {
  background: radial-gradient(circle at calc(100% - 10px) 50%, #281c09 6px, transparent 7px), var(--studio-gold, #f6b34a) !important;
}
#nle-tab .settings-panel .modal-body .detail-card label:hover input[type="checkbox"]:enabled { filter: brightness(1.16); }
#nle-tab .settings-panel .detail-card label input[type="checkbox"]:disabled { cursor: not-allowed; opacity: .55; }
#nle-tab .settings-panel .detail-card label input[type="checkbox"]:focus-visible { outline: 2px solid var(--hub-highlight) !important; outline-offset: 3px; }
#nle-tab .settings-panel .detail-card :is(#accel_row,#model_system_proxy,#merge_encoder,#advanced_overwrite_track) {
  border-top: 1px solid #3a414a !important; padding-top: 12px !important;
}
#nle-tab .settings-panel .detail-card:is(.quality-filters,.detail-keyboard) > .label-wrap {
  padding: 0 !important; min-height: 24px; background: transparent !important;
}
#nle-tab .settings-panel .detail-card:is(.quality-filters,.detail-keyboard) .label-wrap[aria-expanded=true] { padding-bottom: 10px !important; border-bottom: 1px solid #3a414a; }
#nle-tab .settings-panel .detail-card:is(.quality-filters,.detail-keyboard) .label-wrap:hover span { color: var(--hub-highlight) !important; }
#nle-tab .settings-panel .detail-card .settings-pair:has(.target-option) {
  display: flex; flex-flow: column nowrap !important; align-items: stretch !important; gap: 0 !important;
}
#nle-tab .settings-panel .modal-body .detail-card .target-option {
  position: relative; box-sizing: border-box; flex: none !important; width: 100%; min-width: 0 !important;
  background: transparent !important; border: 0 !important; border-radius: 0 !important; padding: 12px 0 0 !important;
  border-top: 1px solid #3a414a !important;
}
#nle-tab .settings-panel .modal-body .detail-card .target-option + .target-option { margin-top: 12px !important; }
#nle-tab .settings-panel .detail-card .target-option :is(#auto_clips,#auto_duration) {
  position: absolute !important; top: 12px; right: 0; z-index: 2; width: max-content !important;
}
#nle-tab .settings-panel .detail-card .target-option .tab-like-container { margin-right: 105px !important; }
#nle-tab .settings-panel .target-option:has(input[type=checkbox]:checked) .settings-slider :is(.tab-like-container, .slider_input_container) { display: none !important; }
#nle-tab .settings-panel .target-option:has(input[type=checkbox]:checked) .settings-slider { min-height: 27px; justify-content: center; }
#nle-tab .settings-panel .detail-card .target-option:has(input[type=checkbox]:checked) .settings-slider::after { content: none; }
#nle-tab .settings-panel .detail-card .hub-target:focus { outline: none !important; }
#nle-tab .settings-panel .detail-card:has(.hub-target:focus) { box-shadow: inset 3px 0 var(--hub-highlight) !important; }
#nle-tab .settings-panel .detail-card .hub-target:focus-visible { outline: 1px solid #b78a49 !important; outline-offset: 2px; }
@media (max-width: 540px) {
  #nle-tab .settings-panel:is(#general_pop_wrap,#prep_pop_wrap,#route_pop_wrap) .modal-body .detail-card:not(:has(.detail-card)) { padding: 13px !important; }
  #nle-tab .settings-panel .detail-card > .detail-symbol { display: none; }
  #nle-tab .settings-panel .detail-card .target-option .tab-like-container { margin-right: 0 !important; }
  #nle-tab .settings-panel .detail-card .target-option:not(:has(input[type=checkbox]:checked)) .settings-slider { margin-top: 32px !important; }
}
#nle-tab .settings-panel .modal-body .hub-target:focus {
  outline: 2px solid var(--hub-highlight) !important; outline-offset: 3px !important; border-radius: 5px;
}
#nle-tab #settings_hub .modal-head { gap: 14px !important; }
#nle-tab #settings_hub .modal-card {
  margin-top: var(--hub-top, auto) !important;
  max-height: min(920px, 100dvh - 28px, 100dvh - var(--hub-top, 0px) - 14px) !important;
}
#nle-tab #settings_hub .hub-field {
  display: flex; align-items: center; gap: 9px; min-width: 0; width: min(46%, 268px);
  box-sizing: border-box; height: 38px; padding: 0 11px; border: 1px solid #424853;
  background: #14171b; border-radius: 9px; color: var(--hub-subtle); cursor: text;
}
#nle-tab #settings_hub .hub-field:focus-within { border-color: #c5944b; }
#nle-tab #settings_hub .hub-field svg { width: 17px; height: 17px; }
#nle-tab #settings_hub #settings_search {
  flex: 1 1 0; min-width: 0; width: 100%; margin: 0; padding: 0 !important; height: 100%;
  background: transparent !important; color: var(--panel-text); font-size: 14px;
  border: 0 !important; outline: none !important; box-shadow: none !important;
}
#nle-tab #settings_hub #settings_search::placeholder { color: var(--hub-subtle); opacity: 1; }
#nle-tab #settings_hub kbd { color: var(--hub-subtle); font: inherit; font-size: 12px; white-space: nowrap; }
#nle-tab #settings_hub .hub-field:has(input:not(:placeholder-shown)) kbd { display: none; }
#nle-tab #settings_hub .modal-card .modal-body { gap: 20px !important; padding-top: 10px !important; }
#nle-tab #settings_hub [hidden] { display: none !important; }
#nle-tab #settings_hub h3 {
  margin: 0 0 8px 4px; padding: 0; font-size: 15px; line-height: 22px; font-weight: 600; color: #d5dae3;
}
#nle-tab #settings_hub .hub-list { border-radius: 13px; background: #24282f; overflow: hidden; }
#nle-tab #settings_hub .hub-row {
  position: relative; display: grid; grid-template-columns: auto minmax(0, 1fr) auto; gap: 15px;
  align-items: center; text-align: left; box-sizing: border-box; width: 100%; min-height: 54px;
  padding: 8px 18px; margin: 0; cursor: pointer; background: transparent; color: #c5cbd5;
  border: none; border-radius: 0; box-shadow: none; font: inherit;
}
#nle-tab #settings_hub .hub-row:not([hidden]) ~ .hub-row::before {
  content: ''; position: absolute; inset: 0 18px auto; border-top: 1px solid #383d46;
}
#nle-tab #settings_hub .hub-row svg:last-child { width: 16px; height: 16px; color: #99a3b2; }
#nle-tab #settings_hub .hub-row:is(:hover, :focus-visible) { background: #30353d; }
#nle-tab #settings_hub .hub-row:is(:hover, :focus-visible) svg { color: var(--hub-highlight); }
#nle-tab #settings_hub .hub-row:focus-visible { outline: 2px solid var(--panel-accent) !important; outline-offset: -3px !important; }
#nle-tab #settings_hub .hub-copy { display: grid; gap: 2px; }
#nle-tab #settings_hub .hub-copy strong { font-size: 15px; line-height: 21px; font-weight: 550; color: var(--panel-text); }
#nle-tab #settings_hub .hub-copy small, #nle-tab #settings_hub .hub-empty {
  font-size: 13px; line-height: 18px; color: var(--hub-subtle);
}
#nle-tab #settings_hub .hub-empty { text-align: center; padding: 30px 0; }
@media (max-height: 820px) and (min-width: 580px) {
  #nle-tab #settings_hub .hub-copy { grid-template-columns: minmax(132px, 30%) 1fr; align-items: baseline; }
  #nle-tab #settings_hub .hub-row { min-height: 44px; padding-block: 8px; }
  #nle-tab #settings_hub .modal-card .modal-body { gap: 14px !important; }
}
@media (max-width: 540px) {
  #nle-tab #settings_hub .modal-head { flex-wrap: wrap !important; gap: 8px !important; }
  #nle-tab #settings_hub .hub-field { order: 1; width: 100%; }
  #nle-tab #settings_hub .hub-row { gap: 10px; padding-inline: 12px; }
  #nle-tab .settings-panel .settings-nav { gap: 15px; }
}
@media (max-height: 640px) {
  #nle-tab .settings-panel.pop-wrap { --settings-gap: 10px; }
  #nle-tab .settings-panel.pop-wrap .modal-head { padding-block: 10px 4px !important; }
  #nle-tab .settings-panel.pop-wrap .modal-card .modal-body:not(:has(.modal-body)) { padding-block: 12px !important; }
}
"""
