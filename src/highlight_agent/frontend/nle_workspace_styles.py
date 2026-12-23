"""工作区主题、响应式三栏、媒体控件和切片卡布局。"""

THEME_CSS = r"""
/* 主题色与 Gradio 组件覆盖 */
:root, .gradio-container {
  --color-accent: #f5a623 !important;
  --color-accent-soft: rgba(245,166,35,.15) !important;
  --primary-500: #f5a623 !important;
  --primary-600: #d4880e !important;
  --button-primary-background: #f5a623 !important;
  --button-primary-background-hover: #f7b545 !important;
  --button-primary-text-color: #1a1204 !important;
  --body-background-fill: #0f0f10 !important;
  --background-fill-primary: #17181a !important;
  --background-fill-secondary: #111113 !important;
  --block-background-fill: #17181a !important;
  --block-background-fill-dark: #17181a !important;
  --input-background-fill: #202226 !important;
  --input-background-fill-focus: #202226 !important;
  --block-label-background-fill: #17181a !important;
  --block-title-background-fill: #17181a !important;
  --body-text-color: #e8e8ea !important;
  --body-text-color-subdued: #8a8a90 !important;
  --block-label-text-color: #8a8a90 !important;
  --block-title-text-color: #e8e8ea !important;
  --block-info-text-color: #8a8a90 !important;
  --input-text-color: #e8e8ea !important;
  --border-color-primary: rgba(255,255,255,.08) !important;
  --border-color-accent: rgba(255,255,255,.08) !important;
  --button-secondary-background-fill: transparent !important;
  --button-secondary-background-fill-hover: #202226 !important;
  --button-secondary-text-color: #e8e8ea !important;
  --button-secondary-border-color: rgba(255,255,255,.15) !important;
}
.gradio-container { background: #0f0f10 !important; }
.gradio-container a { color: #f5a623 !important; }
.gradio-container h1, .gradio-container .prose h1,
.gradio-container .prose h2, .gradio-container .prose h3 {
  color: #e8e8ea !important; }
#nle-tab select, #nle-tab .dropdown input,
#nle-tab input[list], #nle-tab [role="combobox"] {
  background: #202226 !important; color: #e8e8ea !important;
  border-color: rgba(255,255,255,.08) !important; }
#nle-tab ul.options, #nle-tab [role="listbox"],
#nle-tab .options { background: #17181a !important;
  border-color: rgba(255,255,255,.08) !important; color: #e8e8ea !important; }
#nle-tab [role="option"]:hover, #nle-tab .options li:hover {
  background: #202226 !important; }
.nle-side .gr-accordion, .nle-side .label-wrap,
#nle-tab .gr-accordion, #nle-tab [class*="accordion"],
#nle-tab .file-holder, #nle-tab [data-testid="file"] {
  background: #17181a !important; border-color: rgba(255,255,255,.08) !important;
  color: #e8e8ea !important; }
.tl-head,
.tl-tracksel label { background: transparent; color: #8a8a90; }
.tl-vp { background: transparent; }
#nle_monitor { background: #000 !important; border: 1px solid rgba(255,255,255,.08);
               border-radius: 4px !important; overflow: hidden; }

/* 监视器空态 */
#nle_monitor:has(video:not([src])) svg,
#nle_monitor:not(:has(video)) svg,
#nle_monitor:has(video:not([src])) .placeholder,
#nle_monitor:not(:has(video)) .placeholder { display: none !important; }
#nle_monitor:has(video:not([src]))::before,
#nle_monitor:not(:has(video))::before {
  content: ''; position: absolute; left: 50%; top: 50%; z-index: 4;
  width: 40px; height: 40px; transform: translate(-50%, -96%);
  background: url("data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2024%2024'%20fill='none'%20stroke='%2355555c'%20stroke-width='1.5'%20stroke-linecap='round'%20stroke-linejoin='round'%3E%3Crect%20x='2'%20y='4'%20width='20'%20height='16'%20rx='2'/%3E%3Cpath%20d='M2%208h20'/%3E%3Cpath%20d='M7%204l3%204M12%204l3%204M17%204l3%204'/%3E%3C/svg%3E") center / contain no-repeat;
  pointer-events: none; }
#nle_monitor:has(video:not([src]))::after,
#nle_monitor:not(:has(video))::after {
  content: '暂无视频'; position: absolute; left: 0; right: 0;
  top: 50%; z-index: 4; transform: translateY(9px); text-align: center;
  color: #939ba7; font-size: 13px; pointer-events: none; }

/* 两个处理入口同级，成片与导出为次操作。 */
.btn-run button { background: #f5a623 !important;
                  border-color: #f5a623 !important; color: #1a1204 !important;
                  font-weight: 600 !important; border-radius: 6px !important; }
.btn-run button:hover { background: #f7b545 !important;
                        border-color: #f7b545 !important; }

/* elem_classes 打在 button 本身，选择器两种形态都要覆盖 */
button.btn-amber-ghost, .btn-amber-ghost button { background: transparent !important;
                     border: 1px solid rgba(245,166,35,.5) !important;
                     color: #f5a623 !important; border-radius: 6px !important;
                     opacity: 1 !important; }
button.btn-amber-ghost:hover, .btn-amber-ghost button:hover { background: rgba(245,166,35,.1) !important; }
button.btn-amber-ghost:disabled, .btn-amber-ghost button:disabled,
button.btn-amber-ghost.disabled, .btn-amber-ghost button.disabled { opacity: .45 !important;
                     border-color: rgba(255,255,255,.15) !important;
                     color: #8a8a90 !important;
                     background: transparent !important; }
.btn-confirm button { background: transparent !important;
                       border: 1px solid rgba(255,255,255,.15) !important;
                       color: #999 !important; border-radius: 6px !important; }
.btn-confirm button:hover { background: #202226 !important;
                            border-color: rgba(255,255,255,.3) !important;
                            color: #e8e8ea !important; }
.nle-side { background: #17181a; border-radius: 4px; padding: 6px; }
.nle-side > * { margin-top: 3px !important; margin-bottom: 3px !important; }
#nle-tab input:focus, #nle-tab textarea:focus,
#nle-tab [role="listbox"]:focus-within {
  border-color: #f5a623 !important; box-shadow: none !important; }

/* 滚动条 */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb { background: #ffffff22; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #ffffff44; }
::-webkit-scrollbar-track { background: transparent; }

/* 侧栏任务卡 */
.side-box { background: #1e2126 !important;
            border: 1px solid rgba(255,255,255,.08) !important;
            border-radius: 8px;
            padding: 12px !important; }

/* Gradio Group 的内外层可能同名，内层不重复绘制边框。 */
.side-box .side-box { background: transparent !important;
            border: none !important; padding: 0 !important; }
.side-box .md p { position: relative; padding-left: 10px; }
.side-box .md p::before { content: ''; position: absolute;
            left: 0; top: 0; bottom: 0; margin: auto 0;
            width: 4px; height: 16px; background: #f5a623;
            border-radius: 2px; }

/* 折叠 Markdown 标题之间的空白。 */
.side-box div.prose { padding: 0 !important; margin: 0 !important;
            display: flex; flex-direction: column; }
.side-box .md { display: flex; flex-direction: column; }
#clip_info, #trace_log, #vid_acc { background: #1e2126 !important;
            border: 1px solid rgba(255,255,255,.08) !important;
            border-radius: 8px !important;
            padding: 12px !important; }
#trace_log .label-wrap { position: relative; padding-left: 10px;
            margin-bottom: 10px; }
#trace_log .label-wrap::before { content: ''; position: absolute;
            left: 0; top: 0; bottom: 0; margin: auto 0;
            width: 4px; height: 16px; background: #f5a623;
            border-radius: 2px; }
#log_acc > .label-wrap { position: relative; padding-left: 10px; }
#log_acc > .label-wrap::before { content: ''; position: absolute;
            left: 0; top: 0; bottom: 0; margin: auto 0;
            width: 4px; height: 16px; background: #f5a623;
            border-radius: 2px; }
#vid_acc > .label-wrap { position: relative; padding-left: 10px; }
#vid_acc > .label-wrap::before { content: ''; position: absolute;
            left: 0; top: 0; bottom: 0; margin: auto 0;
            width: 4px; height: 16px; background: #f5a623;
            border-radius: 2px; }

/* 切片信息卡 */
#clip_info .html-container, #clip_info .prose, #clip_info .block,
#trace_log .form, #trace_log .gr-form, #trace_log .block {
            background: transparent !important; border: none !important;
            box-shadow: none !important; }
.ci-title { font-size: 13px; font-weight: 600; color: #e8e8e8;
            position: relative; padding-left: 10px; margin-bottom: 10px; }
.ci-title::before { content: ''; position: absolute;
            left: 0; top: 0; bottom: 0; margin: auto 0;
            width: 4px; height: 16px; background: #f5a623;
            border-radius: 2px; }
.side-box .gr-markdown { margin-bottom: 10px !important; }
.side-box .gr-markdown p { position: relative; padding-left: 10px; }
.side-box .gr-markdown p::before { content: ''; position: absolute;
            left: 0; top: 0; bottom: 0; margin: auto 0;
            width: 4px; height: 16px; background: #f5a623;
            border-radius: 2px; }
.side-box .form, .side-box .gr-form, .side-box .gr-group,
.side-box [class*="block"] { border: none !important;
            background: transparent !important; box-shadow: none !important; }
.side-box .btn-run, .side-box .btn-amber-ghost { margin-top: 10px !important;
            width: 100% !important; }
.side-box .btn-run button, .side-box .btn-amber-ghost button {
            height: 36px !important; font-size: 13px !important;
            font-weight: 600 !important; width: 100% !important; }
.nle-side:first-child > .side-box,
.nle-side:first-child > .btn-gray-ghost { margin-top: 3px !important;
            margin-bottom: 3px !important; }
.btn-gray-ghost button { background: transparent !important;
            border: 1px solid #555 !important; color: #c8c8cc !important;
            border-radius: 6px !important; height: 36px !important;
            font-size: 13px !important; font-weight: 600 !important;
            width: 100% !important; }
.btn-gray-ghost button:not(:disabled):hover {
            border-color: #f5a623 !important; color: #f5a623 !important;
            background: rgba(245,166,35,.06) !important; }
.btn-gray-ghost button:disabled, .btn-gray-ghost button.disabled {
            opacity: .45 !important; }
.nle-side:last-child > * { width: 100% !important; }
.nle-side:first-child [data-testid="file"] .file-holder,
.nle-side:first-child .file-holder { height: 96px !important;
            min-height: 96px !important; max-height: 96px !important; }
.nle-side:first-child .file-holder .wrap { padding: 8px !important; }
.nle-side:first-child .side-box { padding: 6px !important; }
.nle-side:first-child > * { margin-top: 3px !important; margin-bottom: 3px !important; }

/* 左栏末项保留完整的流内高度，滚到末尾时导出仍在它上方；宽屏空白留在按钮上方。 */
#main_row .nle-side:has(> #assess_cfg_btn) { scroll-padding-bottom: 54px; }
#main_row #assess_cfg_btn {
  position: sticky !important; bottom: 6px; z-index: 5;
  flex: 0 0 36px !important; margin-top: auto !important;
  width: 100% !important; min-height: 36px !important; box-sizing: border-box;
  padding: 0 10px !important; font-size: 13px !important; font-weight: 600;
  border: 1px solid #44484f !important; border-radius: 6px !important;
  box-shadow: 0 0 0 6px #17181a !important;
}
#assess_cfg_btn:not(.nle-running) { background: #26282c !important; color: #e8e8ea !important; }
#main_row #assess_cfg_btn:not(:disabled):is(:hover, :focus-visible) {
  border-color: #f5a623 !important; color: #f5a623 !important;
}
#assess_cfg_btn img { width: 16px !important; height: 16px !important; }
#assess_cfg_btn:not(.nle-running) img { filter: brightness(0) invert(.9) !important; }

/* 矮屏只收紧左栏，给渲染、导出及常驻设置留出空间。上传框前后保持同高。 */
@media (max-height: 890px) {
  #main_row .nle-side:has(> #assess_cfg_btn) { row-gap: 6px !important; }
  #main_row .nle-side:has(> #assess_cfg_btn) > :not(#assess_cfg_btn) { margin-block: 0 !important; }
  #main_row .nle-side:has(> #assess_cfg_btn) .side-box { padding: 6px !important; }
  #main_row #vid_acc #video_src {
    --upload-height: 100px;
    height: var(--upload-height) !important; min-height: var(--upload-height) !important;
    max-height: var(--upload-height) !important;
  }
  #main_row #vid_acc #video_src > * { max-height: var(--upload-height) !important; }
  /* 保留原生上传按钮和读屏文案，只显示一行居中的导入入口。 */
  #main_row #video_src button.upload-container:has([data-testid="upload-text"]) {
    position: relative; box-sizing: border-box; height: var(--upload-height) !important;
    min-height: 0 !important;
  }
  #main_row #video_src button.upload-container [data-testid="upload-text"] {
    position: absolute !important; width: 1px !important; height: 1px !important;
    min-height: 0 !important; overflow: hidden !important; clip-path: inset(50%);
  }
  #main_row #video_src button.upload-container:has([data-testid="upload-text"])::after {
    content: '点击或拖入视频' / ''; position: absolute; inset: 0;
    display: grid; place-items: center; pointer-events: none;
    white-space: nowrap; font-size: 12px; color: #c8c8cc;
  }
  /* 文件名只截短主干，保留扩展名、大小和操作区。 */
  #main_row #video_src .file-preview-holder {
    height: calc(var(--upload-height) - 28px) !important; overflow: hidden !important;
    display: flex; align-items: center;
  }
  #main_row #video_src :is(table.file-preview, tbody, tr.file) {
    display: block !important; box-sizing: border-box !important; width: 100% !important;
    margin: 0 !important; height: auto !important; padding: 0 !important;
  }
  #main_row #video_src tr.file {
    display: flex !important; align-items: center !important;
    justify-content: space-between !important; gap: 4px;
  }
  #main_row #video_src tr.file td {
    padding: 4px !important; min-width: 0 !important; width: auto !important;
    min-height: 0 !important; height: auto !important; white-space: nowrap !important;
    display: flex !important; align-items: center !important;
  }
  #main_row #video_src tr.file td.filename { flex: 1 !important; overflow: hidden !important; }
  #main_row #video_src tr.file td.download { flex: none !important; }
  #main_row #video_src .filename .stem { min-width: 0 !important; overflow: hidden; text-overflow: ellipsis; }
  #main_row #video_src .filename .ext { flex: none; }
  #main_row #video_src .filename span {
    white-space: nowrap !important; word-break: normal !important; max-height: 22px !important;
  }
  #main_row .nle-side:has(> #assess_cfg_btn) button.btn-gray-ghost:not(#assess_cfg_btn) {
    min-height: 34px !important; height: 34px !important; overflow: hidden !important;
  }
  #main_row #assess_cfg_btn { box-shadow: none !important; }
}
@media (max-height: 750px) {
  #main_row #vid_acc #video_src { --upload-height: 72px; }
}

/* 已上传文件 */
.nle-side tr.file, .nle-side table tr.file td,
.nle-side .file-preview tr { background: #202226 !important;
  color: #e8e8ea !important; border-color: rgba(255,255,255,.08) !important; }
.nle-side tr.file a, .nle-side tr.file td { color: #e8e8ea !important; }
.nle-side tr.file td:first-child, .nle-side tr.file a {
  white-space: nowrap !important; overflow: hidden !important;
  text-overflow: ellipsis !important; max-width: 150px !important;
  display: inline-block !important; }
.nle-side tr.file:hover { background: #2a2c31 !important; }
.nle-side:last-child { display: flex !important; flex-direction: column !important;
                       min-height: 0 !important; overflow: hidden !important;
                       gap: 22px !important; }
.nle-side:last-child > * { margin: 0 !important; min-height: 0 !important; }
#clip_info { flex: 5 1 0 !important; height: auto !important;
             max-height: none !important; min-height: 0 !important;
             overflow-y: auto !important; }
#log_acc { flex: 6 1 0 !important; min-height: 0 !important;
           display: flex !important; flex-direction: column !important;
           flex-wrap: nowrap !important; overflow: hidden !important; }
#log_acc > .label-wrap { flex: 0 0 auto !important; }
#log_acc > :not(.label-wrap) { flex: 1 1 0 !important; min-height: 0 !important;
           display: flex !important; flex-direction: column !important;
           flex-wrap: nowrap !important; overflow: hidden !important; }
#log_acc > :not(.label-wrap) > * { flex: 1 1 0 !important; min-height: 0 !important; }
#trace_log { flex: 1 1 0 !important; height: auto !important;
             max-height: none !important; min-height: 0 !important;
             display: flex !important; flex-direction: column !important;
             flex-wrap: nowrap !important; overflow: hidden !important; }
#trace_log > *, #trace_log .form, #trace_log .gr-form, #trace_log .block {
             flex: 1 1 0 !important; min-height: 0 !important;
             display: flex !important; flex-direction: column !important;
             flex-wrap: nowrap !important; overflow: hidden !important; }
#trace_log label { flex: 1 1 0 !important; min-height: 0 !important;
             display: flex !important; flex-direction: column !important; }
#trace_log .input-container { flex: 1 1 0 !important; min-height: 0 !important;
             height: auto !important; display: flex !important;
             flex-direction: column !important; }
#trace_log textarea { flex: 1 1 0 !important; height: auto !important;
             min-height: 0 !important; max-height: none !important;
             overflow-y: auto !important; }

/* 排版和控件对比度 */
.gradio-container, #nle-tab {
  font-family: Inter, "PingFang SC", "Microsoft YaHei", sans-serif;
}
.gradio-container h1, .gradio-container .prose h1 {
  font-size: 16px !important; font-weight: 600 !important;
  text-align: left !important; margin-left: 12px !important; }
.side-box .gr-markdown p { font-size: 13px; font-weight: 600;
                           color: #e8e8e8; margin: 0; }
.nle-side, .nle-side .gr-markdown { font-size: 12px; }
#nle-tab .file-holder, #nle-tab [data-testid="file"],
#nle-tab .file-preview, #nle-tab .upload-container,
#nle-tab .file-size, #nle-tab .file-name {
  background: #202226 !important; color: #e8e8e8 !important;
  border-color: rgba(255,255,255,.08) !important; }
.tl-tick, .tl-tick span, .nle-tc, .nle-tc2, .tl-status,
.tl-hover span, .edl-tbl, #clip_info { font-variant-numeric: tabular-nums; }
#nle-tab .label-wrap { font-size: 13px !important; font-weight: 600 !important;
                       color: #e8e8e8 !important; }
.side-box .gr-markdown p:not(:has(strong)) { font-size: 12px; font-weight: 400;
                                             color: #999; }
#nle-tab select:hover, #nle-tab .dropdown input:hover,
#nle-tab input[list]:hover, #nle-tab [role="combobox"]:hover {
  border-color: rgba(255,255,255,.2) !important; }

/* 隐藏 Gradio 组件生成态，进度由日志与时间轴统一显示。 */
#monitor_tl_box .generating, .tl-tracksel-box .generating,
.tl-tracksel-box.generating, .tl-panel.generating,
#tl_container .generating, #tl_container .generating *,
#monitor_tl_box .generating *, .tl-tracksel-box .generating * {
  box-shadow: none !important; animation: none !important; }
#video_src { height: 132px !important; min-height: 132px !important;
             max-height: 132px !important; }
#video_src > * { max-height: 132px !important; }

/* 片段卡按右栏实际可用宽度排版。只让卡片内部纵滚，不把日志挤出视口。 */
#clip_info { container: clip-card / inline-size; box-sizing: border-box;
  min-width: 0 !important; overflow-x: hidden !important; padding: 7px 9px !important; }
#clip_info :is(.html-container, .prose) { min-width: 0; padding: 0 !important;
  margin: 0 !important; white-space: normal; overflow: visible !important; }
#clip_info .ci-title { margin-bottom: 2px; line-height: 18px; }
#clip_info .ci-summary { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0 8px;
  margin-bottom: 3px; font-size: 11px; line-height: 16px; color: #b3bbc6; overflow-wrap: anywhere; }
#clip_info .ci-summary span { color: inherit; word-break: normal !important;
  white-space: normal !important; overflow-wrap: anywhere; }
#clip_info table.ci-tbl { display: table; table-layout: auto; width: 100%; margin: 0 !important;
  border: 0; border-collapse: collapse; border-spacing: 0; font-size: 12px; line-height: 16px; }
#clip_info .ci-tbl :is(tr, th, td) { border: none !important; background: transparent !important; }
#clip_info .ci-tbl :is(th, td) { padding: 1px 0 !important; text-align: left; vertical-align: middle;
  font-size: 12px; line-height: 16px; color: #bac2ce; font-weight: 400; }
#clip_info .ci-tbl th:not([colspan]) { width: 1%; padding-right: 5px !important;
  white-space: nowrap; word-break: normal; }
#clip_info .ci-tbl td + th { padding-left: 8px !important; }
#clip_info .ci-tbl td:not([colspan]) { width: 49%; }
#clip_info .ci-tbl .ci-group th { padding: 3px 0 !important;
  border-top: 1px solid #343943 !important; color: #e3e7ed; font-weight: 600; }
#clip_info .ci-assess-scores { font-variant-numeric: tabular-nums; }
#clip_info .ci-assess-total { margin-left: 8px; font-weight: 600; color: #f5a623 !important;
  white-space: nowrap !important; word-break: normal !important; }
#clip_info .ci-in { display: block; box-sizing: border-box; margin: 0; min-width: 0;
  width: 100%; background: #171a1f !important; color: #eef1f5 !important;
  border: 1px solid #414853 !important; border-radius: 4px !important;
  font-family: inherit; font-size: 12px; font-weight: 400; color-scheme: dark; }
#clip_info select.ci-in { height: 22px; line-height: normal; padding: 0 2px;
  appearance: auto; cursor: pointer; white-space: nowrap; }
#clip_info .ci-in:hover { border-color: #737f90 !important; }
#clip_info .ci-in:focus { border-color: #f5a623 !important; outline: none;
  box-shadow: 0 0 0 1px #f5a62345 !important; }
#clip_info .ci-in:disabled { opacity: .55; cursor: not-allowed; }
#clip_info .ci-desc { display: grid; grid-template-columns: auto minmax(0, 1fr);
  gap: 8px; align-items: start; margin-top: 4px; }
#clip_info .ci-desc-label { font-size: 12px; line-height: 22px; color: #bac2ce !important; }
#clip_info textarea.ci-in { height: 61px; min-height: 44px; max-height: 120px;
  resize: vertical; padding: 4px 6px; line-height: 17px; overflow-y: auto; }

/* 窄栏每行一对键值，复用同一张表与原生控件；长描述多留两行。 */
@container clip-card (max-width: 300px) {
  #clip_info table.ci-tbl, #clip_info .ci-tbl tbody { display: block; }
  #clip_info .ci-tbl tr { display: grid; grid-template-columns: 66px minmax(0, 1fr);
    align-items: center; }
  #clip_info .ci-tbl :is(td, th):not([colspan]) { min-width: 0; width: auto; }
  #clip_info .ci-tbl td + th { padding-left: 0 !important; }
  #clip_info .ci-tbl [colspan='4'] { grid-column: 1 / -1; }
  #clip_info .ci-desc { grid-template-columns: minmax(0, 1fr); gap: 0; }
  #clip_info textarea.ci-in { min-height: 72px; }
}
"""

WORKSPACE_CSS = r"""
/* 只标记真实运行的按钮，交叉禁用的按钮保持静止。 */
#main_row button.nle-running {
  position: relative; overflow: hidden; isolation: isolate;
  opacity: 1 !important; cursor: progress !important;
  background: #f5b547 !important; color: #201606 !important;
  border-color: #f4be65 !important; box-shadow: inset 0 -2px 0 #966210;
}
#main_row button.nle-running::after {
  content: ''; pointer-events: none; position: absolute; inset: 0 auto 0 0;
  width: 42%; transform: translateX(-110%);
  background: linear-gradient(110deg, transparent, rgba(255,255,255,.32), transparent);
  animation: nle-sheen 1.85s ease-in-out infinite;
}
#main_row button.nle-running img {
  transform-origin: 50% 75%; animation: nle-clap 1.35s ease-in-out infinite;
}
#main_row .side-box button.btn-run.nle-running img {
  animation-name: nle-play;
}
@keyframes nle-sheen { 75%,100% { transform: translateX(260%); } }
@keyframes nle-clap {
  0%,45%,100% { transform: rotate(0); }
  18% { transform: translateY(-2px) rotate(-13deg); }
  31% { transform: rotate(6deg); }
}
@keyframes nle-play {
  0%,100% { transform: translateX(-2px); }
  50% { transform: translateX(2px) scale(1.1); }
}
@media (prefers-reduced-motion: reduce) {
  #main_row button.nle-running img, #main_row button.nle-running::after,
  #trace_log.breathing, .tl-prog-fill { animation: none !important; }
  #main_row button.nle-running::after { display: none; }
}

/* 编辑工作区：固定侧栏比例，宽屏增量留给画面与时间轴。 */
#nle-tab {
  --studio-surface: #191c20; --studio-field: #23272d; --studio-edge: #333941;
  --studio-text: #e5e9ef; --studio-dim: #a2abba; --studio-gold: #f6b34a;
  font-family: 'Segoe UI', 'Microsoft YaHei UI', 'Noto Sans CJK SC', sans-serif;
}
.main.fillable.app { padding-block: 0 !important; }
#nle-tab #main_row { height: calc(100dvh - 24px); gap: 10px !important; }
#main_row .nle-side {
  background: transparent; padding: 0; gap: 10px !important; box-sizing: border-box;
  flex: 0 0 clamp(216px, 20vw, 336px) !important;
}
#main_row .nle-side:last-child { flex-basis: clamp(250px, 25vw, 400px) !important; }
#main_row .nle-center { flex: 1 1 0 !important; min-width: 400px !important; gap: 10px !important; }
#main_row :is(#tl_container, #monitor_tl_box) { min-width: 0 !important; padding: 5px !important; }
#main_row :is(.side-box, #clip_info, #log_acc, #vid_acc, #tl_container, #monitor_tl_box) {
  background: var(--studio-surface) !important; border: 1px solid var(--studio-edge) !important;
  border-radius: 8px !important; box-shadow: none !important; box-sizing: border-box;
}
#main_row .nle-side > :is(.side-box, #vid_acc, #log_acc, #clip_info) { padding: 12px !important; }
#nle-tab #main_row .nle-side > .side-box > .side-box { border: 0 !important; background: transparent !important; padding: 0 !important; }
#main_row :is(#monitor_tl_box, #tl_container) > :is(#monitor_tl_box, #tl_container) { border: 0 !important; padding: 0 !important; }
#main_row .nle-side:has(> #assess_cfg_btn) {
  display: grid !important; grid-template-columns: minmax(0,1fr);
  grid-template-rows: auto auto auto minmax(0,1fr) auto auto auto; gap: 10px !important;
}
#main_row .nle-side > :is(.side-box, #vid_acc, #log_acc, #clip_info, #output_row) { margin: 0 !important; }
#main_row :is(.side-box .md p, .ci-title, #vid_acc > .label-wrap, #log_acc > .label-wrap) {
  padding-left: 0 !important; font-size: 14px !important; font-weight: 600 !important;
  letter-spacing: .02em; color: var(--studio-text) !important; line-height: 22px !important;
}
#main_row :is(.side-box .md p, .ci-title, #vid_acc > .label-wrap, #log_acc > .label-wrap)::before { display: none; }
#main_row :is(#prep_row, #route_row) { margin-top: 7px !important; }
#main_row .side-box button.btn-run, #main_row :is(#render_btn, #export_btn, #download_track, #assess_cfg_btn) {
  box-sizing: border-box; width: 100% !important; height: 36px !important; min-height: 36px !important;
  min-width: 0 !important; display: inline-flex; align-items: center; justify-content: center; gap: 7px;
  padding: 0 6px !important; font: 600 13px/1.3 'Segoe UI', 'Microsoft YaHei UI', sans-serif !important;
  white-space: nowrap !important; border: 1px solid #414852 !important; border-radius: 6px !important;
  box-shadow: none !important; transition: background-color .14s, border-color .14s, color .14s;
}
#main_row :is(#render_btn, #export_btn, #download_track, #assess_cfg_btn):not(.nle-running) {
  color: var(--studio-text) !important; background: var(--studio-field) !important;
}
#main_row .side-box button.btn-run:not(.nle-running):not(:disabled) {
  color: #241907 !important; background: var(--studio-gold) !important; border-color: #ffc56d !important;
}
#main_row .side-box button.btn-run:not(.nle-running):not(:disabled):hover { background: #ffc568 !important; cursor: pointer; }
#main_row .side-box button.btn-run:focus-visible { outline: 2px solid #ffcb78 !important; outline-offset: 2px; }
#main_row :is(#render_btn, #export_btn, #download_track, #assess_cfg_btn):not(:disabled):hover {
  background: #303740 !important; border-color: #76808d !important; cursor: pointer;
}
#main_row :is(#render_btn, #export_btn, #download_track, #assess_cfg_btn, .btn-run):disabled:not(.nle-running) {
  background: #1a1c20 !important; color: #828b97 !important; border-color: #2c3037 !important;
  opacity: 1 !important; cursor: not-allowed;
}
#main_row :is(#render_btn, #export_btn, #download_track, .btn-run) :is(img, svg) { width: 16px !important; height: 16px !important; }
#main_row :is(#render_btn, #export_btn):not(.nle-running) img { filter: brightness(0) invert(.88) !important; }
#main_row .side-box button.btn-run img { filter: brightness(0) !important; }
#main_row .side-box button.btn-run:disabled:not(.nle-running) img { filter: brightness(0) invert(.55) !important; }
#main_row :is(#render_btn, #export_btn):disabled img { opacity: .6; }
#main_row #output_row { display: grid !important; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 8px !important; }
#main_row #output_row .download-slot { min-width: 0 !important; padding: 0 !important; border: 0 !important; background: transparent !important; }
#main_row #output_row .html-container { width: 100% !important; padding: 0 !important; margin: 0 !important; }
#main_row .nle-side:has(> #assess_cfg_btn) button:is(#export_btn,#render_btn,#download_track) {
  height: 36px !important; min-height: 36px !important; margin: 0 !important;
}
#main_row .nle-side > #render_btn { grid-row: 5; }
#main_row .nle-side > #output_row { grid-row: 6; }
#main_row .nle-side > #assess_cfg_btn { grid-row: 7; }
#main_row .nle-side > #assess_cfg_btn { margin: 0 !important; bottom: 0; }
/* 空态不过度留白；有选区时优先给信息卡，日志始终有自己的滚动视口。 */
#main_row #clip_info { flex: 0 1 78px !important; overscroll-behavior: contain; }
#nle-tab #main_row #clip_info:has(.ci-global) {
  flex: 0 1 auto !important; min-height: 116px !important; max-height: 48% !important;
  overflow-y: auto !important;
}
#clip_info .ci-global .ci-body { color: #d0d6de; font-size: 13px; line-height: 1.7;
  white-space: pre-wrap; overflow-wrap: anywhere; padding: 5px 0 8px; user-select: text; }
#main_row #clip_info:has(.ci-tbl) { flex-basis: min(66%, 490px) !important; }
#main_row #clip_info .ci-title { display: flex; justify-content: space-between; align-items: baseline;
  gap: 8px; white-space: nowrap; margin: 0; }
#main_row #clip_info .ci-origin { color: var(--studio-dim); line-height: 18px;
  font-size: 12px; font-weight: 400; overflow: hidden; text-overflow: ellipsis; white-space: nowrap !important; }
#main_row #clip_info .ci-summary { margin: 7px 0 9px; gap: 2px 10px; line-height: 22px;
  padding-bottom: 9px; border-bottom: 1px solid #333941; justify-content: space-between; }
#main_row #clip_info .ci-summary .ci-v { color: #f1f3f6; font: 600 15px/22px Consolas, monospace; }
#main_row #clip_info .ci-summary .ci-duration { color: #ffcb78; font-size: 13px; font-weight: 500; }
#main_row #clip_info select[data-field=scene_type] { font-weight: 600; color: #ffd28a !important; }
#main_row #clip_info .ci-in:has(option[value='']:checked) { color: #a6b0be !important; font-weight: 400; }
#main_row #clip_info option { color: #edf1f5; background: #20242a; }
#main_row #clip_info .ci-tbl { border-collapse: separate; border-spacing: 0 3px; }
#main_row #clip_info .ci-tbl td + th { padding-left: 8px !important; }
#main_row #clip_info .ci-tbl th:not([colspan]) { padding-right: 6px !important; }
#main_row #clip_info .ci-tbl :is(th, td) { font-size: 12px !important; }
#main_row #clip_info .ci-title + div:not(.ci-summary) { color: #a2abba !important; margin-top: 8px; }
#main_row #clip_info .ci-tbl tbody { margin: 0 !important; padding: 0 !important; }
#main_row #clip_info .ci-group th { padding-block: 7px !important; }
#main_row #clip_info select.ci-in { height: 26px; }
#main_row #log_acc { flex: 1 1 0 !important; min-height: 132px !important; }
#main_row #log_acc:has(> .label-wrap[aria-expanded=false]) { flex: none !important; min-height: 0 !important; }
#main_row .nle-side:has(#log_acc > .label-wrap[aria-expanded=false]) #clip_info { flex-grow: 1 !important; }
#main_row :is(#vid_acc, #log_acc) > .label-wrap { background: transparent !important; }
#main_row :is(#vid_acc, #log_acc) > .label-wrap span { color: var(--studio-text); font-weight: 600; }
#main_row #clip_info :is(.ci-in, .ci-desc-label) { font-size: 13px; }
/* 仅重置场景表：Gradio 的 prose 和旧四维表会给行、单元格重复加留白。 */
#main_row #clip_info table.ci-tbl[data-ratings],
#main_row #clip_info table.ci-tbl[data-ratings] :is(tbody,tr,th,td) {
  box-sizing: border-box; padding: 0 !important; margin: 0 !important; border: 0 !important;
  border-spacing: 0 !important; min-width: 0 !important; width: auto !important;
  min-height: 0 !important; height: auto !important; line-height: 18px !important;
}
#main_row #clip_info table[data-ratings], #main_row #clip_info table[data-ratings] tbody { display: block !important; }
#main_row #clip_info table[data-ratings] tr { display: grid !important; grid-template-columns: 64px minmax(0, 1fr);
  align-items: center; gap: 8px; }
#main_row #clip_info table[data-ratings] :is(th,td) { display: block; font-size: 13px !important; color: #b7c0cb; }
#main_row #clip_info table[data-ratings] td[colspan] { grid-column: 1 / -1; }
#main_row #clip_info table[data-ratings] .ci-scene-row th { color: #eef2f7; font-weight: 600; }
#main_row #clip_info .ci-scene-row td { display: flex !important; align-items: center; gap: 4px 10px; flex-wrap: wrap; }
#main_row #clip_info .ci-scene-row select { flex: 1 1 82px; height: 30px; font-size: 14px; }
#main_row #clip_info .ci-members { font-size: 12px; color: #b1bac7; overflow-wrap: anywhere; }
#main_row #clip_info table.ci-tbl[data-ratings] tbody.ci-physical-list { padding: 7px 0 !important; }
#main_row #clip_info table.ci-tbl[data-ratings] tr.ci-physical { grid-template-rows: 24px; }
#main_row #clip_info table[data-ratings] .ci-physical td[data-level] {
  display: grid !important; grid-template-columns: 52px 2.2em; align-items: center;
  justify-content: start; gap: 10px; white-space: nowrap !important; color: #e3e8ee; }
#main_row #clip_info .ci-physical td span { display: block; width: 52px; height: 4px; border-radius: 2px;
  padding: 0 !important; margin: 0 !important;
  background: linear-gradient(90deg, #a1b2c5 var(--level,0%), #393f48 0%);
  mask-image: repeating-linear-gradient(to right,black 0px 16px, transparent 16px 18px); }
#main_row #clip_info .ci-physical td[data-level='低'] { --level: 33%; }
#main_row #clip_info .ci-physical td[data-level='中'] { --level: 66%; }
#main_row #clip_info .ci-physical td[data-level='高'] { --level: 100%; }
/* 综合独占一行，四项按两列排列；窄卡把五字标题放到下拉框上方。 */
#main_row #clip_info .ci-grades { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 6px var(--ci-gap); padding: 8px 0 0; margin: 0; border-top: 1px solid #333941; }
#main_row #clip_info .ci-grades label { display: grid; grid-template-columns: 68px minmax(0,1fr);
  align-items: center; gap: 2px 5px; min-width: 0; margin: 0 !important; padding: 0 !important;
  color: #bdc6d0; font: inherit; white-space: nowrap; }
#main_row #clip_info .ci-grades label span { font-size: 13px !important; white-space: nowrap !important; }
#main_row #clip_info .ci-grades label:not(:first-child) { display: flex; flex-wrap: wrap; }
#main_row #clip_info .ci-grades label:not(:first-child) span { flex: 0 0 68px; }
#main_row #clip_info .ci-grades label:not(:first-child) select { flex: 1 0 min(76px, 100%); }
#main_row #clip_info .ci-grades label:first-child { grid-column: 1 / -1; font-weight: 600; color: #edf0f4; }
#main_row #clip_info select[data-grade='综合']:not(:has(option[value='']:checked)) {
  color: #ffd28a !important; font-weight: 600; }
#main_row #clip_info .ci-desc { padding-top: 4px; }
#main_row #clip_info .ci-desc textarea { padding: 6px 8px; line-height: 20px; }
#main_row #clip_info [data-ratings] + .ci-desc { grid-template-columns: 64px minmax(0,1fr); }
#main_row #clip_info [data-ratings] + .ci-desc textarea { height: 76px; }
@media (max-width: 1280px) {
  #main_row #clip_info .ci-summary .ci-v { font-size: 13px; }
  #main_row #clip_info [data-ratings] + .ci-desc { grid-template-columns: minmax(0,1fr); }
}
#main_row .side-box:has(#route_row) .md p:has(strong) { color: #bdc6d0 !important; font-size: 12px !important; font-weight: 400 !important; }
@media (min-height: 891px) {
  #main_row #vid_acc #video_src, #main_row #vid_acc #video_src button.upload-container {
    height: var(--upload-height) !important; min-height: var(--upload-height) !important; max-height: var(--upload-height) !important;
  }
  #main_row .nle-side:has(> #assess_cfg_btn) { gap: clamp(10px, 1.2dvh, 14px) !important; }
}
@media (min-height: 751px) {
  #main_row #vid_acc #video_src { --upload-height: clamp(104px, calc(36dvh - 160px), 232px); }
  #main_row .nle-side:has(> #assess_cfg_btn) > .side-box { padding-block: clamp(12px, 1.8dvh, 22px) !important; }
}
@media (max-height: 630px) {
  #main_row .nle-side > :is(#clip_info, #log_acc) { padding: 8px 10px !important; }
  #main_row #clip_info:has(.ci-tbl) { flex-basis: 65% !important; }
}
#main_row #trace_log { margin-top: 8px !important; padding: 0 !important; border-radius: 5px !important;
  background: #101317 !important; border: 1px solid #303640 !important; }
#main_row #trace_log textarea { background: transparent !important; padding: 10px !important; font-size: 12px !important;
  line-height: 1.68 !important; text-align: left !important; color: #c3cbd6 !important; overflow-wrap: anywhere; }
#main_row #trace_log textarea::placeholder { color: #98a2b0; text-align: left; }
#main_row #log_acc.is-working > .label-wrap::before { content: ''; display:block !important; left: 40px; width: 7px; height: 7px; border-radius: 50%;
  background: #ffc261; box-shadow: 0 0 8px #f5a623; animation: studio-pulse 1.55s ease-in-out infinite; }
#main_row #trace_log.breathing { animation: nle-breathe 1.55s ease-in-out infinite !important;
  border-color: #996e34 !important; }
@keyframes studio-pulse { 0%,100% { opacity: .28; transform: scale(.82); } 50% { opacity: 1; transform: scale(1.08); } }
@media (prefers-reduced-motion: reduce) {
  #main_row #log_acc.is-working > .label-wrap::before, #main_row #trace_log.breathing { animation: none !important; }
}
#agent_prog { display: none !important; }
#tl_container .tl-status { padding-inline: 10px; gap: 14px; color: var(--studio-dim); background: #191c20; }
#tl_container .tl-status .nle-tc2 { flex: none; font: 500 12px/1.4 Consolas, monospace; color: #dce3ed; }
#tl_container .tl-progress-text { flex: 1 1 auto; min-width: 0; text-align: right; color: #ffcb78;
  font: 500 12px/1.4 'Segoe UI','Microsoft YaHei UI',sans-serif; font-variant-numeric: tabular-nums;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
#tl_container .tl-clip { border-radius: 4px; }
#tl_container .tl-clip:not(.sel):not(.sel-set) { box-shadow: inset 0 0 0 1px #aa8145; background: #5d4729 !important; }
#tl_container .tl-clip:not(.sel):not(.sel-set):hover { background: #7a5930 !important; }
#tl_container .tl-clip:not(.sel) span { color: #ffdfaa; }
#tl_container .tl-clip.sel { box-shadow: none; outline-width: 1px; }
#tl_container .tl-clip.sel span { color: #271a06; }
.tl-hover { pointer-events: none; width: 160px; padding: 5px; border-radius: 7px; }
.tl-hover img, .tl-hover canvas { width: 160px; height: 90px; object-fit: contain; background: #090b0d; }
.tl-hover span { font: 12px/1.6 Consolas, monospace; text-align: center; }
.tl-menu .tl-menu-item { padding: 7px 16px; font-size: 13px; }
.tl-menu [data-m=play] { font-weight: 600; border-bottom: 1px solid #363b42; }
"""

MEDIA_CONTROLS_CSS = r"""
@media (max-width: 1120px) {
  #main_row #output_row { gap: 5px !important; }
  #main_row #output_row button { gap: 4px; padding: 0 2px !important; font-size: 12px !important; }
  #main_row #clip_info .ci-tbl td + th { padding-left: 0 !important; }
}
@media (max-height: 700px) {
  #main_row .nle-side:has(> #assess_cfg_btn) { gap: 5px !important; }
  #main_row .nle-side:has(> #assess_cfg_btn) > :is(.side-box, #vid_acc) { padding: 6px 9px !important; }
  #main_row :is(#prep_row, #route_row) { margin-top: 2px !important; }
  #main_row .side-box button.btn-run { margin-top: 5px !important; }
}

/* 仅已载入的视频源：保留原生文件名提示、大小下载链接和清除按钮。 */
#main_row #vid_acc #video_src:has(tr.file) {
  --upload-height: 62px; --finish-media: 32px; --media-gap: 9px;
  position: relative; box-sizing: border-box; min-width: 0 !important; padding: 0 !important;
  height: var(--upload-height) !important; min-height: var(--upload-height) !important; max-height: var(--upload-height) !important;
  background: #15181c !important; border: 1px solid var(--studio-edge) !important;
  border-radius: 6px !important; box-shadow: none !important;
}
#main_row #vid_acc #video_src:has(tr.file) > label {
  position: absolute !important; width: 1px !important; height: 1px !important;
  overflow: hidden !important; clip-path: inset(50%); pointer-events: none;
}
#main_row #vid_acc #video_src .file-preview-holder:has(tr.file) {
  position: absolute; inset: 0 38px 0 var(--media-gap); display: flex !important; align-items: center;
  width: auto !important; height: auto !important; min-height: 0 !important; padding: 0 !important;
}
#main_row #vid_acc #video_src table.file-preview,
#main_row #vid_acc #video_src table.file-preview > tbody { display: block !important; overflow: hidden !important; }
#main_row #vid_acc #video_src :is(table.file-preview, tbody, tr.file, tr.file td) {
  box-sizing: border-box; width: 100% !important; max-width: none !important;
  min-width: 0 !important; height: auto !important; min-height: 0 !important; margin: 0 !important;
  padding: 0 !important; border: 0 !important; background: transparent !important; box-shadow: none !important;
}
#main_row #vid_acc #video_src:has(tr.file) table.file-preview > tbody > tr.file {
  display: grid !important; grid-template-columns: var(--finish-media) minmax(0, 1fr);
  grid-template-rows: 20px 21px; gap: 0 var(--media-gap); align-items: center !important;
}
#main_row #vid_acc #video_src tr.file::before {
  content: ''; grid-area: 1 / 1 / 3 / 2; width: var(--finish-media); aspect-ratio: 1; border-radius: 7px;
  background: #30291f url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23ffca78' stroke-width='1.65' stroke-linejoin='round'%3E%3Crect x='2' y='4' width='20' height='16' rx='3'/%3E%3Cpath d='M10 8.5 15.5 12 10 15.5Z'/%3E%3C/svg%3E") center / 19px no-repeat;
}
#main_row #vid_acc #video_src:has(tr.file) table.file-preview > tbody > tr.file > td.filename {
  display: flex !important; flex-flow: row nowrap !important; gap: 0; overflow: hidden !important;
  color: var(--studio-text) !important; font: 600 13px/20px 'Segoe UI','Microsoft YaHei UI',sans-serif !important;
}
#main_row #vid_acc #video_src .filename span {
  font: inherit !important; color: inherit !important; white-space: nowrap !important; word-break: normal !important;
}
#main_row #vid_acc #video_src .filename .stem {
  display: block !important; flex: 0 1 auto !important; min-width: 0 !important; overflow: hidden !important; text-overflow: ellipsis !important;
}
#main_row #vid_acc #video_src .filename .ext { flex: none !important; }
#main_row #vid_acc #video_src tr.file td.download { text-align: left !important; line-height: 21px; }
#main_row #vid_acc #video_src tr.file a.download-link {
  display: inline-block !important; vertical-align: top; padding-right: 5px; border-radius: 3px;
  color: #adb8c7 !important; font: 400 12px/21px 'Segoe UI',sans-serif !important;
  font-variant-numeric: tabular-nums !important; text-decoration: none !important;
}
#main_row #vid_acc #video_src:has(tr.file) .icon-button-wrapper {
  position: absolute !important; inset: 50% 5px auto auto !important; transform: translateY(-50%);
  margin: 0 !important; padding: 0 !important; border: 0 !important; background: none !important;
  box-shadow: none !important; opacity: 1 !important;
}
#main_row #vid_acc #video_src:has(tr.file) button.icon-button {
  display: grid; place-items: center; width: 28px !important; height: 28px !important; padding: 0 !important;
  color: var(--studio-dim) !important; border-radius: 5px !important; background: transparent !important;
}
#main_row #vid_acc #video_src:has(tr.file) :is(button.icon-button, a.download-link):is(:hover,:focus-visible) {
  background: var(--studio-field) !important; color: #ffca78 !important;
}
@media (max-width: 1120px), (max-height: 700px) {
  #main_row #vid_acc #video_src:has(tr.file) { --upload-height: 54px; --finish-media: 26px; --media-gap: 6px; }
}

/* 时间轴保留原行高；用间距区分历史、切片、倍速和缩放。 */
#nle-tab .tl-toolbar {
  gap: 3px; padding-inline: 8px; border: 0; border-radius: 4px; background: #20242a;
}
#nle-tab .tl-toolbar .tl-btn,
#nle_monitor .controls .inner :is(.tl-btn, .icon) {
  box-sizing: border-box; flex: none; align-items: center; justify-content: center;
  width: 30px; height: 28px; padding: 0 !important; line-height: 1;
  color: #d5dde7; background: transparent !important; border: 0; border-radius: 5px;
  box-shadow: none; transition: background-color 120ms, color 120ms;
}
#nle-tab .tl-toolbar .tl-btn:not(:disabled) svg,
#nle_monitor .controls .nle-tc-bar .tl-btn:not(:disabled) svg { stroke: currentColor; }
#nle-tab .tl-toolbar .tl-btn svg { width: 18px; height: 18px; stroke-width: 1.8; }
#nle-tab .tl-toolbar .tl-btn:disabled svg { stroke: #737e8c !important; opacity: .72; }
#nle-tab .tl-toolbar .tl-btn:not(:disabled):hover,
#nle_monitor .controls .inner :is(.tl-btn, .icon):not(:disabled):hover {
  background: #ffffff16 !important; color: white;
}
#nle-tab .tl-toolbar .tl-btn:focus-visible,
#nle_monitor .controls .inner :is(.tl-btn, .icon):focus-visible {
  outline: 2px solid var(--studio-gold); outline-offset: -2px;
}
#nle-tab .tl-toolbar [data-act=add] { margin-left: 12px !important; }
#nle-tab .tl-toolbar [data-act=del]:not(:disabled):hover { background: #fe696921 !important; color: #ff9292; }
#nle-tab .tl-toolbar .tl-speed {
  margin-left: auto !important; margin-right: 10px !important; width: 44px; height: 24px;
  font: 600 13px/1 'Segoe UI', sans-serif; font-variant-numeric: tabular-nums;
  color: #ffca75 !important; background: #f6b34a18 !important;
}
#nle-tab .tl-toolbar .tl-speed:not(:disabled):hover { background: #f6b34a30 !important; }

/* 画面下沿的渐隐底，进度条独占上方一行。显隐、拖动和音量仍走原生播放器。 */
#nle_monitor .controls {
  inset: auto 0 0 !important; width: 100% !important; margin: 0 !important;
  box-sizing: border-box; padding: 20px 12px 7px !important;
  background: linear-gradient(0deg, rgb(0 0 0 / 85%), rgb(0 0 0 / 55%) 62%, transparent) !important;
  border: 0 !important; border-radius: 0 !important; box-shadow: none !important;
}
#nle_monitor .controls .inner {
  --finish-tools: 30px; display: flex; align-items: center; gap: 4px; position: relative;
  box-sizing: border-box; padding: 13px 0 0; border: 0; border-radius: 0;
  background: transparent !important; box-shadow: none;
}
#nle_monitor .controls .inner :is(.tl-btn, .icon) {
  display: inline-flex; width: var(--finish-tools); height: var(--finish-tools);
  margin: 0 !important; opacity: 1; cursor: pointer;
}
#nle_monitor .controls .inner :is(.tl-btn, .icon) > svg { display: block; width: 17px; height: 17px; }
#nle_monitor .controls .inner :is(.tl-btn, .icon) { color: #f2f4f7; }
#nle_monitor .controls .inner > .icon:first-child > svg { width: 20px; height: 20px; }
#nle_monitor .controls .inner .volume-control-wrapper { flex: none; margin: 0 0 0 auto; }
#nle_monitor .controls .inner progress {
  appearance: none; position: absolute; inset: 0 0 auto; width: 100%; min-width: 0;
  height: 12px; margin: 0; padding: 0; border: 0; cursor: pointer;
  background: rgb(255 255 255 / 35%); accent-color: var(--studio-gold);
  /* 只收窄绘制区域，保留整条 12px 的鼠标命中范围。 */
  mask: linear-gradient(#000 0 0) center / 100% 4px no-repeat; transition: mask-size 120ms;
}
#nle_monitor .controls .inner progress:hover { mask-size: 100% 6px; }
#nle_monitor .controls .inner progress::-webkit-progress-bar { background: transparent; }
#nle_monitor .controls .inner progress::-webkit-progress-value { background: var(--studio-gold); }
#nle_monitor .controls .inner progress::-moz-progress-bar { background: var(--studio-gold); }
#nle_monitor .controls .nle-tc-bar { flex: none; gap: 2px; margin: 0 auto 0 0; }
#nle_monitor .controls .nle-tc {
  gap: 6px; margin-left: 6px; white-space: nowrap; font: 500 12px/1.4 Consolas, monospace;
  font-variant-numeric: tabular-nums;
}
#nle_monitor .controls .nle-tc-in {
  box-sizing: border-box; width: calc(11ch + 12px); height: 24px; padding: 0 5px;
  font: inherit; text-align: center; color: #fff; background: transparent !important;
  border: 1px solid transparent; border-radius: 4px !important; caret-color: var(--studio-gold);
}
#nle_monitor .controls .nle-tc-in:hover { border-color: #ffffff60; background: #0005 !important; }
#nle_monitor .controls .nle-tc-in:focus { border-color: var(--studio-gold); background: #101419 !important; }
#nle_monitor .controls .nle-tc-sep { color: #ffffffa8; }
#nle_monitor .controls .nle-tc-dur { color: #e1e5ea; }
@media (max-width: 1100px) {
  #nle_monitor .controls { padding: 14px 8px 4px !important; }
  #nle_monitor .controls .inner { --finish-tools: 24px; gap: 1px; }
  #nle_monitor .controls .nle-tc { margin-left: 2px; gap: 3px; font-size: 11px; }
  #nle_monitor .controls .nle-tc-bar { gap: 0; }
}

/* 片段卡：共用标签列和控件基线，元信息另起一行。 */
#main_row #clip_info:has(.ci-tbl) {
  container-type: size; flex-basis: clamp(512px, 64%, 580px) !important;
  --ci-pair: 56px minmax(0, 1fr); --ci-gap: 8px; --finish-info: 30px;
}
#main_row #clip_info table[data-ratings] tr,
#main_row #clip_info .ci-grades label:first-child {
  grid-template-columns: var(--ci-pair); column-gap: var(--ci-gap);
}
#main_row #clip_info .ci-tbl select.ci-in {
  width: 100% !important; min-width: 0 !important; height: var(--finish-info);
  margin: 0; padding-inline: 5px 2px; font-size: 13px;
}
#main_row #clip_info table[data-ratings] .ci-scene-row th {
  align-self: start; line-height: var(--finish-info) !important;
}
#main_row #clip_info .ci-scene-row td {
  display: grid !important; grid-template-columns: minmax(0, 1fr); gap: 3px;
}
#main_row #clip_info .ci-members { line-height: 18px; white-space: normal; }
/* 旧四维表有五字标签；末行的单项与评分标题各自跨列。 */
#main_row #clip_info table.ci-tbl:not([data-ratings]),
#main_row #clip_info table.ci-tbl:not([data-ratings]) tbody {
  --ci-pair: 66px minmax(0, 1fr); display: grid; grid-template-columns: minmax(0, 1fr); gap: 6px;
}
#main_row #clip_info .ci-tbl:not([data-ratings]) tr {
  display: grid; grid-template-columns: repeat(2, var(--ci-pair)); align-items: center; gap: 6px var(--ci-gap);
}
#main_row #clip_info .ci-tbl:not([data-ratings]) :is(th,td):not([colspan]),
#main_row #clip_info .ci-tbl:not([data-ratings]) td[colspan] {
  width: auto; min-width: 0; padding: 0 !important; font-size: 13px !important;
}
#main_row #clip_info .ci-tbl .ci-group th { grid-column: 1 / -1; }
#main_row #clip_info .ci-tbl:not([data-ratings]) td[colspan] { grid-column: 2 / -1; }
@container clip-card (max-width: 311px) {
  #main_row #clip_info .ci-tbl:not([data-ratings]) tr { grid-template-columns: var(--ci-pair); }
}
@container clip-card (max-width: 175px) {
  #main_row #clip_info .ci-grades, #main_row #clip_info .ci-grades label:first-child { grid-template-columns: minmax(0, 1fr); }
}
/* 仅让描述吸收卡片余高；内容过长时卡片独立滚动，日志保留自己的视口。 */
#main_row #clip_info :has(> .ci-desc) {
  display: flex; flex-direction: column; gap: 0; min-height: 100cqh;
}
#main_row #clip_info .ci-desc {
  display: flex; flex-direction: column; align-items: stretch; flex: 1 0 auto;
  gap: 5px; margin: 10px 0 0; padding: 0;
}
#main_row #clip_info .ci-desc-label { font-weight: 600; line-height: 20px; color: var(--studio-text) !important; }
#main_row #clip_info .ci-desc #ci_desc {
  flex: 1 0 auto; width: 100%; min-height: 130px; height: 150px; max-height: none;
  padding: 8px 10px; font-size: 14px; line-height: 1.6; overflow-wrap: anywhere;
}
@media (max-width: 1280px) {
  #main_row #clip_info:has(.ci-tbl) { flex-basis: min(76%, 600px) !important; }
}
@media (max-height: 700px) {
  #main_row #clip_info:has(.ci-tbl) { flex-basis: 70% !important; --finish-info: 28px; }
  #main_row #clip_info .ci-desc #ci_desc { height: 130px; }
}

/* 保留上下空隙供图钉命中，左右手柄仍可修剪。 */
#tl_container .tl-srcbar { top: 16px; bottom: 16px; }
#tl_container .tl-track .tl-pin {
  position:absolute; z-index:6; transform:translateX(-50%); cursor:ew-resize;
  width:14px; height:14px; min-width:0; padding:0 !important; margin:0 !important;
  background:transparent !important; border:0; color:var(--pin) !important; line-height:0; transition:none !important;
}
#tl_container .tl-pin-top { top:1px; }
#tl_container .tl-pin-bottom { bottom:1px; }
#tl_container .tl-pin::before { content:''; display:block; width:12px; height:10px; margin:0 auto;
  background:currentColor; clip-path:polygon(0 0,100% 0,50% 100%); }
#tl_container .tl-pin-bottom::before { transform:rotate(180deg); }
#tl_container .tl-pin:hover { filter:brightness(1.22); z-index:7; }
#tl_container .tl-track .tl-pin[data-dragging] { z-index:8; }
#tl_container .tl-track .tl-pin[aria-pressed=true] { color:#3bea88 !important; filter:drop-shadow(0 0 2px #3bea8870); }
#tl_container .tl-clip {
  container-type:inline-size;
  --tl-grip: min(25%, max(0px, 50% - 3px), clamp(9px, 12px * var(--ha-mark-scale, 1), 18px));
}
#tl_container .tl-clip .tl-handle { width:var(--tl-grip); overflow:hidden; }
#tl_container .tl-clip .tl-handle::after { left:calc(50% - 2px); width:4px; box-sizing:border-box; }
#tl_container .tl-clip.sel .tl-handle::after { border-color:#583a0e; }
#tl_container .tl-clip .tl-label { padding-inline:calc(var(--tl-grip) + 2px); }
#tl_container .tl-clip-remove {
  position:absolute; top:3px; right:var(--tl-grip); width:min(18px, 50%); min-width:0; height:18px;
  padding:0 !important; margin:0 !important; border-radius:5px; border:0; z-index:5;
  background:#211818bf !important; color:#fff; cursor:pointer; opacity:0; pointer-events:none;
}
#tl_container .tl-clip-remove:before, #tl_container .tl-clip-remove:after {
  content:''; background:currentColor; position:absolute; width:62%; left:19%; height:1.6px;
  top:calc(50% - .8px); transform:rotate(45deg); border-radius:2px;
}
#tl_container .tl-clip-remove:after { transform:rotate(-45deg); }
#tl_container .tl-clip:hover .tl-clip-remove:not(:disabled), #tl_container .tl-clip-remove:focus-visible {
  pointer-events:auto; opacity:1;
}
#tl_container .tl-clip-remove:hover { background:#c03f42 !important; }
@container (max-width: 34px) {
  #tl_container .tl-clip-remove { width:min(14px, 50cqw); height:14px; top:1px; }
}
/* 仅装饰伪元素。切片下沿留出上方删除钮，窄片按自身宽度收缩，不占拖边热区。 */
@keyframes clip-analyzing { to { transform: rotate(1turn); } }
#clip_gallery .gallery-item[data-analyzing="1"]::after,
#tl_container .tl-clip[data-analyzing="1"]::after,
#main_row #clip_info .ci-title:has(~ .ci-tbl[data-analyzing="1"])::before {
  content: ''; display: block; box-sizing: border-box; width: 12px; height: 12px;
  border: 2px solid #ffcb68; border-right-color: transparent; border-radius: 50%;
  background: #282116; box-shadow: 0 0 0 2px #211b14df; pointer-events: none;
  animation: clip-analyzing .85s linear infinite;
}
#clip_gallery .gallery-item[data-analyzing="1"]::after { position: absolute; right: 6px; top: 6px; }
#tl_container .tl-clip[data-analyzing="1"]::after {
  position: absolute; bottom: 4px; left: 50%; translate: -50% 0; z-index: 2;
  width: min(12px, 85cqw); height: min(12px, 85cqw); border-width: clamp(1px, 16cqw, 2px);
}
#main_row #clip_info .ci-title:has(~ .ci-tbl[data-analyzing="1"])::before {
  /* 仅在测量期间显示，覆盖标题装饰的隐藏规则。 */
  display: block !important; position: static; inset: auto; transform: none; translate: none;
  order: 1; flex: none; margin: 0 0 0 auto; align-self: center;
}
#clip_info .ci-title:has(~ .ci-tbl[data-analyzing="1"])::after {
  content: '分析中'; order: 2; flex: none; color: #ffcb68; font: 500 12px/18px sans-serif; pointer-events: none;
}
@media (prefers-reduced-motion: reduce) {
  #clip_gallery .gallery-item[data-analyzing="1"]::after,
  #tl_container .tl-clip[data-analyzing="1"]::after,
  #main_row #clip_info .ci-title:has(~ .ci-tbl[data-analyzing="1"])::before { animation: none; }
}
#nle-tab .tl-toolbar [data-act=prev] { margin-left:10px !important; }
#nle-tab .tl-toolbar [data-act=pin] { color:#ffcb72; }
@media(max-width:1140px){
  #nle-tab .tl-toolbar { padding-inline:3px; gap:1px; }
  #nle-tab .tl-toolbar .tl-btn { width:24px; height:26px; }
  #nle-tab .tl-toolbar .tl-speed { width:32px; margin-right:2px !important; }
  #nle-tab .tl-toolbar [data-act=prev], #nle-tab .tl-toolbar [data-act=add] { margin-left:4px !important; }
}
"""