"""编辑器基础样式：时间轴、监视器、工作区容器与项目标签。"""

BASE_CSS = r"""
#nle-tab { background: #0f0f10; color: #e8e8ea; padding: 12px;
           border-radius: 10px; position: relative; }
#nle-tab .gr-markdown, #nle-tab label, #nle-tab span { color: #d8d8d8; }
#nle-tab .gr-panel, #nle-tab .gr-form { background: #17181a;
           border: 1px solid rgba(255,255,255,.08); border-radius: 4px; }
#nle-tab textarea, #nle-tab input { background: #202226 !important;
           border-radius: 6px !important; }

/* 时间轴与工具栏 */
.tl-wrap { background: transparent; border: none;
           border-radius: 0; padding: 8px 0 8px 10px; margin-top: 0; }
.tl-empty { color: #55555c; padding: 18px; text-align: center; }
.tl-ruler { position: relative; height: 32px; flex: 0 0 auto; overflow: clip;
            border-bottom: 1px solid #333; margin-bottom: 0;
            border-radius: 6px 6px 0 0;
            background: #111113; }
.tl-ruler-scale { position: sticky; left: 0; height: 100%; max-width: 100%;
                  pointer-events: none; user-select: none; }
.tl-tick { position: absolute; top: 0; height: 100%; width: 1px; }
.tl-tick::before { content: ''; position: absolute; bottom: 0; height: 10px; left: 0;
                   border-left: 1px solid #777; }
.tl-tick.tl-tick-major::before { height: 100%; border-left-color: #888; }
.tl-tick span { position: absolute; top: 3px; left: 0; transform: translateX(-50%);
                white-space: nowrap; font: 11px/1.3 Consolas, monospace; color: #c8c8cc; }
.tl-tick:first-child span { left: 5px; transform: none; }
.tl-tick:last-child:not(:first-child) { transform: translateX(-1px); }
.tl-tick:last-child:not(:first-child) span { left: auto; right: 5px; transform: none; }
.tl-track { position: relative; height: 92px; min-height: 92px;
            flex: 1 1 auto;
            background: #17181a;
            border-radius: 0 0 6px 6px;
            /* 仅截住末端三角、图钉和短片最小宽，不把它们计入滚动范围。
               clip 不创建滚动容器，纵向仍允许播放头和选框伸进标尺。 */
            overflow-x: clip; overflow-y: visible; }
.tl-clip { position: absolute; top: 16px; height: calc(100% - 32px);
           border-radius: 9px;
           cursor: pointer; overflow: hidden;
           background: rgba(245,166,35,.35) !important;
           border: none !important; }
.tl-clip:hover { background: rgba(245,166,35,.55) !important; }
.tl-clip span, .tl-label { font-size: 11px; color: #b9b9bd; padding: 2px 6px;
                 white-space: nowrap; font-weight: 600;
                 overflow: hidden; text-overflow: ellipsis;
                 user-select: none; -webkit-user-select: none;
                 display: block; pointer-events: none; }
.tl-track { user-select: none; -webkit-user-select: none; }

/* 桥接输入框需要挂载；不能用 Gradio 的 visible=False。 */
.tl-hidden { height: 0 !important; opacity: 0 !important;
             position: absolute !important; pointer-events: none !important;
             overflow: hidden !important; margin: 0 !important;
             padding: 0 !important; border: none !important; }

/* 工具栏 */
.tl-toolbar-bar .html-container { padding: 0 !important; }
.tl-toolbar-bar { margin: 0 !important; }
.tl-toolbar { display: flex; gap: 6px; margin-bottom: 2px;
              align-items: center; min-height: 36px; height: 36px;
              background: #202226; border: 1px solid #2c2e33;
              border-radius: 6px; padding: 0 8px 0 10px;
              box-sizing: border-box; }
.tl-toolbar .tl-btn { margin: 0 !important; }

/* Gradio 的 .contain 默认样式带 !important；用更具体的选择器，并直接设置 SVG 描边。 */
.gradio-container .contain .tl-btn:disabled { opacity: 1; cursor: default;
              color: #55555c !important; pointer-events: none; }
.tl-btn:disabled svg { stroke: #55555c !important; opacity: .6; }
.tl-btn:not(:disabled) svg { stroke: #e8e8ea; }
.tl-btn:disabled:hover { background: #17181a;
              border-color: rgba(255,255,255,.08); }
.tl-btn[data-act="del"]:not(:disabled):hover { background: rgba(240,74,74,.12);
              border-color: #f04a4a; color: #ff6b6f; }
.tl-btn { background: #17181a; color: #e8e8ea; border: 1px solid rgba(255,255,255,.08);
          border-radius: 6px; padding: 2px 9px; cursor: pointer;
          font-size: 14px; line-height: 1.4; }
.tl-btn:hover { background: #202226; border-color: #f5a623; }
.tl-btn.on { background: #f5a623; border-color: #f5a623; color: #1a1204; }
.tl-toolbar .tl-btn { display: inline-flex; align-items: center;
          justify-content: center; width: 28px; height: 28px;
          padding: 0 !important; line-height: 1 !important; }
.tl-toolbar .tl-btn svg { display: block; width: 16px; height: 16px; }
.tl-vp { overflow-x: auto; overscroll-behavior-x: none; display: flex !important;
         flex-direction: column; }
.tl-ruler { flex: 0 0 auto; }

/* 选择和修剪 */
.tl-clip.sel { background: #f5a623 !important;
               outline: 2px solid #ffe9c4; outline-offset: 0; z-index: 2;
               box-shadow: 0 0 8px rgba(232,163,61,.5); }
.tl-clip.sel .tl-label { color: #141414; }
.tl-clip.sel-set { background: rgba(245,166,35,.8) !important;
               outline: 2px solid rgba(255,233,196,.6);
               outline-offset: 0; z-index: 2;
               box-shadow: 0 0 8px rgba(232,163,61,.4); }
.tl-clip.sel-set .tl-label { color: #1a1204; }
.tl-handle { position: absolute; top: 0; bottom: 0; width: 6px;
             cursor: ew-resize; z-index: 3; opacity: 0;
             transition: opacity 120ms; }
.tl-handle.tl-l { left: 0; }
.tl-handle.tl-r { right: 0; }
.tl-handle::after { content: ''; position: absolute; top: 22%; bottom: 22%;
             left: 1px; width: 3px;
             border-left: 1px solid rgba(255,255,255,.85);
             border-right: 1px solid rgba(255,255,255,.85); }
.tl-clip:hover .tl-handle, .tl-clip.sel .tl-handle { opacity: 1; }
/* 播放头向上延伸，覆盖刻度尺。 */
.tl-playhead { position: absolute; top: -33px; bottom: 0; width: 2px;
               background: #f04a4a; pointer-events: none; z-index: 4;
               left: 0; }
.tl-playhead::before { content: ''; position: absolute; top: 0;
               left: -4px; border: 5px solid transparent;
               border-top-color: #f04a4a; }
/* 底部时间码相对 .tl-panel 定位，横跨轨道栏和时间轴。 */
.tl-status { position: absolute; left: 0; right: 0; bottom: 0;
             margin-top: 0; padding: 0 6px; font-size: 12px;
             color: #8a8a90; background: #17181a;
             border-radius: 0 0 3px 3px;
             font-family: monospace; min-height: 20px; height: 28px;
             display: flex; align-items: center; }

/* 监视器控制条 */
.nle-tc-bar { display: flex; gap: 4px; align-items: center; margin-left: 6px; }
.nle-tc-bar .tl-btn { background: transparent !important; border: none;
                      color: #fff; padding: 0 4px; font-size: 15px;
                      line-height: 1; opacity: .85; cursor: pointer; }
.nle-tc-bar .tl-btn:hover { opacity: 1; background: transparent !important;
                            border: none; }
.nle-tc-bar .tl-btn.on { color: #f5a623; opacity: 1; }
.nle-tc { font-family: monospace; color: #fff; font-size: 12px;
          font-variant-numeric: tabular-nums;
          margin-left: 4px; display: inline-flex; align-items: center; }

/* 隐藏原生只读时间，避免与可编辑时间码重复。 */
#nle_monitor .controls .time { display: none !important; }
.nle-tc-in { width: 88px; background: transparent; border: none;
             border-bottom: 1px solid transparent; border-radius: 0;
             color: #fff; font-family: monospace; font-size: 12px;
             font-variant-numeric: tabular-nums; text-align: right;
             padding: 0 2px; outline: none; }
.nle-tc-in:hover { border-bottom-color: #555; }
.nle-tc-in:focus { border-bottom-color: #f5a623; background: #26262b; }
.nle-tc-sep, .nle-tc-dur { color: #aaa; }

/* 工作区和侧栏 */
.main.fillable.app { max-width: none !important; margin: 0 !important;
                     padding: 16px 0 !important; }
#main_row { align-items: stretch; height: calc(100vh - 56px);
            width: 100% !important;
            min-height: 500px; flex-wrap: nowrap !important;
            gap: 6px !important; }
body { overflow-x: auto !important; }
#main_row > * { margin: 0 !important; }

/* 可收缩的 flex 子项需覆盖 min-height:auto。 */
.nle-side, .nle-center { min-height: 0 !important; height: 100% !important; }
.nle-center { overflow-y: auto; overflow-x: hidden; }
.gradio-container footer { display: none !important; }
.nle-side { flex: 1 1 300px !important; min-width: 200px !important;
            max-width: none;
            overflow-y: auto; overflow-x: hidden;
            flex-wrap: nowrap !important; }
.nle-side > * { max-width: 100%; flex-shrink: 0 !important; }
.nle-side .wrap, .nle-side .form, .nle-side .gr-row,
.nle-side [role="radiogroup"] { flex-wrap: wrap !important;
       max-width: 100% !important; }
.nle-side label, .nle-side span, .nle-side p, .nle-side button,
.nle-side textarea, .nle-side input { max-width: 100% !important;
       white-space: pre-wrap !important; word-break: break-all !important;
       overflow-x: hidden !important; }

/* 任务日志 */
#trace_log { background: #0d1117 !important;
             border: 1px solid #30363d !important; border-radius: 6px;
             padding: 10px 12px !important; }
#trace_log textarea { white-space: pre-wrap !important;
                      word-break: break-all !important;
                      background: #0d1117 !important;
                      font-family: monospace !important;
                      font-size: 14px !important; line-height: 1.65 !important;
                      color: #c9d1d9 !important; }
#trace_log textarea::placeholder { color: #555; text-align: center; }
#trace_log textarea::-webkit-scrollbar { width: 6px; }
#trace_log textarea::-webkit-scrollbar-thumb { background: #3a3f45;
                      border-radius: 3px; }
@keyframes nle-breathe {
  0%, 100% { border-color: rgba(245,166,35,.3);
             box-shadow: 0 0 3px rgba(245,166,35,.1); }
  50%      { border-color: rgba(245,166,35,1);
             box-shadow: 0 0 10px rgba(245,166,35,.45); } }
#trace_log.breathing { border: 1.5px solid #f5a623 !important;
             animation: nle-breathe 2s ease-in-out infinite; }
.nle-side input[type="range"] { width: 62% !important; flex: none !important; }
.nle-side label, .nle-side label span { font-size: 12px !important; }
.nle-side .gr-form, .nle-side .form { gap: 4px !important;
                                      padding: 6px !important; }
.nle-side > * { margin-top: 3px !important; margin-bottom: 3px !important; }
#nle-tab input[type="checkbox"] { appearance: none !important;
             -webkit-appearance: none !important; width: 14px !important;
             height: 14px !important;
             border-radius: 50% !important;
             border: 1px solid #555 !important;
             background: transparent !important; cursor: pointer; flex: none;
             margin: 0 !important; }
#nle-tab input[type="checkbox"]:checked { background: #f5a623 !important;
             border-color: #f5a623 !important; }
#nle-tab input[type="checkbox"]:focus { box-shadow: none !important;
             outline: none; }

/* 设置和确认弹窗 */
.pop-wrap { position: fixed !important; inset: 0; z-index: 9000;
            background: rgba(0,0,0,.55) !important;
            border: none !important; padding: 0 !important; }
.pop-wrap.pop-hidden { display: none !important; }
.pop-wrap .modal-card { position: fixed; top: 50%; left: 50%;
            transform: translate(-50%,-50%);
            width: 480px; max-height: 70vh; display: flex;
            flex-direction: column; background: #17181a !important;
            border: 1px solid rgba(255,255,255,.08) !important; border-radius: 8px;
            box-shadow: 0 12px 40px rgba(0,0,0,.6);
            padding: 10px 14px !important; }

/* Gradio Group 的内外层可能都有 .modal-card，只让外层定位。 */
.modal-card:has(.modal-card) { display: contents !important; }

/* 不用 transform 居中：Gradio 的下拉列表以视口为定位参照。 */
#general_pop_wrap .modal-card:not(:has(.modal-card)),
#prep_pop_wrap .modal-card:not(:has(.modal-card)),
#route_pop_wrap .modal-card:not(:has(.modal-card)) {
  transform: none !important; inset: 0 !important; margin: auto !important;
  position: fixed !important;
  height: fit-content !important; max-height: min(564px, 100dvh - 36px) !important;
  width: min(var(--panel-width), 100vw - 32px) !important; min-width: 0 !important;
  display: flex !important; flex-flow: column nowrap !important; gap: 0 !important;
  align-items: stretch !important; justify-content: flex-start !important;
  box-sizing: border-box; padding: 0 !important; overflow: visible !important;
  background: #1b1e23 !important; border: 1px solid #41464f !important;
  border-radius: 12px !important; box-shadow: 0 18px 65px #0009 !important;
}
.settings-panel { --panel-width: 640px; }

/* 勾选时立即隐藏整组，避免等待后端同步显隐。 */
#route_pop_wrap:has(#advanced_auto input:checked) .manual-only { display: none !important; }
.modal-head { flex: 0 0 auto !important; justify-content: space-between;
              align-items: center; margin-bottom: 4px; }
.modal-body { overflow-x: hidden !important; overflow-y: auto !important;
              min-height: 0; }
.modal-card, .modal-card .gr-group, .modal-card .gr-form,
.modal-card .form, .modal-card .gr-accordion { overflow-x: hidden !important; }
.modal-body, .modal-body > *, .modal-body .gr-group,
.modal-body .form { max-width: 100% !important; }
.modal-desc, .modal-desc p { font-size: 12px !important;
              font-weight: 400 !important; color: #999 !important; }
.modal-body > * { margin-top: 4px !important; margin-bottom: 4px !important; }
.pop-close { flex: 0 0 30px !important; min-width: 30px !important;
             font-size: 0 !important; padding: 0 !important; gap: 0 !important;
             background: transparent !important;
             border-color: transparent !important; color: #8a8a90 !important; }
.pop-close img { width: 13px !important; height: 13px !important; }
.pop-close:hover { background: #202226 !important; color: #e8e8ea !important; }
.nle-center { flex: 0 0 calc(min(1920px, 100vw - 128px) - 700px) !important;
              min-width: 480px !important;
              gap: 0 !important;
              flex-wrap: nowrap !important; }

/* 监视器和时间轴 */
#monitor_tl_box { display: flex !important; flex-direction: column;
                  gap: 12px !important; background: #17181a !important;
                  border: 1px solid rgba(255,255,255,.08) !important; border-radius: 4px;
                  padding: 8px !important; flex: 0 0 auto !important;
                  min-height: 0 !important; overflow: hidden;
                  min-width: 500px !important; }
#tl_container { display: flex !important; flex-direction: column;
                gap: 8px !important; background: #17181a !important;
                border: 1px solid rgba(255,255,255,.08) !important;
                border-radius: 4px; padding: 8px !important;
                width: 100% !important; box-sizing: border-box;
                margin: 0 !important; flex: 0 0 auto !important;
                min-width: 500px !important;
                min-height: 0 !important; overflow: hidden; }
#tl_container .tl-panel { border: 1px solid rgba(255,255,255,.08) !important;
                            background: #2a2a2d !important;
                            border-radius: 4px;
                            padding: 0 !important; flex: 0 0 auto !important;
                            min-height: 0 !important; overflow-y: hidden;
                            align-items: stretch !important;
                            gap: 0 !important;
                            /* 给绝对定位的底部时间码留出位置。 */
                            position: relative !important;
                            padding-bottom: 20px !important; }
.tl-panel > * { margin: 0 !important; }
#monitor_tl_box { flex: 1 1 auto !important; min-height: 160px !important;
                  display: flex !important; flex-direction: column;
                  overflow: hidden; }
#monitor_tl_box > * { flex: 1 1 auto !important; min-height: 0 !important;
                      display: flex !important; flex-direction: column; }
#monitor_wrap { position: relative; width: 100%; margin: 0 !important;
                gap: 0 !important; flex: 1 1 auto !important;
                min-height: 0 !important; }
#nle_monitor, #nle_monitor > div, #nle_monitor .wrap {
  width: 100% !important; min-width: 0 !important; }
#nle_monitor { height: 100% !important; min-height: 0 !important;
               max-height: none !important; flex: 1 1 auto !important; }
#nle_monitor > div, #nle_monitor .wrap { height: 100% !important;
                                         min-height: 0 !important; }

/* 监视器只用于展示，Gradio 的上传遮罩可能遮住画面。 */
#nle_monitor .wrap.full { display: none !important; }
#nle_monitor video { width: 100% !important; height: 100% !important;
                     object-fit: contain; background: #000; }

/* 轨道列表 */
.tl-tracksel label { position: relative; }
.tl-track-x { position: absolute; right: 6px; top: 50%;
              transform: translateY(-50%); width: 16px; height: 16px;
              line-height: 14px; text-align: center; font-size: 13px;
              color: #8a8a92; background: #26262b; border-radius: 4px;
              cursor: pointer; opacity: 0; transition: opacity .15s;
              z-index: 3; }
.tl-tracksel label:hover .tl-track-x { opacity: .85; }
.tl-track-x:hover { color: #fff; background: #b34040; opacity: 1 !important; }
.tl-tracksel-box { background: transparent !important;
                   border: none !important;
                   border-right: 1px solid #232326 !important;
                   border-radius: 0; padding: 0 !important;
                   align-self: stretch; max-height: 100%;
                   flex: 0 0 100px !important; width: 100px !important;
                   min-width: 100px !important;
                   display: flex !important; flex-direction: column;
                   overflow-x: hidden !important; overflow-y: auto !important;
                   gap: 0 !important; }
#tl_container .tl-panel .html-container { padding-left: 0 !important; }
#tl_container .tl-panel .tl-wrap { padding-left: 0 !important; }
.tl-tracksel.block > span, fieldset.tl-tracksel > span {
             display: flex !important; align-items: center;
             height: 32px !important; min-height: 32px !important;
             padding: 0 10px !important; margin: 0 !important;
             font-size: 11px; letter-spacing: .5px; color: #888 !important;
             border-bottom: 1px solid #333; box-sizing: border-box; }
#tl_container .tl-tracksel-box .form { padding: 0 !important;
             display: flex !important; flex-direction: column !important;
             flex: 1 1 auto !important; min-height: 0 !important; }

/* fieldset 与 .tl-tracksel.padded 是同一节点。 */
#tl_container .tl-tracksel.padded, fieldset.tl-tracksel {
             padding: 0 !important;
             display: flex !important; flex-direction: column !important;
             flex: 1 1 auto !important; min-height: 0 !important; }

/* 新轨道按钮随列表滚动。 */
#tl_container .tl-tracksel .wrap { flex: 1 1 auto !important;
             min-height: 0 !important;
             overflow-y: auto !important;
             padding-bottom: 4px !important; }
.tl-tracksel-box button { position: static !important; flex: 0 0 auto !important;
                   background: transparent !important;
                   border: 1px dashed #4a4a4f !important;
                   border-radius: 4px !important;
                   width: 100% !important; height: 32px !important;
                   min-height: 32px !important; margin: 0 !important;
                   color: #888 !important; font-size: 12px !important;
                   justify-content: flex-start !important;
                   padding: 0 6px !important; gap: 4px;
                   white-space: nowrap !important;    }
.tl-tracksel-box button img, .tl-tracksel-box button svg {
                   width: 14px !important; height: 14px !important;
                   flex: 0 0 auto; }
.tl-tracksel-box button:hover { border-color: #777 !important;
                   color: #b9b9bd !important;
                   background: rgba(255,255,255,.03) !important; }
.tl-tracksel label { display: flex !important; align-items: center;
             height: 32px !important; min-height: 32px; padding: 0 10px !important;
             margin: 0 !important; box-sizing: border-box; }
.tl-tracksel-box .tl-tracksel { flex: 1 1 auto; min-height: 0;
                   overflow-y: auto !important; overflow-x: hidden !important; }
.tl-tracksel .wrap { flex-direction: column !important; gap: 4px;
                     flex-wrap: nowrap !important;
                     height: auto; overflow-x: hidden !important;
                     padding: 0 6px !important; }
.tl-tracksel .wrap label { width: 100% !important; flex: 0 0 auto !important; }
.tl-tracksel input[type="radio"] { display: none !important; }
.tl-tracksel .wrap label { border: none; border-radius: 4px;
                     padding: 0 10px !important; cursor: pointer;
                     color: #999; height: 32px; min-height: 32px;
                     box-sizing: border-box; max-width: 100%; width: 100%;
                     overflow: hidden;
                     font-size: 12px; white-space: nowrap !important;
                     display: flex; align-items: center; }
.tl-tracksel .wrap label span { display: block; min-width: 0;
                     overflow: hidden;
                     text-overflow: ellipsis; white-space: nowrap !important; }
.tl-tracksel .wrap label:hover { background: rgba(255,255,255,.03);
                     color: #e8e8ea; }
.tl-tracksel .wrap label:has(input:checked) {
                     background: #2d3138; color: #f0f0f0;
                     font-weight: 400; box-shadow: none; outline: none; }

/* 轨道、框选和悬浮菜单 */
.tl-row { display: flex; gap: 6px; align-items: stretch; margin-top: 4px; }
.tl-head { width: 48px; flex: 0 0 48px; color: #8a8a90; font-size: 11px;
           text-align: center; padding-top: 16px; user-select: none; }
.tl-vp { flex: 1; overflow-x: auto; min-width: 0;
         min-height: 170px; }
.tl-src { background: #202226 !important; }
.tl-edit { background: #17181a !important; }
.tl-sep { width: 10px; }
.tl-ghost { position: absolute; top: 6px; bottom: 6px; border-radius: 4px;
            background: rgba(245,166,35,.3); border: 1px dashed #f5a623;
            pointer-events: none; z-index: 3; }
.tl-marquee { position: absolute; top: 2px; bottom: auto;
            background: rgba(245,166,35,.08);
            border: 1px dashed #f5a623; border-radius: 2px;
            pointer-events: none; z-index: 5; }
.tl-panel { margin-top: 0 !important; margin-left: 0 !important;
            padding-left: 11px !important; padding-right: 11px !important; }
#tl_container .tl-panel .html-container { padding: 0 !important; }

/* Gradio 的 HTML 容器默认相对定位；时间码的定位基准应是整块面板。 */
#tl_container .tl-panel .block { position: static !important; }

/* 限制纵向滚动，缩放仍需 .tl-vp 横向滚动。 */
#tl_container .tl-panel { overflow-y: hidden !important; }
.tl-vp { overflow-y: hidden !important; }
.tl-hover { position: fixed; z-index: 9999; display: none;
            pointer-events: none; background: #111113;
            border: 1px solid rgba(255,255,255,.08); border-radius: 6px; padding: 3px;
            box-shadow: none; }
.tl-hover img { display: block; width: 160px; border-radius: 4px; }
.tl-hover span { display: block; color: #d8d8d8; font-size: 10px;
                 font-family: monospace; text-align: center; padding: 2px; }
.edl-tbl { width: 100%; border-collapse: collapse; font-size: 12px;
           color: #d8d8d8; }
.edl-tbl th { text-align: left; color: #8a8a90; font-weight: 500;
              padding: 4px 8px; border-bottom: 1px solid rgba(255,255,255,.08); }
.edl-tbl td { padding: 4px 8px; }
.edl-del { padding: 0 6px !important; }
.edl-empty { min-height: 8px; }
.tl-menu { position: fixed; z-index: 9999; background: #17181a;
           width: max-content; box-sizing: border-box; overflow: auto;
           max-width: calc(100vw - 8px); max-height: calc(100vh - 8px);
           border: 1px solid rgba(255,255,255,.08); border-radius: 6px; padding: 3px;
           box-shadow: 0 4px 16px rgba(0,0,0,.5); }
.tl-menu-item { padding: 5px 16px; font-size: 12px; color: #e6e6e6;
                cursor: pointer; border-radius: 4px; }
.tl-menu-item:hover { background: #f5a623; color: #1a1204; }
.tl-menu-item.disabled { color: #6a707c; cursor: not-allowed; }
.tl-menu-item.disabled:hover { background: none; }
.tl-srcbar { position: absolute; top: 6px; bottom: 6px; left: 0; right: 0;
             border-radius: 4px; background: #2b3550;
             border: 1px solid rgba(255,255,255,0.25); }
.tl-marker { position: absolute; top: 0; bottom: 0; width: 4px;
             margin-left: -2px; background: #f2c94c; cursor: ew-resize;
             z-index: 6; }
.tl-marker::after { content: ''; position: absolute; left: -5px; right: -5px;
                    top: 0; bottom: 0; }
.tl-marker.tl-mr { background: #4fc98e; }
#nle_monitor { position: relative; }
#nle_monitor:hover .controls { opacity: 1 !important; }
.tl-btn.tl-speed { font-size: 12px; font-weight: 600; padding: 0 6px;
                   min-width: 28px; }

/* 进度条相对 .tl-panel 定位。 */
#tl_container .tl-panel { position: relative !important; }
#tl_container .tl-panel > .tl-prog {
  position: absolute; left: 0; right: 0; bottom: 28px; height: 3px;
  z-index: 5; pointer-events: none;
  background: rgba(255,255,255,.05); border-radius: 0 0 2px 2px;
  overflow: hidden; opacity: 0; transition: opacity .25s; }
#tl_container .tl-panel > .tl-prog.on { opacity: 1; }
.tl-prog .tl-prog-fill { height: 100%; width: 0%;
  background: #f6b34a;
  box-shadow: none;
  border-radius: 2px; transition: width .35s ease; }
.tl-prog.indet .tl-prog-fill { width: 40% !important;
  animation: tl-prog-sweep 1.2s ease-in-out infinite; }
@keyframes tl-prog-sweep {
  0% { transform: translateX(-110%); } 100% { transform: translateX(360%); } }
#nle-tab .generating { border: none !important; box-shadow: none !important;
                       animation: none !important; }
#nle-tab .generating::before, #nle-tab .generating::after {
  display: none !important; }

/* 项目标签栏在空态也保留高度。 */
.task-tabs-bar { margin: 0 !important; padding: 0 !important;
                 min-height: 34px; height: 34px;
                 position: relative; z-index: 10;
                 text-align: left;
                 border-bottom: 1px solid #3a3a3e; }
.task-tabs-bar .html-container { padding: 0 !important; }
.task-tabs { display: flex; gap: 0; margin: 0; padding: 0;
             justify-content: flex-start; align-items: flex-end;
             min-height: 0; height: 100%; }
.task-tabs:empty { display: none; }
.task-tab { height: 32px; min-width: 120px; padding: 0 8px 0 12px;
            box-sizing: border-box; display: inline-flex; align-items: center;
            justify-content: space-between;
            background: transparent; border: none;
            border-right: 1px solid #3a3a3e;
            border-radius: 6px 6px 0 0;
            color: rgba(232,232,234,.6); font-size: 12px;
            cursor: pointer; user-select: none; }
.task-tab:last-child { border-right: none; }
.task-tab:hover { background: #26262a; color: #e8e8ea !important; }
.task-tab.on { background: #2b2d33; color: #fff; font-weight: 600;
               border: 1px solid #333; border-bottom: none;
               border-radius: 6px 6px 0 0;
               box-shadow: inset 0 2px 0 #f5a623, 0 1px 0 #2b2d33; }
.task-x { margin-left: auto; width: 16px; height: 16px; padding: 0;
          display: inline-flex; align-items: center; justify-content: center;
          border-radius: 50%; color: #777;
          transition: all 120ms; }
.task-x svg { width: 9px; height: 9px; display: block; }
.task-x:hover { color: #fff !important;
                background: rgba(255,255,255,.1); }
.task-add { margin-left: 4px; width: 24px; height: 24px; padding: 0;
            display: inline-flex; align-items: center; justify-content: center;
            border-radius: 50%; color: #888; align-self: center;
            cursor: pointer; transition: all 120ms; }
.task-add svg { width: 12px; height: 12px; display: block; }
.task-add:hover { color: #fff !important;
                  background: rgba(255,255,255,.12); }
.task-del-msg { font-size: 13px; color: #d8d8d8; padding: 4px 0 10px; }
"""
