"""Shared editing workspace. Splitter overrides are final viewport CSS pixels."""

DESKTOP_CSS = """
/* Keep the timeline's JS reference for tick density and the playhead. Let the
   workspace itself follow the available CSS viewport, not browser chrome. */
#nle-tab {
  --ha-mark-scale: var(--nle-ui, 1);
  --ha-edge: clamp(6px, 1.3dvh, 14px);
  --ha-gutter: clamp(14px, 1vw, 18px);
  --ha-row-gap: clamp(7px, .6vw, 12px);
  padding: var(--ha-edge); min-width: 0 !important;
}
#nle-tab #main_row {
  --nle-ui: 1; --ha-control: clamp(30px, 4.3dvh, 38px);
  --ha-section: clamp(4px, 1.5dvh - 6px, 10px);
  --ha-inset: clamp(6px, .6vw, 10px);
  --ha-text: clamp(13px, .96vw, 15px);
  font: 14px/1.45 system-ui, 'PingFang SC', 'Microsoft YaHei UI', sans-serif;
  min-height: 0 !important; gap: var(--ha-gutter) !important;
}
@media (min-width: 900px) {
  #nle-tab #main_row {
    height: calc(100dvh - 2 * var(--ha-edge)); flex-wrap: nowrap !important;
  }
  #nle-tab #main_row .nle-side {
    flex: 0 0 var(--ha-left-size, clamp(205px, 17vw, 288px)) !important;
    height: 100% !important;
  }
  #nle-tab #main_row .nle-side:has(> #clip_info) {
    flex-basis: var(--ha-right-size, clamp(242px, 20.25vw, 338px)) !important;
  }
  #nle-tab #main_row .nle-center {
    order: 0; flex: 1 1 0 !important; height: 100% !important;
  }
}
/* One continuous rail on each side. Separate sections by a hairline, not a
   stack of outlined cards. Leave focus, selected and busy states intact. */
#nle-tab #main_row .nle-side {
  background: var(--studio-surface); border: 1px solid #2c3138; border-radius: 8px;
  padding: var(--ha-inset); gap: var(--ha-section) !important; min-width: 0 !important;
}
#nle-tab #main_row .nle-side:has(> #clip_gallery) {
  gap: var(--ha-section) !important;
  grid-template-rows: repeat(3,max-content) minmax(70px,1fr) repeat(4,max-content);
}
#nle-tab #main_row .nle-side > :is(.side-box, #vid_acc, #clip_info, #log_acc),
#nle-tab #main_row #clip_gallery .gallery-panel {
  border: 0 !important; border-radius: 0 !important; padding: 0 !important;
  background: transparent !important;
}
#nle-tab #main_row .nle-side:has(> #clip_gallery) > :is(.side-box, #vid_acc) {
  padding: 0 0 var(--ha-section) !important; border-bottom: 1px solid #30353d !important;
}
#nle-tab #main_row .nle-side:has(> #clip_info) {
  display: flex !important; flex-direction: column !important; padding-inline: 0;
}
#nle-tab #main_row .nle-side:has(> #clip_info) > :is(#clip_info, #log_acc) {
  padding-inline: var(--ha-inset) !important;
}
#nle-tab #main_row :is(.side-box .md strong, .ci-title, #vid_acc > .label-wrap span,
                        #log_acc > .label-wrap span, .gallery-head) {
  font-size: clamp(13px, 1vw, 15px) !important; font-weight: 550 !important;
  letter-spacing: 0; color: var(--studio-text) !important;
}
#nle-tab #main_row #vid_acc #video_src:has(tr.file) {
  --upload-height: clamp(46px, 7dvh, 64px); --finish-media: 26px; --media-gap: 6px;
}
#nle-tab #main_row :is(#prep_row, #route_row) {
  --field-height: var(--ha-control); gap: 6px !important; margin-top: 3px !important;
}
#nle-tab #main_row :is(#prep_cfg_btn, #route_cfg_btn) {
  flex-basis: var(--ha-control) !important; min-width: var(--ha-control) !important;
}
#nle-tab #main_row .side-box button.btn-run { margin-top: 5px !important; }
#nle-tab #main_row .nle-side:has(> #clip_gallery) button:is(.btn-run, #render_btn, #export_btn,
    #download_track, #save_project, #open_project, #assess_cfg_btn) {
  height: var(--ha-control) !important; min-height: var(--ha-control) !important;
  font-family: inherit !important; font-weight: 500 !important; font-size: var(--ha-text) !important;
  padding-inline: 3px !important; gap: 4px; flex-wrap: nowrap !important; border-radius: 5px !important;
}
#nle-tab #main_row #output_row, #nle-tab #main_row .project-actions { gap: 6px !important; }
#nle-tab #main_row #clip_gallery .gallery-head { margin: 0 0 5px; }
#nle-tab #main_row #clip_gallery .gallery-grid { gap: 5px; }
:where(#nle-tab) {
  @container gallery (min-height: 220px) {
    #main_row #clip_gallery .gallery-head { display: flex; }
  }
}

/* Size only the outer Group (Gradio can repeat the id). The inner viewport
   gets what remains after frame 10, tabs 34, tools 36, panel 22 and wrap 12.
   At 240px this leaves room for ruler, pins, clip and horizontal scrollbar. */
#nle-tab #main_row .nle-center { min-width: 0 !important; gap: var(--ha-row-gap) !important; }
#main_row .nle-center > #tl_container {
  --ha-strip: var(--ha-timeline-size, clamp(244px, 34dvh, 328px));
  flex: none !important; height: var(--ha-strip) !important; padding: 4px !important;
}
#main_row #tl_container { gap: 0 !important; }
#main_row #tl_container > *, #main_row #monitor_wrap, #main_row .tl-panel > .block { min-width: 0 !important; }
#main_row #tl_container .tl-panel { flex-wrap: nowrap !important; }
#main_row #tl_container .tl-wrap { padding-block: 4px 8px; }
#main_row #tl_container .tl-vp { height: calc(var(--ha-strip) - 114px); min-height: 0; }
#main_row #tl_container .tl-track { min-height: 72px; }
#main_row #tl_container .tl-tracksel .wrap { gap: 3px; padding-bottom: 2px !important; }
#main_row #tl_container .tl-tracksel .wrap :is(label, button) {
  height: clamp(27px, var(--ha-strip) / 9, 32px) !important; min-height: 27px !important;
}
#main_row #tl_container .tl-toolbar {
  margin: 0; overflow-x: auto; scrollbar-width: thin; gap: 2px; padding-inline: 5px;
}
#main_row #tl_container .tl-toolbar .tl-btn:not(.tl-speed) {
  flex: 0 1 32px; min-width: 22px; height: 28px;
}
#main_row #tl_container .tl-tick span { font-size: calc(11px * var(--ha-mark-scale)); }
#main_row #tl_container .tl-playhead { width: calc(2px * var(--ha-mark-scale)); }
#main_row #tl_container .tl-label, #main_row #tl_container .nle-tc2 { font-size: var(--ha-text); }

/* Preserve the accordion and textarea scroll containers. Let the description
   grow into the available space instead of reserving a fixed 150px for it. */
#nle-tab #main_row #clip_info:has(.ci-tbl) {
  flex-basis: clamp(438px, 68%, 574px) !important; --finish-info: clamp(26px, 3.6dvh, 32px);
}
#nle-tab #main_row #clip_info .ci-summary { margin: 5px 0 7px; padding-bottom: 7px; column-gap: 6px; }
#nle-tab #main_row #clip_info .ci-summary .ci-v { font-size: clamp(12px, .96vw, 15px); }
#nle-tab #main_row #clip_info table[data-ratings] tr.ci-physical { grid-template-rows: clamp(20px, 3dvh, 26px); }
#nle-tab #main_row #clip_info .ci-desc #ci_desc { height: auto; min-height: 68px; }
#nle-tab #main_row #log_acc {
  border-top: 1px solid var(--studio-edge) !important; padding-top: var(--ha-section) !important;
}
#nle-tab #main_row #trace_log textarea { font-size: clamp(12px, .9vw, 14px) !important; padding: 8px !important; }
"""