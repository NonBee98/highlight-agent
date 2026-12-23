"""切片信息卡：单片评估、物理属性回填与手动修改。"""

INSPECTOR_JS = r"""
  function validBounds(clip) {
    return clip && Number.isFinite(clip.start) && clip.start >= 0
      && Number.isFinite(clip.end) && clip.end > clip.start;
  }
  function physicalLine(p) {
    return p && '【固定属性】模糊程度：' + p.blur + ' · 画面运动：' + p.motion + ' · 镜头抖动：' + p.shake;
  }
  // 确认期间基础信息可能重挂整条时间轴。比较实际目标，不持有旧 DOM，也不把自动测量当成编辑。
  function dialogTarget(w) {
    if (!w || !w.dataset.taskId || !w.dataset.trackId) return '';
    var d = w.dataset, v = vid(), clips;
    try { clips = JSON.parse(q('.tl-data', w).textContent); } catch (e) { return ''; }
    if (!Array.isArray(clips) || !clips.every(validBounds)) return '';
    return JSON.stringify([d.taskId, d.trackId, d.track, d.trackIds, d.duration, d.fps, d.preview,
      v && v.currentSrc, v && v.src, recentEdit, selection(), kfOf(w), qa('.tl-pin', w).map(b => b.dataset.at),
      clips.map(function ({physical, reason, description, ...clip}) {
        var line = physicalLine(physical), a = manualBody(reason, line).trim(), b = manualBody(description, line).trim();
        return [clip, a && b && a !== b ? a + '\n' + b : b || a];
      })]);
  }
  function cardMatches(w, idx, clip, card) {
    return card && validBounds(clip) && w.dataset.track === 'edit'
        && w.dataset.taskId && w.dataset.trackId && card.dataset.idx === String(idx)
        && card.dataset.taskId === w.dataset.taskId && card.dataset.trackId === w.dataset.trackId
        && card.dataset.start && card.dataset.end
        && +card.dataset.start === clip.start && +card.dataset.end === clip.end;
  }
  function clipForm(w, idx, clip, source) {
    var card = q('#clip_info table.ci-tbl'), desc = q('#clip_info #ci_desc');
    if (!desc || !cardMatches(w, idx, clip, card)) return null;
    var fields = qa('select.ci-in.ci-tag[data-field]', card);
    var dims = qa('select.ci-in.ci-dim[data-dim]', card);
    var levels = qa('select.ci-in.ci-grade[data-grade]', card);
    if (source && source !== desc && !fields.includes(source)
        && !dims.includes(source) && !levels.includes(source)) return null;
    var tags = {}, scores = {};
    fields.forEach(function (el) { if (!el.disabled) tags[el.dataset.field] = el.value; });
    if (card.dataset.ratings === 'grades') {
      var grades = {}, keys = ['综合','完整性','主体可辨度','信息价值','画面表现'];
      levels.forEach(function (el) { if (!el.disabled) grades[el.dataset.grade] = el.value; });
      if (dims.length || levels.length !== keys.length || !keys.every(function (k) {
        return ['', '差', '比较差', '中等', '良好', '非常好'].includes(grades[k]);
      })) return null;
      return {tags: tags, grades: grades, desc: desc.value};
    }
    dims.forEach(function (el) { scores[el.dataset.dim] = Number(el.value); });  // 空档为 0
    return {tags: tags, scores: scores, desc: desc.value};
  }
  function hasAssessment(clip) {
    // 标题、空标签、手动片的四个 0 都不是已有评估；单个非空字段就要保护。
    return String(clip.description || clip.desc || '').trim() || String(clip.reason || '').trim()
      || Object.values(clip.grades || {}).some(Boolean)
      || clip.score > 0 || Object.values(clip.scores || {}).some(function (v) { return v > 0; })
      || Object.values(clip.tags || {}).some(function (v) { return typeof v === 'string' && v.trim(); });
  }
  function canAssess(w, idx, clip) {
    var set = window.NLE.selSet, cfg = q('#assess_cfg_btn');
    // 框选单片只有 selSet，sel 保持 -1；弹窗前后按同一份选区判定。
    return w.dataset.track === 'edit' && w.dataset.taskId && w.dataset.trackId
        && set.size === 1 && set.has(idx) && (window.NLE.sel === -1 || window.NLE.sel === idx)
        && validBounds(clip) && !frameWritePending()
        && cfg && !cfg.disabled && !processing();
  }
  function assessClip(w, idx, clip) {
    var latest = edlOf(w)?.[idx];
    if (editorDialog || projectOp || restorePending || !canAssess(w, idx, latest)
        || latest.start !== clip.start || latest.end !== clip.end
        || !q('#clip_assess textarea, #clip_assess input')) return;
    clip = latest;
    // 若输入框还没失焦，检查当前值；不能把刚才选中的另一片的信息卡当作本片。
    var form = clipForm(w, idx, clip);
    var hasContent = hasAssessment(clip) || pendingCardEdits.has(idx) || (form && hasAssessment(form));
    var scene = clip.physical || clip.grades || (form && form.grades);
    if (!hasContent) return submit(w);
    var target = dialogTarget(w);
    function fields(values, piece) {
      return values && JSON.stringify({...values, desc: manualBody(values.desc, physicalLine(piece.physical))});
    }
    var original = fields(form, clip);
    showEditorDialog({title:'重新评估切片 #' + (idx + 1) + '？', accept:'重新评估',
      message:scene ? '将替换分类和描述，保留物理标签和评分。'
                    : '将替换分类、评分和描述。'}, function (ok) {
      if (!ok) return;
      var live = wrap(), current = live && edlOf(live)?.[idx];
      if (!target || target !== dialogTarget(live) || projectOp || restorePending
          || editingLocked() || !canAssess(live, idx, current) || !q('#clip_assess textarea, #clip_assess input')
          || (form && original !== fields(clipForm(live, idx, current), current))) return;
      submit(live);
    });
    function submit(w) {
      // 不提交视频路径、不依赖 tl_idx，精确边界取自 EDL，撤销快照仅由成功回包提供。
      lastAssessTask = w.dataset.taskId;
      beginProcessing(lastAssessTask);
      push('clip_assess', scoped(w, {idx: idx, start: clip.start, end: clip.end}));
    }
  }

  // 所有编辑轨共用：剪点稳定后异步核对。只上报边界，不上传媒体路径或测量结果。
  var manualView = {}, manualMarks = new Set(), manualFill = new WeakMap();
  function infoPiece(c) {
    return validBounds(c) && ['manual', 'preprocess', 'scene', 'ai'].includes(c.source);
  }
  function measured(c) {
    return c.physical && ['blur','motion','shake'].every(k => ['低','中','高','未知'].includes(c.physical[k]));
  }
  // 仅标记本次请求缺测的片，不向 EDL、表单或历史写入临时状态。
  function paintManual(w, edl, missing) {
    if (!missing && !manualMarks.size) return;
    var next = new Set(), S = window.NLE;
    if (missing) {
      qa('.tl-clip', w).forEach(function (el) {
        var d = el.dataset, i = Number(d.idx);
        if (missing.has(i) && d.idx === String(i) && d.start && d.end
            && +d.start === edl[i].start && +d.end === edl[i].end) next.add(el);
      });
      // galleryTick 已按当前轨与精确边界对齐按钮，复用节点时 idx 也会改变。
      qa('#clip_gallery .gallery-item').forEach(function (el) {
        var i = Number(el.dataset.idx);
        if (missing.has(i) && el.dataset.idx === String(i)) next.add(el);
      });
      var card = q('#clip_info table.ci-tbl');
      if (S.selSet.size === 1 && S.selSet.has(S.sel) && missing.has(S.sel)
          && cardMatches(w, S.sel, edl[S.sel], card)) next.add(card);
    }
    manualMarks.forEach(el => { if (!next.has(el)) delete el.dataset.analyzing; });
    next.forEach(el => { if (el.dataset.analyzing !== '1') el.dataset.analyzing = '1'; });
    manualMarks = next;
  }
  function manualTick(w, v, edl, busy) {
    if (busy || restorePending || !w || w.dataset.track !== 'edit' || !w.dataset.taskId || !w.dataset.trackId
        || !Array.isArray(edl) || !edl.length || !q('#manual_probe textarea, #manual_probe input')) {
      manualView = {}; paintManual(); return;
    }
    var now = Date.now(), S = window.NLE, media = v && (v.currentSrc || v.src);
    var node = q('.tl-data', w), raw = node && node.textContent;
    if (raw !== manualView.raw || S.curTrack !== manualView.track || media !== manualView.media) {
      var bounds = edl.every(infoPiece) ? edl.map(c => [c.start, c.end]) : null;
      var key = bounds && JSON.stringify([w.dataset.taskId, w.dataset.trackId, media, bounds,
        edl.map(c => [c.source, c.seg_ids])]);
      var missing = new Set();
      if (key) edl.forEach((c, i) => { if (!measured(c)) missing.add(i); });
      // 保留整轨后台校验；单片由有值变缺测也要重排。改描述不续期、不重发。
      if (key !== manualView.key || Array.from(missing).some(i => !manualView.missing.has(i)))
        manualView = {key, bounds, due: key ? now + 300 : 0};
      Object.assign(manualView, {raw, track: S.curTrack, media, missing});
    }
    var job = manualView;
    if (job.due && now >= job.due && !projectOp) {
      job.due = 0;
      var payload = scoped(w, {bounds: job.bounds});
      job.n = bridgeSeq; job.deadline = now + 120000;
      push('manual_probe', payload);
    }
    if (job.n && job.missing.size) {
      var box = q('#manual_ready textarea, #manual_ready input'), reply;
      // 正常回包仍是 UUID；仅处理当前请求的失败。断连、丢包或过期提交有最长等待期。
      if (box && box.value && box.value.startsWith('{')) {
        try { reply = JSON.parse(box.value); } catch (_) {}
      }
      if (now >= job.deadline || (reply && reply.failed === true && reply.n === job.n
          && reply.task_id === w.dataset.taskId && reply.track_id === w.dataset.trackId)) job.n = 0;
    }
    var waiting = job.n || (job.due && !projectOp);
    paintManual(w, edl, waiting && job.missing.size ? job.missing : null);
    var clip = edl[S.sel];
    if (S.selSet.size === 1 && S.selSet.has(S.sel) && infoPiece(clip) && measured(clip))
      syncManualCard(w, S.sel, clip);
  }

  function cardIdentity(card) {
    var {taskId, trackId, idx, start, end, ratings} = card.dataset;
    return JSON.stringify([taskId, trackId, idx, start, end, ratings]);
  }
  function manualBody(text, line) {
    return String(text || '').split(/\r?\n/).filter(part => part.trim() !== line).join('\n').replace(/\n+$/, '');
  }
  function syncManualCard(w, idx, clip) {
    var card = q('#clip_info table.ci-tbl'), desc = q('#clip_info #ci_desc'), p = clip.physical;
    if (!desc || !cardMatches(w, idx, clip, card) || card.dataset.ratings !== 'grades') return;
    ['blur','motion','shake'].forEach(function (key) {
      var td = q('.ci-physical[data-physical="' + key + '"] td', card);
      if (!td) return;
      if (td.dataset.level !== p[key]) td.dataset.level = p[key];
      // 保留条形指示器 span，只改它后面的文本节点。
      if (!td.lastChild) td.textContent = p[key];
      else if (td.lastChild.nodeType === 3 && td.lastChild.nodeValue !== p[key]) td.lastChild.nodeValue = p[key];
    });
    if (clip.source === 'preprocess' || document.activeElement === desc) return;
    var line = physicalLine(p);
    var prior = manualFill.get(desc), scope = cardIdentity(card);
    if (prior && prior.scope !== scope) prior = null;
    if (prior && prior.line === line && prior.value === desc.value) return;
    var body = manualBody(desc.value, line);
    if (prior && prior.line !== line) body = manualBody(body, prior.line);
    // 失焦到手编回包期间仍可能是草稿；只给服务端已确认的原文补行。
    if (desc.value !== desc.defaultValue) {
      var reason = manualBody(clip.reason, line).trim(), saved = manualBody(clip.description, line).trim();
      if (body.trim() !== (reason && saved && reason !== saved ? reason + '\n' + saved : saved || reason)) return;
    }
    var value = (body ? body + '\n' : '') + line;
    manualFill.set(desc, {scope, line, value});
    if (desc.value !== value) {
      var start = desc.selectionStart, end = desc.selectionEnd, direction = desc.selectionDirection;
      desc.value = value;
      if (desc.setSelectionRange) desc.setSelectionRange(start, end, direction);
    }
  }
  // Gradio 原位换表时会复用 dirty 控件；HTML 默认值已变，当前值却可能仍在旧索引。
  // 只看卡片内容：普通手编只回写时间轴，禁用控件、总分预览也不是服务端换表。

  var cardHost, cardScope, localTotal;
  function syncClipCard(changes) {
    var card = q('#clip_info table.ci-tbl'), desc = q('#clip_info #ci_desc');
    if (!card || !desc) return;
    var total = q('.ci-assess-total', card);
    if (changes && !changes.some(function (m) {
      if (m.target === total && total.textContent === localTotal) return false;
      var el = m.target.nodeType === 3 ? m.target.parentElement : m.target;
      if (el && el.closest && el.closest('.ci-physical')) return false;  // 固定行不是换表
      return card.contains(m.target) || desc.contains(m.target)
        || Array.from(m.addedNodes).some(function (node) { return node.contains(card) || node.contains(desc); });
    })) return;
    historyCard = null;
    qa('select.ci-in', card).forEach(function (el) {
      var marked = q('option[selected]', el);
      if (marked && el.value !== marked.value) el.value = marked.value;
    });
    var scope = cardIdentity(card);
    if (scope !== cardScope && cardHost) cardHost.scrollTop = 0;
    if ((scope !== cardScope || document.activeElement !== desc) && desc.value !== desc.defaultValue)
      desc.value = desc.defaultValue;
    cardScope = scope;
  }
  var cardObserver = typeof MutationObserver === 'function' ? new MutationObserver(syncClipCard) : null;
  function watchClipInfo() {
    var host = q('#clip_info');
    if (host === cardHost) return;
    cardObserver.disconnect();
    cardHost = host;
    if (!host) return;
    var card = q('#clip_info table.ci-tbl');
    cardScope = card && cardIdentity(card);
    cardObserver.observe(host, {subtree: true, childList: true, characterData: true,
      attributeFilter: ['selected','value','data-field','data-dim','data-grade','data-ratings','data-task-id','data-track-id',
                        'data-idx','data-start','data-end']});
  }
  if (cardObserver) {
    watchClipInfo();
    setInterval(watchClipInfo, 500);  // 组件整体重挂才换监听，不轮询或回填表单值
  }
  // 服务端负责总分、撤销快照和场景换表。这里只预览，不改 .tl-data 或重绘卡片。
  function previewTotal(scores) {
    if (!scores) return;
    var label = q('.ci-assess-total', q('#clip_info table.ci-tbl'));
    if (!label) return;
    var values = Object.values(scores), sum = values.reduce(function (a, b) { return a + b; }, 0);
    // 四个整数的均值小数只有 .00/.25/.50/.75；按 Python round(..., 1) 舍入到偶数。
    localTotal = '总分 ' + (values.includes(0) ? '—'
      : (Math.floor(sum / 4) + [0, 0.2, 0.5, 0.8][sum % 4]).toFixed(1));
    if (label.textContent !== localTotal) label.textContent = localTotal;
  }
  document.addEventListener('change', function (e) {
    var inEl = e.target.closest && e.target.closest('#clip_info .ci-in');
    // 表单在写队列回包后才记历史，不能丢弃图钉操作期间失焦的草稿。
    if (!inEl || inEl.disabled || ((processing() || window.NLE.busy) && ownsProcessing())) return;
    var w = wrap(), S = window.NLE, idx = S.sel;
    if (!w || idx < 0 || S.selSet.size !== 1 || !S.selSet.has(idx)) return;
    var clip = edlOf(w)[idx], form = clipForm(w, idx, clip, inEl);
    if (!form || !Object.hasOwn(form.tags, 'scene_type')) return;
    if (!form.grades && (Object.keys(form.scores).length !== 4
        || !['event', 'emotion', 'visual', 'completeness'].every(function (key) {
          var v = form.scores[key];
          return Number.isInteger(v) && v >= 0 && v <= 10;
        }))) return;
    historyCard = null;
    previewTotal(form.scores);
    if (hasAssessment(form)) pendingCardEdits.add(idx);
    else pendingCardEdits.delete(idx);
    // tl_html 回写会替换整个视口；保存手编时的位置，等新轨道恢复宽度再还原。
    var vp = q('.tl-vp', w);
    editScrollLeft = vp ? vp.scrollLeft : 0;
    push('clip_edit', scoped(w, {idx: idx, start: clip.start, end: clip.end, ...form}));
  });
"""
