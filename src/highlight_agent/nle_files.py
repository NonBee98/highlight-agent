"""原片拖放、剪辑表保存、监视器与当前轨道视频下载。"""

FILES_JS = r"""
  // Gradio 显示文件名时可能在扩展名前加空格。
  function nleSrcBase() {
    var el = document.querySelector('#video_src .filename');
    var raw = el ? el.textContent.trim().replace(/\s+\./g, '.') : '';
    return raw.replace(/\.[^.]+$/, '') || 'video';
  }
  function nleSaveName(orig) {
    var base = nleSrcBase();
    if (/compilation/i.test(orig || '')) return base + '_clip.mp4';
    var m = /clip[_-]?(\d+)/i.exec(orig || '');
    if (m) return base + '_clip_' + m[1] + '.mp4';
    return orig;   // 源片/其他：不动
  }

  // 原生另存的服务端消息只追加到日志；同文不同 n 是不同操作，重挂回放不重复记。
  var fileNotices = new Set(), lastFileNotice = '';
  function receiveFileNotice() {
    var box = q('#file_notice textarea, #file_notice input');
    if (!box || !box.value || box.value === lastFileNotice || !q('#trace_log textarea')) return;
    lastFileNotice = box.value;
    var data;
    try { data = JSON.parse(lastFileNotice); } catch (err) { return; }
    if (!data || typeof data.n !== 'string' || !data.n || fileNotices.has(data.n) ||
        typeof data.message !== 'string' || !data.message.trim()) return;
    fileNotices.add(data.n);
    noteFile(data.message);
  }

  // 只在点击时决定保存方式。取消/失败也保留明确结果，不能在回包时重开或改走下载。
  var edlTarget = null, pickingEdl = false;
  async function chooseEdlTarget() {
    if (!window.showSaveFilePicker) return {browser:true};
    pickingEdl = true;
    try {
      return {handle:await window.showSaveFilePicker({
        suggestedName:nleSrcBase() + '_clip.json',
        types:[{description:'剪辑表 JSON', accept:{'application/json':['.json']}}]})};
    } catch (err) {
      noteFile(err.name === 'AbortError' ? '已取消保存剪辑表。' : '剪辑表保存失败，请重试。');
      return null;
    } finally { pickingEdl = false; }
  }
  async function saveEdl(choice, raw) {
    var target = await choice;
    if (!target) return;
    try {
      var payload = JSON.parse(raw);
      delete payload._nonce;  // 防去重尾缀不写入文件
      var text = JSON.stringify(payload, null, 2);
      if (target.browser) {
        var a = document.createElement('a');
        var url = URL.createObjectURL(new Blob([text], {type:'application/json'}));
        setTimeout(function () { URL.revokeObjectURL(url); }, 60000);
        a.href = url;
        a.download = (payload.video || 'export').replace(/\.[^.]+$/, '') + '.json';
        a.click();
        noteFile('剪辑表已交给浏览器下载。');
        return;
      }
      var writer = await target.handle.createWritable();
      await writer.write(text);
      await writer.close();
      noteFile('剪辑表已保存。');
    } catch (err) { noteFile('剪辑表保存失败，请重试。'); }
  }

  function saveMonitorVideo(name, getUrl) {
    // 文件选择器需要用户手势；等用户选完位置再读取视频。
    window.showSaveFilePicker({
      suggestedName: name,
      types: [{description: '视频', accept: {'video/mp4': ['.mp4']}}]
    }).then(async function (handle) {
      var response = await fetch(getUrl());
      var blob = await response.blob();
      var writer = await handle.createWritable();
      await writer.write(blob);
      await writer.close();
    }).catch(function () {});
  }

  function handleMonitorDownload(e) {
    var a = e.target.closest && e.target.closest('a[download]');
    if (a && a.href && !window.showSaveFilePicker && !window.NLE._dlHinted) {
      // 非安全上下文：原生下载放行，日志一次性提示换 localhost
      window.NLE._dlHinted = true;
      noteFile('无法选择保存位置，请用 localhost 打开。');
    }
    if (a && a.href && window.showSaveFilePicker) {
      var nm = nleSaveName(decodeURIComponent(
        (a.getAttribute('download') || a.href.split('/').pop() || 'video.mp4')
          .split('?')[0]) || 'video.mp4');
      e.preventDefault(); e.stopPropagation();
      saveMonitorVideo(nm, function () { return a.href; });
      return true;
    }
    // Gradio 也可能将下载入口渲染为按钮，地址在同一组件的链接里。
    var db = e.target.closest && e.target.closest('button[aria-label="Download"]');
    if (db && window.showSaveFilePicker) {
      var scope = db.closest('#nle_monitor') || document;
      var link2 = scope.querySelector('a.download-link[href]');
      var vurl = link2 ? link2.href
                       : ((scope.querySelector('video') || {}).src || '');
      if (vurl) {
        e.preventDefault(); e.stopPropagation();
        var nm2 = nleSaveName((link2 && link2.getAttribute('download')) ||
          decodeURIComponent(vurl.split('/').pop().split('?')[0]) || 'video.mp4');
        saveMonitorVideo(nm2, function () { return vurl; });
        return true;
      }
    }
    return false;
  }

  document.addEventListener('click', function (e) {
    if (handleMonitorDownload(e)) return;
    var eb = e.target.closest && e.target.closest('#export_btn');
    if (eb && !eb.disabled) {
      if (pickingEdl) { e.preventDefault(); e.stopImmediatePropagation(); return; }
      edlTarget = chooseEdlTarget();  // 同一点击继续交给 Gradio 生成 EDL
    }
  }, true);   // 捕获期：先于 gradio 自身的 click 处理

  // 下载只发送点击时的项目、轨道及边界签名。不借用监视器或上次渲染的 URL。
  var transfer = null;
  function videoAck(status) {
    noteFile(({saved:'所选轨道视频已保存。', sent:'已交给浏览器下载。',
               cancelled:'已取消保存视频。'})[status] || '视频保存失败，请重试。');
  }
  document.addEventListener('click', async function (e) {
    var btn = e.target.closest && e.target.closest('#download_track');
    if (!btn || btn.disabled || transfer || processing()) return;
    var w = wrap(), cuts = w && edlOf(w);
    if (!w || w.dataset.track !== 'edit' || !cuts.length) return;
    var job = transfer = {name:nleSaveName('compilation.mp4'),
        request:scoped(w,{bounds:cuts.map(function (c) {return [c.start,c.end];})})};
    btn.disabled = true;
    try {
      if (window.showSaveFilePicker) job.handle = await window.showSaveFilePicker({
        suggestedName:job.name, types:[{description:'MP4 视频',accept:{'video/mp4':['.mp4']}}]});
    } catch (err) {
      transfer = null; videoAck(err.name === 'AbortError' ? 'cancelled' : 'failed'); return;
    }
    job.rendering = true;
    beginProcessing(w.dataset.taskId);
    push('track_request', job.request);
  });
  window.NLE.receiveVideo = async function (file, request) {
    var job = transfer;
    if (!job || job.request !== request || job.writing) return [];
    job.writing = true;
    try {
      receiveFileNotice();  // .then 可能早于下一次轮询
      if (!file) return [];
      var expected = 'track-' + JSON.parse(request).n + '.mp4';
      var url = new URL(file.url, location.origin);
      if (url.origin !== location.origin || file.orig_name !== expected) throw Error('stale export');
      if (job.handle) {
        var response = await fetch(url, {redirect:'error'});
        if (!response.ok || !response.body) throw Error('video not available');
        await response.body.pipeTo(await job.handle.createWritable());
        videoAck('saved');
      } else {
        var a = document.createElement('a');
        a.href = url.href; a.download = job.name; a.click(); videoAck('sent');
      }
    } catch (err) { videoAck(err.name === 'AbortError' ? 'cancelled' : 'failed'); }
    finally { transfer = null; launchUntil = 0; }
    return [];
  };

  function consumeEdlReply() {
    // 点击和回包一一消费；没有对应点击的旧回包不能触发保存。
    var eo = q('#edl_out textarea, #edl_out input');
    if (eo && eo.value) {
      if (edlTarget) saveEdl(edlTarget, eo.value);
      edlTarget = null;
      eo.value = '';
      eo.dispatchEvent(new Event('input', {bubbles: true}));
    }
  }

  function syncTrackDownload(w, running) {
    var save = q('#download_track'), edlButton = q('#export_btn');
    if (save) {
      save.disabled = !!transfer || running || !edlButton || edlButton.disabled ||
        w.dataset.track !== 'edit' || !q('.tl-clip', w);
      save.classList.toggle('nle-running', !!(transfer && transfer.rendering));
    }
  }
"""

FILE_DROP_JS = r"""
// 拦截文件拖放以阻止浏览器导航，不接管时间轴内的拖动。
(function () {
  function isFileDrag(e) {
    var types = e.dataTransfer ? Array.from(e.dataTransfer.types || []) : [];
    return types.indexOf('Files') >= 0;
  }
  ['dragenter', 'dragover'].forEach(function (t) {
    document.addEventListener(t, function (e) {
      if (!isFileDrag(e)) return;
      e.preventDefault();           // 不 preventDefault 浏览器禁止 drop
      e.stopPropagation();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
    }, true);
  });
  function setFile(inp, file) {
    var dt = new DataTransfer();
    dt.items.add(file);
    inp.files = dt.files;
    inp.dispatchEvent(new Event('change', {bubbles: true}));
  }
  document.addEventListener('drop', function (e) {
    if (!isFileDrag(e)) return;
    e.preventDefault();             // 任何文件 drop 都不许浏览器导航走
    e.stopPropagation();
    var files = e.dataTransfer && e.dataTransfer.files;
    if (!files || !files.length) return;
    var file = files[0];
    // 只处理视频；dragenter 阶段 type 可能为空，按扩展名兜底
    var isVideo = (file.type && file.type.indexOf('video/') === 0) ||
                  /\.(mp4|mov|mkv|avi|webm|m4v|mts|ts)$/i.test(file.name || '');
    if (!isVideo) return;
    var acc = document.querySelector('#vid_acc');
    if (!acc) return;
    var inp = acc.querySelector('input[type=file]');
    if (inp) { setFile(inp, file); return; }
    // 有文件态：gradio 把 input 和 dropzone 都卸载了——先程序化点 ✕
    // 清空（等效用户手动✕再拖入），等空态 input 重渲染后补投
    var clearBtn = Array.from(acc.querySelectorAll('button')).find(
      function (b) { return (b.title || '').toLowerCase() === 'clear'; });
    if (!clearBtn) return;
    clearBtn.click();
    var tries = 0;
    var timer = setInterval(function () {
      var inp2 = acc.querySelector('input[type=file]');
      if (inp2) {
        clearInterval(timer);
        setFile(inp2, file);
      } else if (++tries > 50) {
        clearInterval(timer);         // 10s 未恢复空态则放弃（不卡死）
      }
    }, 200);
  }, true);
})();
"""
