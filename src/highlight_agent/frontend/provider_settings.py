import os
import threading
import gradio as gr
from ..agent import config
from .editor_sessions import _local_editor, _model_session


def _write_env(env_name, value):
    """只保存服务商和模型偏好；密钥提交不经过此路径。"""
    env_path = os.path.join(config.ROOT_DIR, ".env")
    lines, done = [], False
    if os.path.exists(env_path):
        with open(env_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip().startswith(env_name + "="):
                    lines.append(f"{env_name}={value}\n")
                    done = True
                else:
                    lines.append(ln)
    if not done:
        lines.append(f"{env_name}={value}\n")
    with open(env_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def _cloud_route(ui, route, shown=True):
    return shown and ui.ROUTE_KEY.get(route) in ("b", "c", "d", "e")


def _key_box(elem_id, visible):
    return gr.Textbox(label="API Key · 回车确认，仅本页有效", elem_id=elem_id,
                      value="", type="password", lines=1, visible=visible, interactive=True,
                      html_attributes=gr.InputHTMLAttributes(autocomplete="off", spellcheck=False,
                                                             autocapitalize="off", autocorrect="off"))


def _expire_page_keys(ui, now):
    while ui._PAGE_KEYS:
        slot = next(iter(ui._PAGE_KEYS))
        if ui._PAGE_KEYS[slot][0] > now:
            break
        del ui._PAGE_KEYS[slot]


def _schedule_key_cleanup(ui, now):
    if ui._PAGE_KEYS and ui._page_key_timer is None:
        delay = next(iter(ui._PAGE_KEYS.values()))[0] - now
        ui._page_key_timer = threading.Timer(delay, ui._sweep_page_keys)
        ui._page_key_timer.daemon = True
        ui._page_key_timer.start()


def _sweep_page_keys(ui):
    with ui._page_key_lock:
        ui._page_key_timer = None
        now = ui.time.monotonic()
        ui._expire_page_keys(now)
        ui._schedule_key_cleanup(now)


def _discard_page_keys(ui, request: gr.Request):
    session = _model_session(request)
    if session:
        with ui._page_key_lock:
            for slot in tuple(ui._PAGE_KEYS):
                if slot[0] == session:
                    del ui._PAGE_KEYS[slot]


def _page_api_key(ui, provider, request):
    from ..advanced.clip_assessment import _provider_key

    if not isinstance(provider, str) or provider not in ui.PROVIDER_LABELS:
        return ''
    session = _model_session(request)
    if session:
        with ui._page_key_lock:
            ui._expire_page_keys(ui.time.monotonic())
            entry = ui._PAGE_KEYS.get((session, provider))
            if entry:
                return entry[1]
    elif request is not None and not _local_editor(request):
        return ''
    return _provider_key(provider)


def _submit_provider_key(ui, text, key, request):
    # 无论成功或拒绝，都清空输入。只给本机同源页面回送固定提示，绝不回送口令或异常。
    session = _model_session(request)
    if not session or len(session) > 256:
        return gr.update(value="", placeholder="请在本机编辑器中输入")
    if not isinstance(key, str) or key not in ui.PROVIDER_LABELS:
        return gr.update(value="", placeholder="请先选择服务商")
    value = text.strip() if isinstance(text, str) else ""
    if not value or len(value) > 4096 or not value.isascii() or not value.isprintable() or ' ' in value:
        return gr.update(value="", placeholder="请输入有效的 API Key")
    with ui._page_key_lock:
        now = ui.time.monotonic()
        ui._expire_page_keys(now)
        slot = (session, key)
        ui._PAGE_KEYS.pop(slot, None)
        if len(ui._PAGE_KEYS) >= ui._PAGE_KEY_LIMIT:
            del ui._PAGE_KEYS[next(iter(ui._PAGE_KEYS))]
        ui._PAGE_KEYS[slot] = (now + ui._PAGE_KEY_TTL, value)
        ui._schedule_key_cleanup(now)
    return gr.update(value="", placeholder="已设置 · 30 分钟 · 未验证")


def update_api_key(ui, text, label, route, shown, request: gr.Request):
    key = ui.PROVIDER_KEYS.get(label) if ui._cloud_route(route, shown) else None
    return ui._submit_provider_key(text, key, request)


def _submit_assess_key(ui, text, key, mode, owner, request: gr.Request):
    return ui._submit_provider_key(text, key if mode == "cloud" and key == owner else None, request)


def _provider_model(ui, owner):
    if not ui.SCENE_LAB and owner == config.current_provider():
        return config.get_model()
    return os.environ.get(f"{owner.upper()}_MODEL") or config.PROVIDERS[owner]['model']


def fetch_models(ui, label, route, shown, request: gr.Request):
    pkey = ui.PROVIDER_KEYS.get(label)
    if not pkey or not ui._cloud_route(route, shown) or not _local_editor(request):
        return gr.skip()
    p = config.PROVIDERS[pkey]
    models = []
    try:
        import httpx
        from ..advanced.clip_assessment import _cloud_settings, _valid_cloud_model

        url, key = _cloud_settings(pkey, p['model'], api_key=ui._page_api_key(pkey, request))
        with httpx.Client(trust_env=False, follow_redirects=False, timeout=10.) as client:
            resp = client.get(url.rstrip('/') + '/models', headers={'Authorization': 'Bearer ' + key})
            resp.raise_for_status()
            data = resp.json()
        models = sorted(m["id"] for m in data.get("data", [])
                        if isinstance(m, dict) and _valid_cloud_model(m.get('id')) and key not in m['id'])
    except Exception:
        pass
    if not models:
        models = [p["model"]]
    ui._MODEL_CACHE[pkey] = models
    cur = ui._provider_model(pkey)
    if cur not in models:
        models = [cur] + list(models)
    return gr.Dropdown(choices=models, value=cur)


def select_model(ui, model_name, provider_label, route="d", shown=True):
    if not ui._cloud_route(route, shown):
        return {"log": gr.skip()}
    from ..advanced.clip_assessment import _valid_cloud_model

    pkey = ui.PROVIDER_KEYS.get(provider_label)
    if not pkey or not _valid_cloud_model(model_name):
        return {"log": "⚠️ 请选择有效的服务商和模型"}
    env_name = f"{pkey.upper()}_MODEL"
    os.environ[env_name] = model_name
    ui._write_env(env_name, model_name)
    return {"log": f"已选模型：{model_name}"}


def switch_provider(ui, label, route, shown, request: gr.Request):
    """高级处理切换服务商只用已有配置与缓存，不请求模型列表。"""
    key = ui.PROVIDER_KEYS.get(label)
    blank = gr.update(value="", placeholder="")
    if not key or not ui._cloud_route(route, shown) or not _local_editor(request):
        return blank, gr.skip(), gr.skip()
    config.set_provider(key)
    ui._write_env("VLM_PROVIDER", key)
    return blank, ui._model_choices(key), f"已选服务商：{ui.PROVIDER_LABELS[key]}"


def _model_choices(ui, owner):
    model = ui._provider_model(owner)
    return gr.update(value=model, choices=list(dict.fromkeys([model, *ui._MODEL_CACHE.get(owner, [])])))
