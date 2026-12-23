"""将编辑器脚本和样式组装为 Gradio 使用的 NLE_JS、NLE_CSS。"""

from .clip_gallery import GALLERY_CSS, GALLERY_JS
from .editor_dialog import EDITOR_DIALOG_CSS, EDITOR_DIALOG_JS
from .nle_base_styles import BASE_CSS
from .nle_controls import EDITOR_EVENTS_JS, PROJECT_TABS_JS, TOOLBAR_JS
from .nle_files import FILE_DROP_JS, FILES_JS
from .nle_inspector import INSPECTOR_JS
from .nle_menu import MENU_JS
from .nle_pins import PINS_JS
from .nle_playback import PLAYBACK_JS, TIMECODE_JS
from .nle_processing import PROCESSING_JS
from .nle_settings import SETTINGS_CSS, SETTINGS_JS, SETTINGS_NAV_CSS, WEIGHT_PANEL_CSS
from .nle_shortcuts import SHORTCUT_CSS, SHORTCUT_JS
from .nle_state import STATE_JS
from .nle_timeline import DRAG_JS, TIMELINE_JS, ZOOM_JS
from .nle_workspace_styles import MEDIA_CONTROLS_CSS, THEME_CSS, WORKSPACE_CSS
from .project_ui import PROJECT_CSS, PROJECT_JS
from .settings_hub import HUB_CSS, HUB_JS
from .ui_scale import with_ui_scale
from .workspace_ui import WORKSPACE_JS
from .update_ui import UPDATE_CSS, UPDATE_JS


# 脚本共享编辑器闭包。图钉、片角删除与菜单先于通用拖动处理器接收事件。
_START_JS = r"""
window.NLE = window.NLE || {loop: false, sel: -1, kfSel: -1,
                            selSet: new Set(), curTrack: null,
                            mem: Object.create(null),
                            zoom: 1, undo: [], redo: []};
(function () {
  var settingsOrigin = null;
"""

_JS_PARTS = (
    _START_JS,
    STATE_JS,
    TIMELINE_JS,
    PINS_JS,
    MENU_JS,
    EDITOR_DIALOG_JS,
    PROJECT_JS,
    WORKSPACE_JS,
    GALLERY_JS,
    FILES_JS,
    PROCESSING_JS,
    PROJECT_TABS_JS,
    INSPECTOR_JS,
    HUB_JS,
    SHORTCUT_JS,
    SETTINGS_JS,
    UPDATE_JS,
    PLAYBACK_JS,
    DRAG_JS,
    TOOLBAR_JS,
    ZOOM_JS,
    TIMECODE_JS,
    EDITOR_EVENTS_JS,
    "})();\n",
    FILE_DROP_JS,
)

# 保留级联顺序；缩放转换只对整套样式应用一次。
_CSS_PARTS = (
    BASE_CSS,
    THEME_CSS,
    SETTINGS_CSS,
    WORKSPACE_CSS,
    SETTINGS_NAV_CSS,
    MEDIA_CONTROLS_CSS,
    WEIGHT_PANEL_CSS,
    PROJECT_CSS,
    EDITOR_DIALOG_CSS,
    GALLERY_CSS,
    HUB_CSS,
    SHORTCUT_CSS,
    UPDATE_CSS,
)

NLE_JS, NLE_CSS = with_ui_scale("".join(_JS_PARTS), "".join(_CSS_PARTS))
