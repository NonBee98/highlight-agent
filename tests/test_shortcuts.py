"""Offline shortcut mapping, preference round-trips, and editor key routing."""
from functools import partial
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from highlight_agent.frontend.nle_controls import EDITOR_EVENTS_JS, TOOLBAR_JS
from highlight_agent.frontend.nle_shortcuts import (
    SHORTCUT_JS, _BINDINGS, _overrides, restore_shortcuts, save_shortcuts, shortcut_panel,
)


class Mapping(unittest.TestCase):
    def test_every_slot_has_a_unique_editable_and_clearable_default(self):
        panel = shortcut_panel()
        self.assertEqual(_overrides({}), {})
        for slot, (_, _, code) in _BINDINGS.items():
            with self.subTest(slot=slot):
                self.assertTrue(code)
                self.assertEqual(panel.count(f'data-bind="{slot}"'), 1)
                self.assertEqual(panel.count(f'data-unbind="{slot}"'), 1)
                self.assertEqual(_overrides({slot: code}), {})
                self.assertEqual(_overrides({slot: ''}), {slot: ''})

    def test_corrupt_or_ambiguous_map_never_shadows_a_default(self):
        for bad in (None, [], {'open': None}, {'open': 'KeyI'}, {'save': 'Mod+KeyW'},
                    {'redo-2': 'Mod+Shift+KeyZ'}, {'play': 'Shift'}, {'open': 'KeyQ', 'play': 'KeyQ'},
                    {'__proto__': 'KeyU'}, {'open': ['KeyU']}, {'open': 'arbitrary text'}):
            with self.subTest(bad=bad):
                self.assertEqual(json.loads(restore_shortcuts({'shortcuts': bad})), [0, {}])
        swapped = {'open': 'KeyI', 'import': 'KeyO'}
        self.assertEqual(_overrides(swapped), swapped)


@unittest.skipUnless(find_spec('gradio'), 'requires Gradio')
class ShortcutPreferences(unittest.TestCase):
    def setUp(self):
        from highlight_agent.frontend import editor_preferences as prefs
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / '.ui_settings.json'
        self.ui = SimpleNamespace(_SETTINGS_FILE=self.path, _SETTINGS_LOCK=threading.Lock())
        for name in ('_save_settings', '_load_settings', '_read_settings'):
            setattr(self.ui, name, partial(getattr(prefs, name), self.ui))
        self.warning = self.enterContext(patch.object(prefs.gr, 'Warning'))

    def test_sparse_snapshot_reset_and_late_reply(self):
        self.assertTrue(self.ui._save_settings({'undo_limit': 27}))
        changes = {'redo-2': '', 'open': 'Shift+KeyQ', 'next': 'Alt+KeyJ'}
        reply, n = save_shortcuts(self.ui, json.dumps([2, changes]), 0)
        self.assertEqual(json.loads(reply), [2, changes])
        _, n = save_shortcuts(self.ui, '[1, {}]', n)
        self.assertEqual(n, 2)
        self.assertEqual(json.loads(restore_shortcuts(self.ui._load_settings())), [0, changes])
        reply, n = save_shortcuts(self.ui, '[3, {}]', n)
        self.assertEqual(json.loads(reply), [3, {}])
        self.assertEqual(self.ui._read_settings(), {'undo_limit': 27, 'shortcuts': {}})
        self.warning.assert_not_called()

    def test_reject_unknown_data_and_roll_back_when_disk_is_unwritable(self):
        for raw in (None, 'not json', '[true, {}]', '[2, {"play":"KeyI"}]', '[4, {"other":"abc"}]', 'x' * 2049):
            _, n = save_shortcuts(self.ui, raw, 0)
            self.assertEqual(n, 0)
            self.assertFalse(self.path.exists())
        self.ui._save_settings({'shortcuts': {'open': 'KeyU'}})
        with patch('highlight_agent.frontend.editor_preferences.os.replace', side_effect=PermissionError):
            reply, n = save_shortcuts(self.ui, '[3, {}]', 0)
        self.assertEqual(json.loads(reply), [3, {'open': 'KeyU'}])
        self.assertEqual(n, 3)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])


@unittest.skipUnless(shutil.which('node'), 'requires Node.js')
class KeyboardEvents(unittest.TestCase):
    def run_js(self, checks):
        program = _HARNESS + SHORTCUT_JS + TOOLBAR_JS + EDITOR_EVENTS_JS + checks
        result = subprocess.run(['node', '-'], input=program, capture_output=True, timeout=12,
                                encoding='utf-8', text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_default_bindings_exact_modifiers_and_repeat(self):
        self.run_js(r'''
        for (const ctrl of [{ctrlKey:true},{metaKey:true}]) {
          key('KeyS',ctrl); key('KeyZ',ctrl); key('KeyY',ctrl); key('KeyZ',{...ctrl, shiftKey:true});
          assert.deepEqual(calls.splice(0),['save','undo','redo','redo']);
          assert(!key('KeyA',ctrl)); timelineHover='task|ed'; key('KeyA',ctrl); timelineHover='';
          assert.deepEqual(calls.splice(0),['all']);
          for (const code of ['KeyW','KeyL','KeyO','KeyT','KeyR','KeyF','ArrowRight','Equal']) assert(!key(code,ctrl));
        }
        key('ArrowLeft'); key('ArrowRight'); key('ArrowLeft',{shiftKey:true}); key('ArrowRight',{shiftKey:true});
        key('Space'); key('Space',{repeat:true}); key('Delete'); key('Backspace'); key('KeyP');
        assert.deepEqual(calls.splice(0),[-1,1,'step-1','step1','play','del','del','pin']);
        key('KeyL'); key('BracketRight'); key('BracketRight'); key('BracketLeft'); key('Backslash');
        assert.deepEqual(calls.splice(0),[2,3,3,2,1]);
        ''')

    def test_inputs_overlays_busy_composition_and_hot_reload(self):
        self.run_js(r'''
        timelineClick='task|ed';
        for (const target of [{tagName:'INPUT'},{tagName:'TEXTAREA'},{tagName:'SELECT'},{isContentEditable:true}]) {
          document.activeElement=target;
          for (const code of ['Space','ArrowRight','Delete','KeyO','KeyI','KeyL']) assert(!key(code));
          assert(!key('KeyA',{ctrlKey:true})); assert(!key('KeyZ',{metaKey:true}));
          document.activeElement=body; assert(!key('Delete',{target}));
        }
        for (const props of [{keyCode:229},{isComposing:true},{defaultPrevented:true},
            {getModifierState:k=>k==='AltGraph'},{metaKey:true,ctrlKey:true},{altKey:true,ctrlKey:true}]) {
          key('Delete',props); key('ArrowLeft',props); key('KeyO',props);
        }
        document.activeElement={closest:s=>s.includes('button')}; assert(!key('Space')); document.activeElement=body;
        for (const toggle of [v=>menuEl=v,v=>projectOp=v,v=>restorePending=v,v=>drag=v,v=>locked=v,v=>popup=v]) {
          toggle({}); key('Delete'); key('KeyI'); key('ArrowLeft'); key('KeyS',{ctrlKey:true}); toggle(null);
        }
        assert.deepEqual(calls,[]);
        bridge.value=JSON.stringify([0,{play:'KeyK',open:'',next:'Alt+KeyJ','del-2':''}]);shortcuts.sync();
        key('KeyK');key('Space');key('KeyO');key('Backspace');key('ArrowRight');key('KeyJ',{altKey:true});
        assert.deepEqual(calls,['play',1]);
        ''')


_HARNESS = r'''
const assert=require('node:assert/strict'),calls=[],body={},bridge={value:'[0,{}]'};
const window={NLE:{},addEventListener(){}},document={activeElement:body,addEventListener(){}};
const track={dataset:{taskId:'task',trackId:'ed'}},video={playbackRate:1};
const wrap=()=>track,dur=()=>10,vid=()=>video,qa=()=>[],setInterval=()=>{},pendingUploads=[];
const timelineZone=()=>'',selectAllClips=()=>{calls.push('all');return true;};
let timelineHover='',timelineClick='',projectOp,restorePending,editorDialog,drag,menuEl,popup,locked;
const settingsHub={key(){}},stepSettingRadio=()=>{},editingLocked=()=>locked,processing=()=>locked;
const doUndo=()=>calls.push('undo'),doRedo=()=>calls.push('redo'),secStep=d=>calls.push(d);
const delSet=()=>calls.push('del'),togglePlayback=()=>calls.push('play');
const frameCommand=(w,c)=>calls.push(c.op+(c.offset||'')),setSpeedLabel=(b,n)=>calls.push(n);
const button={classList:{remove(){}}};
function q(s) {
  if (s.startsWith('#shortcut_value')) return bridge;
  if (s==='.tl-wrap') return track;
  if (s.startsWith('.pop-wrap')) return popup;
  if (s==='#save_project'||s==='#open_project')return {click(){calls.push(s.slice(1,5))}};
  if (s.startsWith('.tl-btn')) return button;
  return null;
}
function key(code,props={}) {
  let used=false;
  handleEditorKey({target:document.activeElement,code,...props,preventDefault(){used=true;},stopImmediatePropagation(){}});
  return used;
}
'''
