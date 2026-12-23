"""Real local stores, page leases and editor snapshots. No network, models or GPU."""
import asyncio
import copy
from importlib.util import find_spec
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from highlight_agent.workspace_store import InUse, Tree, check_user_folder, sweep


class RecoveryDialog(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'requires Node.js')
    def test_fresh_document_claims_only_idle_browser_slot_and_starts_blank_after_clear(self):
        from highlight_agent.frontend.workspace_ui import WORKSPACE_JS
        script = r'''
        const assert = require('node:assert/strict'), vm = require('node:vm');
        const crypto = require('node:crypto').webcrypto, locks = new Set(), drafts = new Set();
        const entries = new Map();
        const localStorage = {
          get length(){return entries.size;}, key:i=>Array.from(entries.keys())[i],
          getItem:k=>entries.get(k), setItem:(k,v)=>entries.set(k,v), removeItem:k=>entries.delete(k)
        };
        const navigator = {locks:{async request(name,opts,fn){
          if (locks.has(name)) return fn(null);
          locks.add(name);
          try { return await fn({name}); } finally { locks.delete(name); }
        }}, sendBeacon(){return true;}};
        const next = ()=>new Promise(resolve=>setImmediate(resolve));
        async function page(){
          let session, tick, now=5000, prompts=0, adds=0, attached=false;
          const events={}, w={dataset:{}}, NLE={mem:{},mounted:w};
          const fetch=async(url,opts)=>{
            const cmd=JSON.parse(opts.body);let data={};
            if(cmd.action==='attach'){
              attached=true;
              data.offer=drafts.has(cmd.secret)?{ticket:'ok',saved:1}:null;
            }
            if(cmd.action==='save'){
              drafts.add(session);data={saved:true,cleared:false};
            }
            if(cmd.action==='empty') {drafts.delete(session);data={cleared:true};}
            return {ok:true,json:async()=>data};
          };
          const ctx={crypto,TextEncoder,Blob,localStorage,navigator,fetch,
            window:{NLE,fetch,addEventListener:(k,v)=>events[k]=v},document:{addEventListener(){}},
            sessionStorage:{getItem:()=>session,setItem:(k,v)=>{session=v;}},
            Date:class extends Date {static now(){return now;}},setInterval:fn=>{tick=fn;},
            q:s=>s.startsWith('#workspace_page')?{value:'a'.repeat(64)}:s==='.tl-wrap'?w:s==='.task-add'?{}:null,
            qa:()=>[],currentTaskId:()=>w.dataset.taskId||'',pendingUploads:[],uploadSerial:0,
            push:k=>{assert.equal(k,'task_add');adds++;},showFileDialog:()=>{prompts++;},
            takeView:()=>({}),kfOf:()=>[],edlOf:()=>[],bridgeSeq:0,noteFile(){},
            projectOp:null,restorePending:null,editorDialog:null,drag:null,framePending:null,historyPending:null,recentEdit:0};
          vm.runInNewContext(SOURCE,ctx);
          async function step(){now+=1500;await tick();await next();}
          for(let i=0;i<100&&!attached;i++) {await step();await new Promise(r=>setTimeout(r,1));}
          assert(attached);await step();
          return {w,session,step,prompts,adds,close:async()=>{events.pagehide();await next();},
                  recover:()=>ctx.workspace.mounted(true)};
        }
        (async()=>{
          const a=await page(); assert.equal(a.adds,1);
          a.w.dataset.taskId='task1';await a.step();assert(drafts.has(a.session));
          const b=await page();assert.notEqual(b.session,a.session);assert.equal(b.prompts,0);
          await a.close();const c=await page();assert.equal(c.session,a.session);
          assert.equal(c.prompts,1);assert.equal(c.adds,0);
          c.w.dataset.taskId='task1';c.recover();c.w.dataset.taskId='';await c.step();
          await c.close();await b.close();assert.equal(drafts.size,0);assert.equal(entries.size,0);
          const d=await page();assert.equal(d.prompts,0);assert.equal(d.adds,1);await d.close();
        })().catch(e=>{console.error(e);process.exitCode=1;});
        '''
        result = subprocess.run(['node', '-'], input='const SOURCE=' + json.dumps(WORKSPACE_JS) + ';' + script,
                                capture_output=True, encoding='utf-8', timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which('node'), 'requires Node.js')
    def test_discard_once_with_retry_and_ticket(self):
        from highlight_agent.frontend.workspace_ui import WORKSPACE_JS
        dom = r'''
        const assert = require('node:assert/strict');
        const offer = {ticket:'saved', saved:1};
        let tick, projectOp, restorePending, editorDialog, drag, framePending, historyPending;
        let recentEdit = 0, bridgeSeq = 0, prompts = 0;
        const cancel = {}, message = {}, discards = [];
        const q = s => s.startsWith('#workspace_page') ? {value:'a'.repeat(64)} : null;
        const projectField = key => key==='cancel' ? cancel : message;
        const projectControls = (job, busy) => { job.busy = busy; };
        const showFileDialog = (_,button,recovery) => { prompts++; projectOp = {recovery}; };
        const showEditorDialog = () => assert.fail('duplicate confirmation');
        const closeProjectDialog = () => { projectOp = null; };
        const setInterval = fn => {tick = fn;}, noteFile = () => {};
        const document = {addEventListener(){}}, navigator = {locks:null};
        const sessionStorage = {getItem:()=> 'b'.repeat(64), setItem(){}};
        const fetch = async (url,opts) => {
          const cmd = JSON.parse(opts.body);
          if (cmd.action === 'discard') discards.push(cmd);
          return {ok:true,json:async()=>({offer,cleared:discards.length===2})};
        };
        const window = {addEventListener(){},fetch,NLE:{busy:false}};
        '''
        scenario = r'''
        (async () => {
          await tick(); tick();
          assert.equal(prompts,1);
          const job = projectOp;
          await workspace.discard({...job}); assert.equal(discards.length,0);
          await Promise.all([workspace.discard(job),workspace.discard(job)]);
          assert.equal(discards.length,1); assert.equal(job.busy,false);
          assert.equal(cancel.disabled,false); assert.match(message.textContent,/重试/);
          assert.equal(workspace.pending(),offer);
          await workspace.discard(job);
          assert.deepEqual(discards.map(c=>[c.ticket,c.n]),[['saved',1],['saved',2]]);
          assert.equal(projectOp,null); assert.equal(workspace.pending(),null);
          assert.equal(prompts,1);
        })().catch(e=>{console.error(e);process.exitCode=1;});
        '''
        result = subprocess.run(['node', '-'], input=dom + WORKSPACE_JS + scenario,
                                capture_output=True, encoding='utf-8', timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


class PrivateFolder(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.runs = self.home / 'runs'
        self.runs.mkdir()

    def tree(self):
        owner = Tree.new_runs(self.home)
        self.addCleanup(owner.release)
        return owner


class OwnedCleanup(PrivateFolder):
    def test_sweep_only_reclaims_orphan_and_keeps_old_runs_and_exports(self):
        from highlight_agent.agent import project_store
        project_store.write_export(str(self.home), 'keep', '.json', b'{}')
        project_store.save_project(str(self.home), 'keep', {}, {})
        keep = self.runs / ('page-' + secrets.token_hex(16))
        keep.mkdir()
        (keep / 'source.mp4').write_bytes(b'old')
        os.utime(keep, (1, 1))
        live, crashed = self.tree(), self.tree()
        live_path, dead_path = Path(live.path), Path(crashed.path)
        (dead_path / 'media').mkdir()
        (dead_path / 'media' / 'scratch').write_bytes(b'job')
        crashed.release()
        sweep(self.home)
        self.assertTrue(live_path.is_dir())
        self.assertFalse(dead_path.exists())
        self.assertEqual((keep / 'source.mp4').read_bytes(), b'old')
        self.assertEqual((self.home / 'keep.json').read_bytes(), b'{}')
        self.assertEqual(project_store.list_projects(str(self.home)), ['keep.hproj'])
        self.assertRaises(ValueError, check_user_folder, self.home, live.path)
        self.assertRaises(ValueError, check_user_folder, self.home, self.home / '.editor-work')
        self.assertRaises(ValueError, Tree, self.home, '../runs')

    def test_swapped_root_and_fake_lease_not_removed(self):
        tree = self.tree()
        tree.release()
        path = Path(tree.path)
        path.rename(path.with_name('moved'))
        path.mkdir()
        (path / 'keep').touch()
        fake = 'page-' + secrets.token_hex(16)
        (self.runs / fake).mkdir()
        (self.home / '.editor-work' / (fake + '.lease')).write_text('[]')
        sweep(self.home)
        self.assertTrue((path / 'keep').exists())
        self.assertTrue((self.runs / fake).exists())

    def test_links_never_delete_external_targets(self):
        tree = self.tree()
        target = self.home / 'source'
        target.write_bytes(b'video')
        os.link(target, Path(tree.path) / 'temporary')
        if os.name != 'nt':
            (Path(tree.path) / 'redirect').symlink_to(self.home, target_is_directory=True)
        tree.release(remove=True)
        self.assertEqual(target.read_bytes(), b'video')


@unittest.skipUnless(find_spec('gradio'), 'requires editor GUI')
class WebWorkspace(PrivateFolder):
    def setUp(self):
        super().setUp()
        from highlight_agent.workspace_sessions import Pages
        self.ui = SimpleNamespace(_job_lock=threading.RLock(), _TASK_JOBS={},
                                  tl_state=SimpleNamespace(_id=3), RUNS_DIR=str(self.runs))
        self.pages = Pages(self.ui)
        self.addCleanup(self.shutdown)
        self.media = self.home / 'clip.mp4'
        self.media.write_bytes(b'\x00\x00\x00\x18ftypisom' + b'0' * 128)
        self.task = dict(id='task1', name='test', duration=5, fps=25, kept_pts=[],
                         input_path=str(self.media), video_path=str(self.media),
                         active_track='source', tracks=[dict(id='source', name='source', kind='source', clips=[])])
        self.state = dict(active_task='task1', tasks=[self.task], _source={'workspace': True})
        self.view = dict(task_id='task1', track_id='source', t=1.5, zoom=2, scroll=0, rate=1,
                         loop=False, sel=-1, selSet=[], kfSel=-1, mem={})
        self.secret = secrets.token_hex(32)

    def shutdown(self):
        self.pages.stopping = True
        self.pages.collect()

    def new(self, name='a'):
        with self.pages.using(name, {3: copy.deepcopy(self.state)}) as page:
            req = SimpleNamespace(headers={'origin': 'http://localhost', 'host': 'localhost'},
                                  client=SimpleNamespace(host='127.0.0.1'), session_hash=name)
            self.assertEqual(self.pages.register(req), page.token)
            return page

    def invoke(self, page, action, **args):
        return self.pages.action(dict(page=page.token, action=action, **args))

    def snapshot(self, page, n=1, **extras):
        data = dict(view=self.view, edl=[], kf=[], n=n)
        return self.invoke(page, 'save', snapshot={**data, **extras})['saved']

    def test_settings_copy_once_preserves_legacy_and_current(self):
        from highlight_agent.frontend.editor_preferences import migrate_settings
        legacy = self.runs / '.ui_settings.json'
        new = self.home / legacy.name
        legacy.write_bytes(b'{"merge_enabled":false,"prep_target_clips":0}')
        migrate_settings(str(self.runs), str(new))
        self.assertEqual(new.read_bytes(), legacy.read_bytes())
        new.write_bytes(b'{}')
        migrate_settings(str(self.runs), str(new))
        self.assertEqual(new.read_bytes(), b'{}')
        self.assertFalse(json.loads(legacy.read_bytes())['merge_enabled'])
        new.unlink()
        legacy.write_bytes(b'{')
        migrate_settings(str(self.runs), str(new))
        self.assertFalse(new.exists())
        self.assertEqual(legacy.read_bytes(), b'{')

    def test_page_close_does_not_unlink_inflight_or_neighbour(self):
        from highlight_agent.workspace_sessions import runs_dir
        from highlight_agent.job_cancellation import _job_register, _job_finish
        page, peer = self.new(), self.new('b')
        with self.pages.using('b', peer.state):
            peer_path = Path(runs_dir(self.ui))
        with self.pages.using('a', page.state), patch('highlight_agent.job_cancellation.accel.bind'):
            owner = _job_register(self.ui, 'task1', page.state[3]['_source'])
            try:
                own = Path(owner.runs_dir)
                self.assertNotEqual(own, peer_path)
                self.assertRaises(ValueError, self.invoke, page, 'close', path=str(peer_path))
                self.invoke(page, 'close')
                self.assertTrue(owner.is_set())
                self.pages.collect()
                self.assertTrue(own.exists())
                self.assertFalse(peer.state[3]['_source'].get('expired'))
            finally:
                _job_finish(self.ui, 'task1', owner)
        self.pages.collect()
        self.assertFalse(own.exists())
        self.assertTrue(peer_path.exists())
        self.assertRaises(ValueError, self.invoke, page, 'close')
        self.pages.disconnect('b')
        self.invoke(peer, 'ping')
        self.assertIsNone(peer.disconnected)
        peer.seen -= 181
        self.pages.collect()
        self.assertFalse(peer_path.exists())

    def test_recovery_bound_to_one_slot_reuses_unchanged_media_and_rejects_late_save(self):
        from highlight_agent.agent import project_state, project_store
        a, b = self.new(), self.new('b')
        self.assertIsNone(self.invoke(a, 'attach', secret=self.secret)['offer'])
        self.assertRaises(InUse, self.invoke, b, 'attach', secret=self.secret)
        self.assertIsNone(self.invoke(b, 'attach', secret=secrets.token_hex(32))['offer'])
        self.assertTrue(self.snapshot(a))
        self.assertTrue(self.snapshot(b))
        with patch.object(project_store, '_digest', side_effect=AssertionError('media hashed twice')):
            self.assertTrue(self.snapshot(a, 2, view={**self.view, 't': 3.75}))
        self.assertEqual(len(a.draft.tree.snapshots()), 1)
        self.invoke(a, 'close')
        self.pages.collect()
        self.media.unlink()
        c = self.new('c')
        offer = self.invoke(c, 'attach', secret=self.secret)['offer']
        ticket = offer['ticket']
        self.assertRaises(ValueError, c.draft.load, '../bad.hproj')
        self.assertRaises(ValueError, b.draft.load, ticket)
        document, media = c.draft.load(ticket)
        state, view = project_state.unpack(document, media, lambda state: 'task2')
        self.assertEqual(view['t'], 3.75)
        self.assertTrue(Path(state['tasks'][0]['video_path']).is_file())
        self.assertFalse(self.snapshot(c))
        c.draft.commit(ticket, 2)
        self.assertRaises(ValueError, c.draft.load, ticket)
        self.assertTrue(c.draft.clear(4))
        self.assertFalse(self.snapshot(c, 3))
        self.assertFalse(Path(c.draft.tree.path).exists())
        self.assertTrue(Path(b.draft.tree.path).exists())

    def test_discard_requires_the_offered_ticket_and_new_sequence(self):
        page = self.new()
        self.invoke(page, 'attach', secret=self.secret)
        self.assertTrue(self.snapshot(page))
        self.invoke(page, 'close')
        self.pages.collect()
        restored = self.new('restored')
        ticket = self.invoke(restored, 'attach', secret=self.secret)['offer']['ticket']
        self.assertFalse(self.invoke(restored, 'discard', ticket='other', n=1)['cleared'])
        self.assertTrue(restored.draft.valid(ticket))
        self.assertTrue(self.invoke(restored, 'discard', ticket=ticket, n=2)['cleared'])
        self.assertFalse(self.invoke(restored, 'discard', ticket=ticket, n=3)['cleared'])
        self.assertFalse(Path(restored.draft.tree.path).exists())

    def test_changed_media_prunes_only_unreferenced_snapshot_assets(self):
        page = self.new()
        self.invoke(page, 'attach', secret=self.secret)
        self.snapshot(page)
        before = Path(page.draft.tree.path, 'project_media')
        prior, = list(before.iterdir())
        other = self.home / 'replacement.mp4'
        other.write_bytes(self.media.read_bytes() + b'1')
        page.state[3]['tasks'][0].update(input_path=str(other), video_path=str(other))
        self.assertTrue(self.snapshot(page, 2))
        self.assertFalse(prior.exists())
        self.assertTrue(self.media.exists())
        self.assertTrue(other.exists())
        self.assertEqual(len(list(before.iterdir())), 1)
        page.state[3]['tasks'].clear()
        page.state[3]['active_task'] = None
        self.assertTrue(self.invoke(page, 'empty', ticket=None, n=3)['cleared'])
        self.assertFalse(before.exists())

    def test_failed_publish_keeps_previous_without_expiry(self):
        from highlight_agent.agent import project_store
        a = self.new()
        self.invoke(a, 'attach', secret=self.secret)
        self.snapshot(a)
        self.assertRaises(ValueError, self.snapshot, a, 2, path='../bad')
        self.assertRaises(ValueError, self.snapshot, a, 2, view={**self.view, 'path': '../bad'})
        self.assertFalse(self.snapshot(a, 2, edl=[{'start': 0, 'end': 2}]))
        dest = Path(a.draft.tree.path, 'draft.hproj')
        original = dest.read_bytes()
        with patch.object(project_store, '_staged', side_effect=OSError):
            self.assertRaises(ValueError, self.snapshot, a, 2, view={**self.view, 't': 4})
        self.assertEqual(dest.read_bytes(), original)
        self.invoke(a, 'close')
        self.pages.collect()
        b = self.new('b')
        ticket = self.invoke(b, 'attach', secret=self.secret)['offer']['ticket']
        self.assertEqual(b.draft.load(ticket)[0]['view']['t'], 1.5)
        future = time.time() + 90 * 86400
        with patch('time.time', return_value=future), patch('time.time_ns', return_value=int(future * 1e9)):
            self.pages.collect()
            self.assertEqual(b.draft.load(ticket)[0]['view']['t'], 1.5)
            b.draft.commit(ticket, 3)
            self.invoke(b, 'close')
            self.pages.collect()
            sweep(self.home)
            c = self.new('c')
            offer = self.invoke(c, 'attach', secret=self.secret)['offer']
            self.assertNotIn('expires', offer)
            self.assertEqual(c.draft.load(offer['ticket'])[0]['view']['t'], 1.5)
        self.assertEqual(dest.read_bytes(), original)
        self.assertTrue(self.media.exists())

    def blank(self, seq=2):
        from highlight_agent.frontend.timeline_state import Task, _source_track
        return Task(f'task{seq}', '空白', None, [_source_track()]).to_dict()

    def test_all_tabs_empty_revoke_only_this_slot_after_validation(self):
        from highlight_agent.agent import project_store
        a, b = self.new(), self.new('b')
        self.invoke(a, 'attach', secret=self.secret)
        self.invoke(b, 'attach', secret=secrets.token_hex(32))
        for page in (a, b):
            self.assertTrue(self.snapshot(page))
        root = Path(a.draft.tree.path)
        other = Path(b.draft.tree.path, 'draft.hproj')
        original = other.read_bytes()
        live = a.state[3]
        live['tasks'].append(self.blank())
        live['active_task'] = 'task2'
        view = dict(self.view, task_id='task2', t=0)
        self.assertTrue(self.snapshot(a, 2, view=view))
        self.assertEqual(project_store.list_projects(a.draft.tree.path), ['draft.hproj'])
        doc, media = project_store.load_project(a.draft.tree.path, 'draft.hproj')
        self.assertEqual(doc['active_task'], 'task2')
        self.assertEqual(list(media), ['task1'])
        old = (root / 'draft.hproj').read_bytes()
        live['tasks'][0] = self.blank(1)
        self.assertRaises(ValueError, self.invoke, a, 'empty', ticket=None, n=3)
        self.assertFalse(self.snapshot(a, 2, view=view))
        self.assertFalse(self.snapshot(a, 3, view=self.view))
        self.assertRaises(ValueError, self.snapshot, a, 3, view=dict(view, t=1))
        live['_source']['uploading'] = True
        self.assertFalse(self.snapshot(a, 3, view=view))
        live['_source'].clear()
        a.transfer = object()
        self.assertFalse(self.snapshot(a, 3, view=view))
        a.transfer = None
        self.ui._TASK_JOBS['task2'] = SimpleNamespace(owner=a)
        self.assertFalse(self.snapshot(a, 3, view=view))
        self.ui._TASK_JOBS.clear()
        self.assertEqual((root / 'draft.hproj').read_bytes(), old)
        result = self.invoke(a, 'save', snapshot=dict(view=view, n=3, kf=[], edl=[]))
        self.assertEqual(result, {'saved': True, 'cleared': True})
        self.assertFalse(root.exists())
        live['tasks'][0] = self.task
        self.assertFalse(self.snapshot(a, 2, view=view))
        self.invoke(a, 'close')
        self.pages.collect()
        self.assertIsNone(self.invoke(self.new('c'), 'attach', secret=self.secret)['offer'])
        self.assertEqual(other.read_bytes(), original)

    def test_last_tab_deleted_just_before_close(self):
        page = self.new()
        self.invoke(page, 'attach', secret=self.secret)
        self.assertTrue(self.snapshot(page))
        page.state[3].update(tasks=[], active_task=None)
        self.assertRaises(ValueError, self.invoke, page, 'close', empty=True)
        self.invoke(page, 'close', empty=2)
        self.pages.collect()
        self.assertIsNone(self.invoke(self.new('b'), 'attach', secret=self.secret)['offer'])

    def test_legacy_snapshot_migration_fixed_precedence_and_blank_suppression(self):
        from highlight_agent.agent import project_state, project_store
        from highlight_agent.workspace_drafts import slot_name
        tree = Tree(self.home, slot_name(self.secret))
        tree.acquire(create=True)
        self.addCleanup(tree.release)
        old = 'snapshot-1600000000000000000.hproj'
        document, sources = project_state.pack(self.state, self.view)
        project_store.save_project(tree.path, old, document, sources)
        tree.release()
        sweep(self.home)
        a = self.new()
        ticket = self.invoke(a, 'attach', secret=self.secret)['offer']['ticket']
        self.assertEqual(a.draft.load(ticket)[0], document)
        a.draft.commit(ticket, 1)
        self.assertTrue(self.snapshot(a, 2, view=dict(self.view, t=4)))
        self.assertEqual(project_store.list_projects(tree.path), ['draft.hproj'])
        project_store.save_project(tree.path, 'snapshot-9999999999999999999.hproj', document, sources)
        self.invoke(a, 'close')
        self.pages.collect()
        b = self.new('b')
        ticket = self.invoke(b, 'attach', secret=self.secret)['offer']['ticket']
        self.assertEqual(b.draft.load(ticket)[0]['view']['t'], 4)
        self.assertTrue(self.invoke(b, 'discard', n=1, ticket=ticket)['cleared'])
        self.invoke(b, 'close')
        self.pages.collect()
        tree.acquire(create=True)
        blank = dict(tasks=[self.blank(1)], active_task='task1')
        project_store.save_project(tree.path, old, *project_state.pack(blank, dict(self.view, t=0)))
        tree.release()
        self.assertIsNone(self.invoke(self.new('c'), 'attach', secret=self.secret)['offer'])
        self.assertFalse(Path(tree.path).exists())

    def test_atomic_replace_failure_preserves_manifest_and_media_without_changing_permanent_saves(self):
        from highlight_agent.agent import project_store as store
        a = self.new()
        self.invoke(a, 'attach', secret=self.secret)
        self.assertTrue(self.snapshot(a))
        path = Path(a.draft.tree.path, 'draft.hproj')
        original = path.read_bytes()
        old = store.load_project(a.draft.tree.path, path.name)
        new = self.home / 'new.mp4'
        new.write_bytes(self.media.read_bytes() + b'change')
        a.state[3]['tasks'][0].update(video_path=str(new), input_path=str(new))
        if os.name == 'nt':
            from highlight_agent.agent import project_store_windows as win
            rename = win._rename

            def fail_replace(*args, **kwargs):
                if kwargs['replace']:
                    raise OSError
                return rename(*args, **kwargs)

            fault = patch.object(win, '_rename', side_effect=fail_replace)
        else:
            fault = patch.object(os, 'replace', side_effect=OSError)
        with fault:
            self.assertRaises(ValueError, self.snapshot, a, 2)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(store.load_project(a.draft.tree.path, path.name), old)
        self.assertEqual(list(path.parent.rglob('*.tmp')), [])
        self.assertEqual(list(path.parent.rglob('*.mp4')), [Path(old[1]['task1'])])
        self.assertTrue(self.snapshot(a, 2))
        self.assertNotEqual(path.read_bytes(), original)
        self.assertEqual(store.list_projects(a.draft.tree.path), [path.name])
        self.assertRaises(ValueError, store.save_draft, str(self.home), {}, {})
        self.assertEqual(store.save_project(str(self.home), 'draft', {'a': 1}, {}), 'draft.hproj')
        self.assertEqual(store.save_project(str(self.home), 'draft', {'a': 2}, {}), 'draft (2).hproj')
        self.assertEqual(store.load_project(str(self.home), 'draft')[0], {'a': 1})

    def test_invalid_empty_document_preserved_and_ticket_cannot_discard_replacement(self):
        from highlight_agent.agent import project_store as store
        from highlight_agent.workspace_drafts import slot_name
        tree = Tree(self.home, slot_name(self.secret))
        tree.acquire(create=True)
        self.addCleanup(tree.release)
        store.save_project(tree.path, 'draft', {'tasks': []}, {})
        tree.release()
        a = self.new()
        ticket = self.invoke(a, 'attach', secret=self.secret)['offer']['ticket']
        path = Path(tree.path, 'draft.hproj')
        self.assertTrue(path.is_file())
        path.rename(path.with_name('moved'))
        store.save_project(tree.path, 'draft', {'replacement': True}, {})
        self.assertRaises(ValueError, a.draft.load, ticket)
        self.assertFalse(self.invoke(a, 'discard', ticket=ticket, n=1)['cleared'])
        self.assertEqual(store.load_project(tree.path, 'draft')[0], {'replacement': True})

    def test_draft_hard_link_cannot_be_replaced_or_read(self):
        from highlight_agent.agent import project_store as store
        a = self.new()
        self.invoke(a, 'attach', secret=self.secret)
        self.assertTrue(self.snapshot(a))
        path = Path(a.draft.tree.path, 'draft.hproj')
        alias = self.home / 'external.hproj'
        os.link(path, alias)
        original = alias.read_bytes()
        self.assertRaises(ValueError, self.snapshot, a, 2)
        self.assertRaises(ValueError, store.load_project, a.draft.tree.path, path.name)
        self.assertTrue(alias.samefile(path))
        self.assertEqual(alias.read_bytes(), original)

    def test_index_prompt_precedes_client_and_only_changes_the_shell(self):
        import httpx
        from highlight_agent.workspace_sessions import EARLY_LEAVE, EditorIndex
        shell = b'<html><head><script>client()</script></head></html>'

        async def endpoint(scope, receive, send):
            if scope['path'] == '/':
                self.assertNotIn(b'accept-encoding', dict(scope['headers']))
            else:
                self.assertIn(b'accept-encoding', dict(scope['headers']))
            await send({'type': 'http.response.start', 'status': 200, 'headers': [
                (b'content-type', b'text/html; charset=utf-8'), (b'etag', b'old'),
                (b'content-length', str(len(shell)).encode())]})
            await send({'type': 'http.response.body', 'body': shell})

        async def check():
            transport = httpx.ASGITransport(app=EditorIndex(endpoint))
            async with httpx.AsyncClient(base_url='http://localhost', transport=transport) as client:
                reply = await client.get('/')
                self.assertEqual(reply.content, shell.replace(b'<head>', b'<head>' + EARLY_LEAVE))
                self.assertEqual(int(reply.headers['content-length']), len(reply.content))
                self.assertNotIn('etag', reply.headers)
                self.assertEqual((await client.get('/other')).content, shell)
        asyncio.run(check())

    def test_local_origin_only_and_no_directory_grants(self):
        import fastapi
        import httpx
        a = self.new()
        app = fastapi.FastAPI()
        app.add_api_route('/editor/page', self.pages.receive, methods=['POST'])

        async def check():
            transport = httpx.ASGITransport(app=app, client=('127.0.0.1', 1234))
            async with httpx.AsyncClient(base_url='http://localhost', transport=transport) as client:
                async def post(origin, **fields):
                    response = await client.post('/editor/page', headers={'origin': origin}, json=fields)
                    return response.status_code
                self.assertEqual(await post('http://remote', action='close', page=a.token), 403)
                self.assertEqual(await post('http://localhost', action='close', page='a'), 400)
                self.assertEqual(await post('http://localhost', action='attach', page=a.token, secret='../'), 400)
                self.assertEqual(await post('http://localhost', action='close', page=a.token, path='/'), 400)
                self.assertEqual(await post('http://localhost', action='ping', page=a.token), 200)
                self.assertFalse(a.closing)
        asyncio.run(check())