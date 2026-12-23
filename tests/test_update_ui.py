"""Run the shipped settings handlers and check the restart protocol without a browser."""
import shutil
import subprocess
import unittest

from highlight_agent.frontend.update_ui import UPDATE_JS


@unittest.skipUnless(shutil.which('node'), 'requires Node.js')
class UpdateUI(unittest.TestCase):
    def test_later_then_confirm_and_match_health(self):
        fixture = r'''
const assert = require('node:assert/strict');
let click, tick, notice, editorDialog, projectOp, restorePending, drag, historyPending, framePending, readyUpload;
let pendingUploads=[], requests=[], probes=0, refresh=0, task='', clock=0;
const uploadPage=()=> 'a'.repeat(64), currentTaskId=()=>task, workspace={pending:()=>false}, processing=()=>false;
const setInterval=f=>{tick=f}, setTimeout=(f,t)=>{clock+=t;setImmediate(f)};
Date.now=()=>clock;
const window={addEventListener(){},fetch,NLE:{}};
const location={reload:()=>{assert.equal(probes,5);refresh++}};
const status={}, panel={}, apply={}, check={};
function q(s) {return {'#editor_update':panel,'[data-update-status]':status,
  '[data-update-action="apply"]':apply,'[data-update-action="check"]':check}[s]}
const document={addEventListener:(name,f)=>{if(name==='click')click=f},getElementById:()=>notice,
  createElement:tag=>({tag,children:[{},{},{}],setAttribute(){},showModal(){},remove(){},close(){},
    addEventListener(){},get firstChild(){return this.children[0]},get lastChild(){return this.children[2]}}),
  body:{append:el=>{if(el.tag==='aside')notice=el}}};
function press(action,trusted=true){const button={dataset:{updateAction:action}, closest:()=>notice||panel};
  click({isTrusted:trusted,target:{closest:()=>button},stopPropagation(){},preventDefault(){}})}
const target={phase:'ready',current:'1.6.1',available:'1.6.2',ticket:'c'.repeat(64),commit:'d'.repeat(40),message:'已就绪'};
async function fetch(path,options){
  const ok=data=>({ok:true,json:async()=>data});
  if(path==='/editor/update/health'){
    probes++;
    const good={ticket:target.ticket,current:target.available,commit:target.commit,ready:true,rolled_back:false};
    if(probes===1)throw Error('listener closing');
    if(probes===2)return ok({...good,current:'1.6.1'});
    if(probes===3)return ok({...good,ticket:'other'});
    if(probes===4)return ok({...good,commit:'different'});
    return ok(good);
  }
  assert.equal(path,'/editor/update');
  const data=JSON.parse(options.body);
  requests.push(data.action);
  if(data.action==='apply'){
    assert.deepEqual(data,{action:'apply',ticket:target.ticket,page:uploadPage()});
    return ok({phase:'restarting'});
  }
  if(data.action==='check')return ok({phase:'checking',current:target.current});
  return ok(target);
}
'''
        test = r'''
(async()=>{
  const flush=()=>new Promise(resolve=>setImmediate(resolve));
  assert.deepEqual(requests,[]);
  press('check');await flush();assert.equal(check.disabled,true);
  clock+=2000;tick();await flush();
  assert.equal(notice.hidden,false);assert.equal(apply.hidden,false);
  press('later');assert.equal(notice.hidden,true);assert.equal(refresh,0);
  press('apply',false);task='editing';press('apply');await flush();
  assert.deepEqual(requests,['check','status']);assert.match(status.textContent,/保存项目/);
  task='';press('apply');press('apply');
  for(let i=0;i<12;i++)await flush();
  assert.deepEqual(requests,['check','status','apply']);assert.equal(refresh,1);
})().catch(e=>{console.error(e);process.exitCode=1});
'''
        subprocess.run(['node', '-'], input=fixture + UPDATE_JS + test, encoding='utf-8', check=True, timeout=10)
