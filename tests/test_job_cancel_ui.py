"""执行原处理脚本；验证展开、折叠和跨项目切换时真正发出的输入事件。"""
import json
import shutil
import subprocess
import unittest

from highlight_agent.frontend.nle_processing import PROCESSING_JS


@unittest.skipUnless(shutil.which('node'), 'requires Node.js')
class CancelControls(unittest.TestCase):
    def test_primary_and_rail_share_one_ticket_without_a_second_start(self):
        result = subprocess.run(['node', '-e', _SCRIPT], input=json.dumps(PROCESSING_JS),
                                text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


_SCRIPT = r'''
const assert = require('node:assert/strict'), vm = require('node:vm');
const source = JSON.parse(require('node:fs').readFileSync(0,'utf8'));
for (const [action, label] of [['prep','预处理'], ['advanced','高级处理']]) {
  let handler, starts=0, cancels=[], now='task1';
  const ticket={value:''}, input={value:'',dispatchEvent(e){
    assert.equal(e.type,'input'); assert(e.bubbles); cancels.push(this.value);
  }};
  function element(id, text, data) {
    const attrs={}, classes = new Set();
    return {id, textContent:text, disabled:false, dataset:data,
      getAttribute:k=>attrs[k], setAttribute(k,v){attrs[k]=v;},
      hasAttribute:k=>k in attrs, removeAttribute(k){delete attrs[k];},
      closest(s){return s==='button' || s==='button.btn-run'&&!data.haAction ? this:null;},
      classList:{contains:k=>classes.has(k),toggle(k,on){if(on)classes.add(k);else classes.delete(k);}}};
  }
  const run=element(action+'_start','开始'+label,{}), rail=element('', '', {haAction:action});
  const doc={addEventListener(k,callback,capture){assert(capture); if(k==='click') handler=callback;}};
  const context={document:doc, window:{NLE:{}}, transfer:null, projectOp:null,
    editorDialog:null, restorePending:null, drag:null, hideMenu(){}, frameWritePending(){return false;},
    Event:class {constructor(type,props){Object.assign(this,props,{type});}}, actionHints:{},
    q(s){
      if(s==='.tl-wrap') return {dataset:{taskId:now}};
      if(s.startsWith('#job_ticket ')) return ticket;
      if(s.startsWith('#job_cancel_request ')) return input;
      if(s==='#'+run.id) return run;
      if(s==='[data-ha-rail] button[data-ha-action='+action+']') return rail;
      return null;
    },
    qa:s=>s.includes('button.btn-run')?[run]:[]};
  const click = (target, trusted=true)=>{
    const e={target,isTrusted:trusted,preventDefault(){this.defaultPrevented=true;},
      stopImmediatePropagation(){this.stopped=true;}};
    handler(e);
    if(!e.stopped) starts++;
    return e;
  };
  vm.runInNewContext(source, context);
  assert(!click(rail).stopped); // 首次折叠栏点击交给原来的转发器。
  assert(click(run).stopped);
  assert.equal(starts,1); assert.deepEqual(cancels,[]);
  run.textContent='取消'+label;
  assert(click(run).stopped); assert.deepEqual(cancels,[]);
  const first=ticket.value=JSON.stringify([action,'task1','first']);
  assert(context.processing());
  assert(run.classList.contains('nle-running'));
  assert.notEqual(run.getAttribute('aria-busy'),'true'); // 原折叠栏会禁止这个属性的按钮。
  assert.equal(rail.title,'取消'+label);
  assert.equal(rail.getAttribute('aria-label'),rail.title);
  assert(rail.classList.contains('job-stop'));
  assert(click(rail).stopped); assert(click(run,false).stopped);
  assert.deepEqual(cancels,[first,first]);
  now='task2'; assert(context.processing()); assert(!context.ownsProcessing());
  assert.equal(run.getAttribute('aria-disabled'),'true');
  assert(click(rail).stopped); assert(click(run).stopped);
  assert.deepEqual(cancels,[first,first]);
  now='task1'; context.processing(); assert(!run.hasAttribute('aria-disabled'));
  assert(context.ownsProcessing());
  ticket.value=''; run.textContent='开始'+label;
  assert(!context.processing()); assert(!run.classList.contains('nle-running'));
  assert.equal(rail.title,'开始'+label); assert(!rail.classList.contains('job-stop'));
  assert(!click(run).stopped); assert.equal(starts,2);
  run.textContent='取消'+label;
  const second=ticket.value=JSON.stringify([action,'task1','second']);
  assert(click(rail).stopped); assert.deepEqual(cancels,[first,first,second]);
}
'''
