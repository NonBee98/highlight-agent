"""Offline checks for the navigation asset, without importing the application."""
import shutil
import subprocess
import unittest

from highlight_agent.frontend.settings_hub import HUB_CSS, HUB_JS
from highlight_agent.frontend.ui_scale import with_ui_scale


class SettingsHub(unittest.TestCase):
    def test_only_the_search_field_owns_a_value(self):
        self.assertNotIn('.value', HUB_JS.replace('search.value', ''))
        for token in ('cloneNode', 'innerHTML', 'api_key', 'localStorage', 'fetch(', 'dispatchEvent'):
            self.assertNotIn(token, HUB_JS)
        self.assertNotIn('advanced_auto', HUB_CSS + HUB_JS)

    def test_scaled_styles_are_settings_only(self):
        for line in HUB_CSS.splitlines():
            if line.startswith('#'):
                self.assertRegex(line, r'^#nle-tab (?:\.settings-panel|#settings_hub)')
        _, css = with_ui_scale('', HUB_CSS)
        self.assertIn('--panel-width: calc(736px * var(--nle-ui,1))', css)
        self.assertIn('#settings_hub .hub-row:focus-visible', css)
        self.assertEqual(css.count('{'), css.count('}'))

    @unittest.skipUnless(shutil.which('node'), 'requires Node.js')
    def test_headless_fallback(self):
        self.node("""
          assert.equal(settingsHub.open({id:'assess_cfg_btn'}, true), false);
          assert.equal(settingsHub.key({key:'Escape'}, {}), false);
          globalThis.document = {querySelector(){throw Error('not mounted')}};
          assert.equal(settingsHub.open({id:'prep_cfg_btn'}, false), false);
        """)

    @unittest.skipUnless(shutil.which('node'), 'requires Node.js')
    def test_search_navigation_and_exclusion(self):
        # Only model the DOM operations used by the index. Group sentinels have no form values.
        self.node(r"""
          let settingsOrigin, editorDialog, projectOp, restorePending, active, expanded;
          const frames = [], window = {requestAnimationFrame: fn => frames.push(fn)};
          function paint() { while (frames.length) frames.shift()(); }
          class Element {
            constructor(tag, cls='') {
              this.tag=tag; this.className=cls; this.children=[]; this.dataset={}; this.events={};
              this.classList={contains:c=>this.className.split(' ').includes(c), add:()=>{}};
              this.style={removeProperty(){},getPropertyValue(){},setProperty(){}};
              this.isConnected=true; this.tabIndex=-1;
            }
            append(...kids) { for(const child of kids) { child.parentElement=this; this.children.push(child); } }
            replaceChildren(){ this.children=[]; }
            get childElementCount(){ return this.children.length; }
            get descendants(){ return this.children.flatMap(el=>[el,...el.descendants]); }
            contains(el){return this.descendants.includes(el);}
            addEventListener(type,fn){this.events[type]=fn;}
            setAttribute(k,v){this[k]=v;}
            focus(){document.activeElement=this;}
            click(){this.events.click();}
            select(){}
            closest(s){return s==='.modal-body'?this.parentElement:null;}
            matches(s){return s.includes('aria-expanded') && !expanded;}
            getBoundingClientRect(){return {top:this.top||0};}
            getClientRects(){return [this.getBoundingClientRect()];}
          }
          const document={createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t)};
          const getComputedStyle=()=>({visibility:'visible',paddingTop:'10px'});
          const root=new Element('div'), panels={};
          for(const name of ['general','prep','route']) {
            const panel=new Element('div','settings-panel');
            panel.id=name+'_pop_wrap'; panels[panel.id]=panel; root.append(panel);
          }
          const group=new Element('button'); group.top=240; group.events.click=()=>{expanded=true;};
          panels.prep_pop_wrap.append(group);
          const qa=(s,el)=>{
            if(s==='.quality-filters .label-wrap')return el===panels.prep_pop_wrap?[group]:[];
            if(s.includes('aria-expanded'))return el.menu?[{}]:[];
            const name=s.split(':')[0];
            return el.descendants.filter(x=>(x.classList.contains(name.slice(1))||x.tag===name)
              && (!s.includes('[hidden]')||!x.hidden));
          };
          function q(s,el=root){
            if(s==='#nle-tab')return root;
            if(s.startsWith('.pop-wrap'))return active;
            if(s==='#accel_row' && el===panels.general_pop_wrap)return {};
            return panels[s.slice(1)] || qa(s,el)[0];
          }
          function showPopup(id,show){
            const panel=panels[id]||root.children.at(-1);
            if(show){assert.ok(!active); active=panel; panel.scrollTop=0;}
            else {assert.equal(active,panel); active=null;}
            panel.className='settings-panel'+(show?'':' pop-hidden');
          }
          const popSet=showPopup, popToggle=id=>showPopup(id,true);
          const key=(key,other={})=>settingsHub.key({key,target:document.activeElement,
            preventDefault(){},stopImmediatePropagation(){},...other},active);
          const gear={id:'assess_cfg_btn'};
          editorDialog=true; assert.ok(settingsHub.open(gear,true)); assert.ok(!active); editorDialog=false;
          assert.ok(settingsHub.open(gear,true));
          const home=active, field=document.activeElement;
          assert.equal(home.id,'settings_hub'); assert.equal(field.type,'search');
          const rows=()=>qa('.hub-row:not([hidden])',home);
          function filter(text){field.value=text;field.events.input();}
          assert.equal(rows().length,2);
          filter('通用 gpu');assert.equal(rows()[0].dataset.target,'#accel_row');
          filter('zzz');assert.equal(rows().length,0);assert.equal(q('.hub-empty',home).hidden,false);
          filter('预处理 模糊');assert.equal(rows().length,1);
          assert.ok(key('ArrowDown'));assert.equal(document.activeElement,rows()[0]);
          assert.ok(key('ArrowUp'));assert.equal(document.activeElement,field);
          assert.ok(key('Enter'));paint();assert.equal(active,panels.prep_pop_wrap);
          assert.equal(document.activeElement,group);assert.equal(expanded,true);assert.equal(active.scrollTop,230);
          active.menu=true;assert.equal(key('Escape'),false);active.menu=false;
          assert.ok(key('Escape'));paint();assert.equal(active,home);assert.equal(document.activeElement,rows()[0]);
          assert.ok(key('Escape'));assert.equal(rows().length,2);assert.equal(key('Escape'),false);
          showPopup(active.id,false);
          for(const id of ['prep','route']) {
            settingsHub.open({id:id+'_cfg_btn'},true);assert.equal(active,panels[id+'_pop_wrap']);
            assert.equal(key('Escape'),false);
            assert.ok(key('k',{ctrlKey:true}));assert.equal(active,home);showPopup(home.id,false);
          }
        """)

    @staticmethod
    def node(script):
        subprocess.run(['node', '-'], input="const assert=require('node:assert/strict');\n" + HUB_JS + script,
                       encoding='utf-8', check=True, timeout=10)
