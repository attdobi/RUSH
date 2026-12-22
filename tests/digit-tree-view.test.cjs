const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const d3 = require('../web/vendor/d3.v7.min.js');
const source = readFileSync(join(__dirname, '../web/tree-view.js'), 'utf8');

const digits = [...'0123456789'];
const question = 'Which handwritten digit, 0 to 9, does the image show?';
const leaf = (node_id, label) => ({node_id, kind:'leaf', label, stats:{n_samples:1, class_counts:{[label]:1}}});
const snapshot = () => ({schema:'rush-policy-tree/1', version:'t0', nodes:[
  {node_id:'r',kind:'question',question,options:digits},
  ...digits.map(d => leaf('r.' + d, d))
]});
const summary = {experiment_id:'texp-direct',status:'completed',base_tree:{n_leaves:10,n_questions:1,max_depth:1}};
function recorded() {
  const t0 = snapshot(), t1 = snapshot();
  t1.version='t1';
  t1.nodes[2] = {node_id:'r.1',kind:'question',question:'Is there a long top bar?',default_branch:'no'};
  t1.nodes.push(leaf('r.1.y','7'),leaf('r.1.n','1'));
  return {experiment:{...summary,n_accepted:1,cycles:[
    {k:0},{k:1,splits:[{status:'accepted',leaf_id:'r.1',new_version:'t1'}]}
  ]},trees:{t0,t1}};
}

// Use the built-in outline fallback to exercise the picker and walk without a browser.
async function fixture({search='', rows=[]} = {}) {
  class Element {
    constructor() { this.dataset={}; this.classList={toggle(){}}; this.listeners={}; }
    addEventListener(name, fn) { this.listeners[name]=fn; }
    querySelectorAll() { return []; }
    querySelector() { return null; }
    closest() { return this; }
    setAttribute() {}
  }
  const ids = {};
  const host=new Element();
  host.querySelector = id => ids[id] ||= new Element();
  const calls = [];
  const scope = {
    Element, URLSearchParams, CustomEvent:class {},
    document:{getElementById:()=>host, createElement:()=>({getContext:()=>null})},
    window:{
      location:{search}, dispatchEvent(){},
      rushActiveDemo:()=>({policyGraph:{area:'MNIST_Digits'}}),
      rushApiGetJson:async url=>{
        calls.push(url);
        if (url.startsWith('/api/tree-experiments?')) return {experiments:rows};
        if (url.startsWith('/api/tree-forests?')) return {forests:[]};
        if (url.endsWith('/texp-direct')) return recorded();
        throw Error('Unexpected request');
      }
    }
  };
  runInNewContext(source.replace('window.rushTreeView = {',
    'window.rushTreeView = {ensureShell, loadRuns, normalizeTree, computeGeometry, miniTreeSvg, digitComparison,'), scope);
  const view=scope.window.rushTreeView;
  view.ensureShell();
  view.state.api={available:true};
  await view.loadRuns();
  const answer=branch=>{
    const target=new Element();
    target.dataset.tvAction='trace-'+branch;
    ids['#tvPanel'].listeners.click({target});
  };
  return {view, ids, calls, answer, window:scope.window};
}

test('MNIST starts at the unscored direct preview when only legacy or simulated runs exist',async()=>{
  const rows=[{...summary,base_tree:{n_questions:9,n_leaves:10,max_depth:5}},{...summary,dry_run:true}];
  const {view,ids,calls,answer}=await fixture({rows});
  assert.equal(ids['#tvRun'].value,'mnist-start');
  assert.match(ids['#tvStart'].textContent,/Preview .* No scores/);
  assert.equal(ids['#tvArchive'].hidden,true);
  assert.equal(ids['#tvReport'].hidden,true);
  assert.equal(calls.length,2);
  const tree=view.state.versions[0].tree;
  assert.equal(tree.root.question,question);
  assert.deepEqual(Array.from(tree.root.children,c=>c.label),digits);
  assert.equal(tree.depth,1);
  assert.equal(tree.questions,1);
  assert.equal(tree.leaves,10);
  assert.doesNotMatch(ids['#tvOutline'].innerHTML,/is-yes|is-no/);
  ids['#tvWalk'].listeners.click();
  for (const digit of digits) {
    assert.match(ids['#tvPanel'].innerHTML,new RegExp('trace-'+digit));
    answer(digit);
    assert.ok(ids['#tvPanel'].innerHTML.includes('Decision: '+digit));
    assert.ok(ids['#tvPanel'].innerHTML.includes('tv-answer is-'+digit+'">'+digit+'<'));
    answer('back');
  }
});

test('a recorded digit tree walks a digit first, then only its learned yes/no split',async()=>{
  const {view,ids,answer,window}=await fixture({rows:[summary]});
  assert.equal(ids['#tvRun'].value,'texp-direct');
  assert.equal(ids['#tvArchive'].hidden,false);
  const tree=view.state.versions[1].tree;
  assert.equal(tree.root.below.questions,2);
  assert.equal(tree.root.below.leaves,11);
  assert.equal(tree.root.flow.n,11);
  assert.equal(tree.root.flow.counts['7'],2);
  assert.match(ids['#tvRoutes'].innerHTML,/2 paths predict 7/);
  assert.match(ids['#tvRoutes'].innerHTML,/Q1 · 7/);
  assert.match(ids['#tvRoutes'].innerHTML,/Q2 · Yes/);
  ids['#tvWalk'].listeners.click();
  answer('1');
  assert.match(ids['#tvPanel'].innerHTML,/Is there a long top bar/);
  assert.doesNotMatch(ids['#tvPanel'].innerHTML,/trace-1/);
  answer('yes');
  assert.match(ids['#tvPanel'].innerHTML,/Decision: 7/);
  answer('back');
  answer('no');
  assert.match(ids['#tvPanel'].innerHTML,/Decision: 1/);
  answer('restart');
  answer('0');
  assert.match(ids['#tvPanel'].innerHTML,/Decision: 0/);
  window.d3=d3;
  const layout=view.computeGeometry(tree,320);
  assert.equal(layout.links.length,12);
  assert.equal(layout.links.find(d=>d.id==='r.1').branch,'1');
  assert.equal(layout.links.find(d=>d.id==='r.1.y').branch,'yes');
  assert.match(view.miniTreeSvg(tree),/tvf-leaf/);
});

test('deep-linked preview fits a phone and desktop with 10 distinct touch targets',async()=>{
  const {view,ids,calls}=await fixture({rows:[summary],search:'?demo=mnist&tree=mnist-start'});
  assert.equal(ids['#tvRun'].value,'mnist-start');
  assert.equal(calls.length,2);
  const tree=view.state.versions[0].tree;
  for (const width of [260,300,340,390,519,520,720]) {
    const layout=view.computeGeometry(tree,width);
    assert.equal(layout.links.length,10);
    assert.equal(layout.nodes[0].lines.join(' '),question);
    assert.ok(layout.nodes.every(n=>n.x-n.w/2>=0 && n.x+n.w/2<=width && n.y-n.h/2>=0 && n.y+n.h/2<=layout.height));
    for (const a of layout.nodes) for (const b of layout.nodes) {
      if (a.id !== b.id) assert.ok(Math.abs(a.x-b.x)>=48 || Math.abs(a.y-b.y)>=44);
    }
  }
  view.state.folded.add('r');
  assert.equal(view.computeGeometry(tree,300).nodes.length,1);
  const bad=snapshot();
  bad.nodes.pop();
  assert.throws(()=>view.normalizeTree(bad),/Incomplete digit/);
  bad.nodes[0].options=['0','1'];
  assert.throws(()=>view.normalizeTree(bad),/Invalid digit/);
});

test('only measured digit runs with both complete panels show the validation comparison',async()=>{
  const {view,ids}=await fixture();
  assert.equal(ids['#tvDigitPanel'].innerHTML,'');
  const score={n:200,correct:189,undecided:3,recall:.945,fpr:.00444};
  const run={area:'MNIST_Digits',status:'completed',dry_run:false,splits:{gate_n:200},
    base_tree:{version:'t0'},current_tree:{version:'t1'},cycles:[
      {k:0,tree_after:'t0',validation_panel:score},
      {k:1,tree_after:'t1',validation_panel:{...score,correct:192,undecided:2,recall:.96}}
    ]};
  const html=view.digitComparison(run);
  assert.match(html,/>189<\/td><td>192</);
  assert.match(html,/>94.5%<\/td><td>96.0%</);
  assert.match(html,/>0.444%</);
  assert.match(html,/>3<\/td><td>2</);
  assert.match(html,/Ties count as misses/);
  assert.match(html,/Panel on 200 validation images/);
  const alone=view.digitComparison({...run,judge_models:['decisions/gemini-decision-2']});
  assert.match(alone,/gemini-decision-2 on 200 validation images/i);
  assert.doesNotMatch(alone,/Panel|Ties/);
  for (const changed of [{dry_run:true},{status:'running'},{splits:{gate_n:199}},{cycles:run.cycles.slice(0,1)}]) {
    assert.equal(view.digitComparison({...run,...changed}),'');
  }
});
