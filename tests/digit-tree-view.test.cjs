const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const scoped = require('./scope.cjs');
const d3 = require('../web/vendor/d3.v7.min.js');
const source = ['tree-images.js', 'tree-view.js'].map(name => readFileSync(join(__dirname, '../web', name), 'utf8')).join('\n');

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
async function fixture({search='', rows=[], detail=recorded(), fullest=null} = {}) {
  class Element {
    constructor() { this.dataset={}; this.style={}; this.classes={}; this.classList={toggle:(name,on)=>{ this.classes[name]=on; }}; this.listeners={}; }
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
      ...scoped('?archive=1'), rushFullest:fullest, location:{search}, dispatchEvent(){},
      rushActiveDemo:()=>({policyGraph:{area:'MNIST_Digits'}}),
      rushApiGetJson:async url=>{
        calls.push(url);
        if (url.startsWith('/api/tree-experiments?')) return {experiments:rows};
        if (url.startsWith('/api/tree-forests?')) return {forests:[]};
        if (url.endsWith('/texp-direct') || (fullest && url.endsWith('/'+fullest.tree))) return detail;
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

test('a picker lists recorded trees only, and a start with one question never opens by itself',async()=>{
  const {ids,view}=await fixture({rows:[{...summary,dry_run:true}]});
  assert.doesNotMatch(ids['#tvRun'].innerHTML,/Preview|One question/);
  assert.equal(ids['#tvRun'].value,'texp-direct');
  const none=await fixture();
  assert.equal(none.ids['#tvRun'].value,'');
  assert.equal(none.ids['#tvArchive'].hidden,true);
  assert.ok(none.view.state.versions[0].tree.questions>1,'without a run the drawing is the example, not one question');
  assert.ok(view);
});

test('the archive opens on the fullest tree of the dataset, not on the newest run',async()=>{
  const full='texp-20261220T043111-6391ea';
  const {ids,calls}=await fixture({rows:[summary,{...summary,experiment_id:full}],fullest:{tree:full}});
  assert.equal(ids['#tvRun'].value,full);
  assert.ok(calls.some(url=>url.endsWith(full)));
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

// Three questions go to validation together, then two more. Only the first stack is kept.
function stacked(last='rejected') {
  const grow = (from, version, at, question, yes, no) => {
    const tree = structuredClone(from);
    tree.version = version;
    tree.nodes = tree.nodes.filter(n => n.node_id !== at);
    tree.nodes.push({node_id:at,kind:'question',question,default_branch:'no',provenance:{cycle:Number(version.slice(1))}},leaf(at+'.y',yes),leaf(at+'.n',no));
    return tree;
  };
  const t0 = snapshot();
  const k1 = grow(t0,'k1','r.1','Is there a long top bar?','7','1');
  const k2 = grow(k1,'k2','r.1.n','Is there a base line?','2','1');
  const k3 = grow(k2,'k3','r.4','Is the top closed?','9','9');
  const k5 = grow(k2,'k5','r.4','Is there a loop?','9','4');
  const split = (leaf_id, question, more={}) => ({status:'accepted',leaf_id,chosen:{question},...more});
  const gate = {recall_before:.95,recall_after:.97,fpr_before:.005,fpr_after:.004};
  return {trees:{t0,k1,k2,k3,k5,t1:{...structuredClone(k2),version:'t1'}},experiment:{...summary,n_accepted:2,growth_stopped:'No leaf had enough mistakes left.',cycles:[
    {k:0},
    {k:1,splits:[split('r.1','Is there a long top bar?')],stack:{outcome:'kept',gated_at:3}},
    {k:2,splits:[split('r.1.n','Is there a base line?')],stack:{outcome:'kept',gated_at:3}},
    {k:3,splits:[split('r.4','Is the top closed?',{status:'cut',cut_reason:'Both answers predict 9.'})],stack:{outcome:'kept',gated_at:3},
      gate,stack_gate:{cycles:[1,2,3],outcome:'kept'},new_version:'t1'},
    {k:4,splits:[{status:'no_valid_split',leaf_id:'r.8',chosen:null}]},
    {k:5,splits:[split('r.4','Is there a loop?',{status:last === 'rejected' ? 'rejected' : 'stacked'})],stack:{outcome:last,gated_at:5},
      gate,stack_gate:{cycles:[5],outcome:last}}
  ]}};
}

test('a question asked in several branches has one number and says where else it stands',async()=>{
  const detail=recorded(), {t1}=detail.trees, asked='Is there a long top bar?';
  for (const [at,k,text,yes] of [['r.9',1,asked,'7'],['r.0',2,'Is it open?','6']]) {
    t1.nodes=t1.nodes.filter(n=>n.node_id!==at);
    t1.nodes.push({node_id:at,kind:'question',question:text,default_branch:'no',provenance:{cycle:k}},leaf(at+'.y',yes),leaf(at+'.n',at[2]));
  }
  t1.nodes.find(n=>n.node_id==='r.1').provenance={cycle:1};
  const {view,ids}=await fixture({rows:[summary],detail});
  const {tree,numbers}=view.state.versions[1];
  assert.deepEqual(['r','r.1','r.9','r.0'].map(id=>numbers.get(id)).join(' '),'1 2 2 3','numbers follow the order in which the run added the questions');
  assert.deepEqual([tree.questions,tree.different].join(' '),'4 3');
  assert.match(ids['#tvDepth'].textContent,/3 questions in 4 places · 13 paths · depth 2\. Depth counts the questions on the longest path\.$/);
  assert.equal(view.learnedCount(),2);
  const pick=id=>{ const target={dataset:{tvNode:id},closest(){return this;}}; Object.setPrototypeOf(target,Object.getPrototypeOf(ids['#tvPanel'])); ids['#tvPanel'].listeners.click({target}); };
  assert.equal(ids['#tvPanel'].classes['is-chosen'],false,'the card lies over the tree only for what the visitor chose');
  pick('r.9');
  assert.equal(ids['#tvPanel'].classes['is-chosen'],true);
  assert.match(ids['#tvPanel'].innerHTML,/Q1 · 9 → Q2.*Asked in 2 branches/s);
  pick('r.0');
  assert.doesNotMatch(ids['#tvPanel'].innerHTML,/Asked in/);
});

test('a tree that grew on a second look names its doubts, and counts only what the model is asked',async()=>{
  const doubt=(id,label,other)=>({node_id:id,kind:'question',label,question:`Is it in doubt between ${[label,other].sort().join(' and ')}?`,default_branch:'no',provenance:{settled_by:'look-alike'}});
  const ask=(id,label,text,k,place)=>({node_id:id,kind:'question',label,question:text,default_branch:'no',provenance:{cycle:k,place}});
  const tree=(version,...own)=>{ const t=snapshot(); t.version=version; if (own.length) t.nodes[0]={...t.nodes[0],question:`${question} An image in doubt is read again.`};
    t.nodes=t.nodes.filter(n=>!own.some(one=>one.node_id===n.node_id)); t.nodes.push(...own); return t; };
  const second=[doubt('r.3','3','5'),leaf('r.3.y','3'),doubt('r.3.n','3','8'),leaf('r.3.n.y','8'),leaf('r.3.n.n','3'),doubt('r.9','9','4'),leaf('r.9.y','9'),leaf('r.9.n','9')];
  const third=[...second.filter(n=>!['r.3.y','r.9.y'].includes(n.node_id)),ask('r.3.y','3','Is the top flat?',2,'3|5 3 '),leaf('r.3.y.y','5'),leaf('r.3.y.n','3'),ask('r.9.y','9','Is it open?',2,'4|9 9 '),leaf('r.9.y.y','4'),leaf('r.9.y.n','9')];
  const detail={experiment:{...summary,n_accepted:2,cycles:[{k:0},{k:1,splits:[{status:'accepted',leaf_id:'r.3',new_version:'t1'}]},{k:2,splits:[{status:'accepted',leaf_id:'r.3.y',new_version:'t2'},{status:'accepted',leaf_id:'r.9.y',new_version:'t2'}]}]},
    trees:{t0:tree('t0'),t1:tree('t1',...second),t2:tree('t2',...third)}};
  const {view,ids}=await fixture({rows:[summary],detail});
  const {numbers,tree:grown}=view.state.versions[2];
  assert.equal(['r','r.3.y','r.9.y','r.3'].map(id=>numbers.get(id)).join(' '),'1 2 3 ','the first question keeps its number when its wording changes');
  assert.equal([grown.questions,grown.places,grown.different].join(' '),'6 3 3');
  assert.match(ids['#tvDepth'].textContent,/^3 questions · 15 paths · depth 3\. Depth counts the questions and checks on the longest path\.$/);
  assert.equal(view.learnedCount(),2);
  const note=(i)=>{ view.showVersion(i); return ids['#tvVersions'].innerHTML; };
  assert.match(note(0),/The start: 1 question\./);
  assert.match(note(1),/Step 1 of 2\.<\/b> An answer in doubt gets a branch of its own, for 3 doubts\. There the model is asked again, /);
  assert.match(note(2),/Step 2 of 2\.<\/b> Added 2 questions\. Q2 asks: “Is the top flat\?”/);
  const pick=id=>{ const target={dataset:{tvNode:id},closest(){return this;}}; Object.setPrototypeOf(target,Object.getPrototypeOf(ids['#tvPanel'])); ids['#tvPanel'].listeners.click({target}); return ids['#tvPanel'].innerHTML; };
  assert.match(pick('r.9'),/Q1 · 9 → or 4\?.*The model is not asked this\. The labeled image that looks most like the new one settles it/s);
  assert.doesNotMatch(pick('r.9.y'),/The model is not asked this/);
  assert.match(pick('r.9.y'),/or 4\? · Yes → Q3.*When a router gives no usable answer/s);
  assert.match(pick('r.3'),/<b>or 8\?<\/b>/,'the next doubt has its name too');
});

test('a run that judges several questions together shows each addition and each check',async()=>{
  const {view,ids}=await fixture({rows:[summary],detail:stacked()});
  const versions=view.state.versions;
  assert.deepEqual(versions.map(v=>v.name).join(' '),'t0 k1 k2 k3 t1 k5 check5 t1');
  // Which record of image paths belongs to each frame. A dropped stack leaves the last kept tree.
  assert.deepEqual(versions.map(v=>v.traces.join('+')).join(' '),'t0 k1 k2 k3 t1+k3 k5 t1+k3 t1+k3');
  // The kept tree opens, and its question numbers have no gaps.
  assert.equal(view.state.index,versions.length-1);
  assert.equal(versions.at(-1).tree.questions,3);
  assert.deepEqual([...versions.at(-1).numbers.values()].sort().join(' '),'1 2 3');
  assert.match(ids['#tvVersions'].innerHTML,/The tree that was kept:<\/b> 3 questions, at most 3 for one image\./);
  // The largest tree stays one tap away from the kept one.
  assert.match(ids['#tvVersions'].innerHTML,/data-tv-version="3">The largest tree it grew: 4 questions, depth 3/);
  assert.match(ids['#tvRunNote'].textContent,/2 of 5 questions kept\. No leaf had enough mistakes left\./);
  const note=(i)=>{ view.showVersion(i); return ids['#tvVersions'].innerHTML; };
  assert.match(note(0),/>The start: 1 question\./);
  assert.match(note(3),/Step 3 of 6\.<\/b> Added Q4: “Is the top closed\?”.*The tree that was kept: 3 questions, depth 3/);
  assert.match(ids['#tvPanel'].innerHTML,/Added in iteration 3.*Taken out before validation: Both answers predict 9\./s);
  assert.deepEqual([...versions[3].waiting].sort().join(' '),'r.1 r.1.n r.4');
  assert.match(note(4),/Validation kept Q2 and Q3 and left out 1 other addition\. Recall 95\.0% → 97\.0%, FPR 0\.5% → 0\.4%/);
  assert.equal(versions[4].waiting.size,0);
  // The same place asks another question later, so it has another number.
  assert.match(note(5),/Added Q5: “Is there a loop\?”/);
  assert.match(note(6),/Validation dropped Q5\./);
  assert.equal(versions[6].tree,versions[4].tree);
  assert.match(ids['#tvPanel'].innerHTML,/Validation check.*Dropped/s);
});

test('questions on trial stay in the working tree, and the kept tree is still the result',async()=>{
  const {view,ids}=await fixture({rows:[summary],detail:stacked('on trial')});
  assert.equal(view.state.versions.at(-1).name,'t1');
  view.showVersion(6);
  assert.match(ids['#tvVersions'].innerHTML,/Validation could not confirm Q5 yet\. It stays on trial/);
  assert.equal(view.state.versions[6].tree.questions,4);
  view.showVersion(5);
  assert.match(ids['#tvPanel'].innerHTML,/Still on trial when growth ended\./);
});

test('the newest finished deep tree opens before older runs',async()=>{
  const deep={...summary,experiment_id:'texp-direct',grown_tree:{n_questions:5,max_depth:3}};
  const older={...summary,experiment_id:'texp-older'};
  const {ids}=await fixture({rows:[{...deep,experiment_id:'texp-running',status:'running'},older,deep],detail:stacked()});
  assert.equal(ids['#tvRun'].value,'texp-direct');
});

test('the first question of a digit run fits a phone and desktop with 10 distinct touch targets',async()=>{
  const {view}=await fixture({rows:[summary]});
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
