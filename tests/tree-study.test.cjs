const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');

const script = readFileSync(join(__dirname,'../web/tree-study.js'), 'utf8');

function fixture() {
  const direct = {correct:8, recall:.75, fpr:0, unanswered:0, cost_usd:.0123, wall_s:1.2};
  const final = {...direct, correct:7, recall:1, fpr:.5};
  const stump = {...direct, correct:4, recall:1, fpr:1, cost_usd:0, wall_s:null};
  const step = {
    k:1, seen:20, examples:8, status:'accepted', reason:'Passed', chosen:'Lines <clean>?',
    candidates:[{question:'Lines <clean>?',gini:.125,reason:null}],
    before:stump, after:final, fixed:3, lost:0, p:.125, cost_usd:.0123
  };
  const noSplit = {
    ...step, k:2, seen:40, status:'skipped', reason:'No gain', chosen:null,
    candidates:[{question:'Any <glare>?',gini:0,reason:'Too <small>'}],
    before:null,after:null,fixed:null,lost:null,p:null
  };
  const run = {
    model:'decisions/gpt-6-luna',experiment_id:'example-tree-a',direct_id:'example-direct-a',
    direct_question:'Is this AI?',cost_usd:.0456, direct, final, fixed:1,lost:2,steps:[step,noSplit],
    nodes:[{id:'r',question:step.chosen},{id:'r.y',label:'gen_ai'},{id:'r.n',label:'not_gen_ai'}]
  };
  const other = {
    ...run,model:'decisions/gemini-decision-2',experiment_id:'example-tree-b',direct_id:'example-direct-b',
    final:stump, fixed:1,lost:5, nodes:[{id:'r',label:'gen_ai'}],steps:[noSplit]
  };
  return {schema:'rush.tree-study/1',studies:[{area:'Generative_AI',train_n:40,n:10,batch:20,runs:[run,other]}]};
}

async function setup({demo='genai', search='', data=fixture()} = {}) {
  const report = {}, detail = {}, trial = {}, controls = {};
  const button = dataset => ({
    dataset, setAttribute(k,v) {this[k]=v;},
    addEventListener(k,v) {this[k]=v;},
    classList:{toggle(k,v) {this[k]=v;}}
  });
  const stage = {
    set innerHTML(s) {this.markup=s; controls.nodes=null;},
    get innerHTML() {return this.markup;},
    querySelector() {return detail;},
    querySelectorAll() {
      return controls.nodes ||= [...this.innerHTML.matchAll(/data-ts-node="([^"]*)"/g)].map(m => button({tsNode:m[1]}));
    }
  };
  const host = {
    dataset:{}, setAttribute() {},
    querySelector(id) {return {'#tsReport':report,'#tsStage':stage,'#tsTrial':trial}[id];},
    querySelectorAll(sel) {
      if (sel==='[data-ts-run]') return controls.runs ||= [0,1].map(tsRun => button({tsRun}));
      return controls.steps = [...report.innerHTML.matchAll(/data-ts-step="(\d+)"/g)].map(m => button({tsStep:m[1]}));
    }
  };
  const calls = [], mounted = [];
  const document = {
    currentScript:{src:'https://example.org/web/tree-study.js?v=sample'},
    createElement:() => host, getElementById:id => {
      assert.equal(id,'treeReportMount');
      return {appendChild:el => mounted.push(el.id)};
    }
  };
  const window = {rushActiveDemo:() => ({id:demo}),location:{search}};
  runInNewContext(script,{window,document,URL,fetch:async(url,options) => {
    calls.push([url,options.mode]); return {ok:true,json:async() => data};
  }});
  await new Promise(resolve => setImmediate(resolve));
  return {calls, mounted, host, report, detail, trial, stage, controls, study:await window.rushTreeStudy};
}

test('tree study stays in Findings, including when the lab initially opens a specific tree', async () => {
  assert.deepEqual((await setup({demo:'mnist'})).mounted,[]);
  assert.deepEqual((await setup({search:'?demo=genai&tree=example'})).mounted,['treeStudy']);
  const {calls,mounted,host,report} = await setup();
  assert.deepEqual(calls,[['https://example.org/web/tree-study.json?v=sample','same-origin']]);
  assert.deepEqual(mounted,['treeStudy']);
  assert.equal(host.dataset.ready,'true');
  assert.doesNotMatch(host.innerHTML,/Earlier tree explorer/);
  assert.match(report.innerHTML,/demo=genai&amp;tree=example-tree-a#policy-tree/);
  assert.match(report.innerHTML,/\$0\.0456 estimated training cost/);
  assert.match(report.innerHTML,/download>Download results/);
  assert.match(report.innerHTML,/75%/);
});

test('node details follow the path, proposals stay distinct from retained splits, and text is escaped', async () => {
  const {controls,detail,stage,trial} = await setup();
  assert.equal(controls.nodes.length,3);
  assert.match(detail.innerHTML,/Lines &lt;clean&gt;/);
  assert.doesNotMatch(stage.innerHTML,/<clean>/);
  assert.match(trial.innerHTML,/Gini gain 0\.1250/);
  assert.match(trial.innerHTML,/3 fixed · 0 newly wrong/);
  controls.nodes[2].click();
  assert.match(detail.innerHTML,/Q1 No → Photo/);
  assert.equal(controls.nodes[2]['aria-pressed'],'true');
  assert.equal(controls.nodes[0].classList['ts-path'],true);
  controls.steps[1].click();
  assert.match(trial.innerHTML,/No split reached validation/);
  assert.match(trial.innerHTML,/Too &lt;small&gt;/);
  assert.doesNotMatch(trial.innerHTML,/paired p|<glare>|null/);
});

test('changing model shows a constant tree accurately and does not reuse step evidence', async () => {
  const {controls,report,detail,trial,stage} = await setup();
  controls.runs[1].click();
  assert.match(report.innerHTML,/example-tree-b/);
  assert.match(stage.innerHTML,/0 questions/);
  assert.match(detail.innerHTML,/No split was kept/);
  assert.doesNotMatch(report.innerHTML,/undefined|null|NaN|example-tree-a/);
  assert.doesNotMatch(trial.innerHTML,/Passed/);
});

test('missing branches and malformed scores do not render as a measured tree', async () => {
  for (const alter of [r=>r.nodes.pop(),r=>r.final.correct=11]) {
    const data=fixture();
    alter(data.studies[0].runs[1]);
    const {host} = await setup({data});
    assert.match(host.textContent,/unavailable/);
    assert.equal(host.dataset.ready,undefined);
  }
});

test('a separate first-split comparison shows both sampling methods and stays with its router', async () => {
  const data = fixture();
  const r = data.studies[0].runs[0];
  r.final_id = 'final-read';
  r.sampling = {
    scan_n:80, scan_id:'new-scan', scan_cost_usd:.026,
    arms:[
      {method:'uncertain', n:12, mean_confidence:.51, errors:5, step:r.steps[1], experiment_id:'uncertain-example', cost_usd:.032},
      {method:'random', n:12, mean_confidence:.85, errors:2, step:r.steps[0], experiment_id:'random-example', cost_usd:.013}
    ]
  };
  const {controls,report,detail} = await setup({data});
  assert.match(report.innerHTML,/six AI images and six real photos/);
  assert.match(report.innerHTML,/85%<\/td><td>51%/);
  assert.match(report.innerHTML,/Direct errors<\/th><td>2<\/td><td>5/);
  assert.match(report.innerHTML,/data-ts-method="random"[\s\S]*?Passed[\s\S]*?data-ts-method="uncertain"[\s\S]*?No split reached validation/);
  assert.match(report.innerHTML,/Final reading · final-read/);
  assert.match(report.innerHTML,/\$0\.0260/);
  controls.runs[1].click();
  assert.doesNotMatch(report.innerHTML,/data-ts-method|final-read|new-scan/);
  assert.match(detail.innerHTML,/without an API call/);
  assert.match(report.innerHTML,/\$0\.0000/);
});

function treeModel(area='Generative_AI') {
  const script = ['tree-images.js','tree-view.js'].map(name=>readFileSync(join(__dirname,'../web',name),'utf8')).join('\n');
  const scope = {
    document:{getElementById:()=>({}),createElement:()=>({getContext:()=>null})},
    window:{rushActiveDemo:()=>({policyGraph:{area}})}
  };
  runInNewContext(script.replace('window.rushTreeView = {','window.rushTreeView = {studyTrees,firstSplitGeometry,'), scope);
  return scope.window.rushTreeView;
}

test('the picker draws every retained split from the recorded topology, including both sampling trials', async () => {
  const data = JSON.parse(readFileSync(join(__dirname,'../web/tree-study.json'),'utf8'));
  const {study}=await setup({data});
  const view = treeModel();
  const items = view.studyTrees(study);
  assert.equal(treeModel('MNIST_Digits').studyTrees(study).length,0);
  assert.equal(items.length,6);
  const [luna, gemini] = study.runs;
  const first = items.find(item=>!item.method && item.tree.questions);
  assert.equal(first.id,luna.experiment_id);
  assert.equal(first.tree.depth,1);
  assert.equal(first.tree.root.provenance.cycle,3);
  assert.equal(items.find(item=>item.id===gemini.experiment_id).tree.depth,0);
  for (const record of [luna, ...luna.sampling.arms]) {
    const {tree} = items.find(item=>item.id===record.experiment_id);
    assert.equal(tree.root.question,record.nodes.find(n=>n.id==='r').question);
    assert.equal(tree.root.yes.label,record.nodes.find(n=>n.id==='r.y').label);
    assert.equal(tree.root.no.label,record.nodes.find(n=>n.id==='r.n').label);
    const layout=view.firstSplitGeometry(tree,270);
    assert.equal(layout.nodes[0].lines.join(' '),tree.root.question);
    assert.ok(layout.nodes.every(n=>n.x-n.w/2>=0 && n.x+n.w/2<=layout.width && n.y-n.h/2>0 && n.y+n.h/2<=layout.height));
    assert.ok(layout.nodes[1].x+layout.nodes[1].w/2<layout.nodes[2].x-layout.nodes[2].w/2);
    assert.equal(layout.links.length,2);
    view.state.folded.add('r');
    assert.equal(view.firstSplitGeometry(tree,270).nodes.length,1);
    view.state.folded.clear();
  }
});
