const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const source = readFileSync(join(__dirname, '../web/tree-images.js'), 'utf8');

const row = (n, truth, answers, label = answers.endsWith('y') ? 'flag' : 'no_flag', judge = 'luna') => {
  const nodes = ['r'];
  [...answers].forEach(a => nodes.push(`${nodes.at(-1)}.${a}`));
  return {id:`hr1_validation_00${n}`,src:`pictures/${n}.png`,judge,truth,label,leaf:nodes.at(-1),
    path:[...answers].map((a,i)=>({node:nodes[i],answer:a==='y'?'yes':'no',p:.8,reason:i?null:'Two <loops>.'}))};
};
const SETS = {
  t1:[row(1,'flag','yy'),row(2,'no_flag','yy'),row(3,'no_flag','n'),row(4,'flag','n',null)],
  t2:[row(1,'flag','yn'),row(2,'no_flag','yn'),row(3,'no_flag','n'),row(4,'flag','y')]
};

// A few images at each place, as the server picks them (pipeline/web/tree_images.py).
const few = rows => {
  const nodes = {}, add = (node, side, at) => {
    const group = ((nodes[node] ||= {})[side] ||= {n:0,wrong:0,rows:[]});
    group.n += 1; group.wrong += rows[at].label === rows[at].truth ? 0 : 1; group.rows.push(at);
  };
  rows.forEach((one, at) => { one.path.forEach(step=>add(step.node, step.answer, at)); add(one.leaf, one.label === one.truth ? 'right' : 'wrong', at); });
  return {rows, nodes, answers:rows.length, judges:new Set(rows.map(one=>one.judge)).size};
};
// A first question with ten answers, as the digits have it. The keys are not in the order of the page.
SETS.t3 = [7,10,2,0].map((digit, i)=>({...row(i+1,'flag','y'),path:[{node:'r',answer:i === 1 ? 'unknown' : String(digit),p:null,reason:null}],leaf:`r.${digit}`}));
const LEARNED = {'r.y':{k:3,was:'no_flag',says:['flag'],readings:3,
  from:[{id:'trn_1',src:'pictures/a.png',truth:'flag'},{id:'trn_2',src:null,truth:'no_flag'}],
  right:{n:9,images:[{id:'val_7',src:'pictures/c.png'}]},wrong:{n:0,images:[]}}};

function page({traced=['t1','t2'], fail=0, version:first='t1'} = {}) {
  const calls = [], drawer = [], seen = {changed:0, closed:[]};
  let version = {name:first}, playing = false;
  const scope = {window:{rushStudyFormat:{label:v=>v, pictureUrl:path=>path}, rushShowEvidence:record=>drawer.push(record), rushApiGetJson:async url=>{
    calls.push(url);
    if (calls.length <= fail) throw Error('offline');
    const [, , , , , name] = url.split('/'), [set, some] = (name || '').split('?');
    return !set ? {learned:LEARNED} : some ? few(structuredClone(SETS[set])) : {images:structuredClone(SETS[set])};
  }}};
  runInNewContext(source, scope);
  const images = scope.window.rushTreeImages({
    esc:v=>String(v).replace(/</g,'&lt;'), icons:{close:'',prev:'',next:''}, label:v=>v, judge:v=>v,
    answer:v=>({yes:'Yes',no:'No'})[v] ?? v, number:()=>1, question:id=>`Question at ${id}`,
    version:()=>version, playing:()=>playing, changed:()=>{seen.changed+=1;}, closed:from=>seen.closed.push(from)
  });
  images.reset('texp-1',traced);
  const click = dataset => images.click({dataset});
  const settle = () => new Promise(resolve=>setImmediate(resolve));
  return {images, calls, seen, drawer, click, settle, show:name=>{version={name};}, play:on=>{playing=on;}};
}
const shown = html => [...html.matchAll(/data-tv-image="hr1_validation_00(\d) /g)].map(m=>m[1]).join('');

test('a card shows a few images by their answer at once, and all of them when somebody asks',async()=>{
  const {images,calls,click,settle}=page();
  assert.equal(calls.length,0);
  assert.match(images.block('r'),/Loading/);
  await settle();
  assert.deepEqual(calls,['/api/tree-experiments/texp-1/images','/api/tree-experiments/texp-1/images/t1?some=1']);
  const root=images.block('r');
  assert.match(root,/Yes<small>2, 1 wrong in the end<\/small>.*No<small>2, 1 wrong in the end<\/small>.*All 4 images start here/s);
  assert.equal(shown(root),'1234');
  assert.match(root,/data-tv-image="hr1_validation_002 luna"[^>]* class="is-wrong".*?<small>no_flag<\/small>/s);
  assert.match(images.block('r.n',true),/Right<small>1<\/small>.*Wrong<small>1<\/small>.*2 of 4 images end here/s);
  assert.match(images.block('r.y.n',true),/None of the 4 images end here/);
  assert.equal(calls.length,2);
  // Every image is on the card already, so there is nothing more to ask for here.
  assert.doesNotMatch(root,/data-tv-images="ask"/);

  assert.equal(click({tvImages:'ask'}),true);
  images.block('r'); await settle();
  assert.equal(calls.at(-1),'/api/tree-experiments/texp-1/images/t1');
  const all=images.block('r');
  assert.match(all,/All 4 images start here\. <b>2<\/b> get a wrong label in the end, shown first\./);
  assert.equal(shown(all),'2413');
  assert.match(images.block('r.y'),/2 of 4 images come through here\. <b>1<\/b> gets a wrong label in the end/);
  assert.match(images.block('r.n',true),/2 of 4 images end here\. <b>1<\/b> gets a wrong label, shown first/);
  assert.match(images.block('r.y.n',true),/None of the 4 images end here/);
});

test('a question with many answers has a line for each, in the order of the digits',async()=>{
  const {images,settle}=page({traced:['t1','t3'],version:'t3'});
  images.block('r'); await settle();
  const card=images.block('r');
  assert.match(card,/All 4 images start here/);
  assert.deepEqual([...card.matchAll(/<div class="tv-side"><h6>([^<]+)<small>1<\/small><small>all right<\/small>/g)].map(m=>m[1]),['0','2','7','No answer']);
  assert.equal(shown(card),'4312');
});

test('a learned question shows the images it was written from, and apart from them those that it turned',async()=>{
  const {images,settle,click,drawer,show}=page();
  images.block('r.y'); await settle();
  const card=images.block('r.y');
  assert.match(card,/iteration 3\. Before it, every image that came here was called no_flag\. Now it can also be called flag\./);
  assert.match(card,/Written from<small>2 training images.*data-tv-behind="trn_1".*validation images with and without it, 3 times.*Turned right<small>9, 1 shown<\/small>.*data-tv-behind="val_7"/s);
  // An image that the site does not show is counted, not drawn.
  assert.doesNotMatch(card,/trn_2|Turned wrong/);
  assert.equal(click({tvBehind:'trn_1',src:'pictures/a.png',truth:'flag',words:'A training image.'}),true);
  assert.deepEqual({...drawer[0],votes:0},{image_id:'trn_1',repo_rel_path:'pictures/a.png',sme_truth:'flag',run_id:'texp-1',votes:0,note:'A training image.'});
  // The questions of the first draft have no such images.
  assert.doesNotMatch(images.block('r'),/Written from/);
  assert.doesNotMatch(card,/for another place/);
  // A question from the pool can have been written for another branch, and the record can lack its images.
  Object.assign(LEARNED['r.y'],{written:{k:1,label:'nine'},from:[]});
  assert.match(images.block('r.y'),/iteration 3\. It was written in iteration 1 for another place in the tree, where images were called nine, and then tried here\. Before it.*The record does not name the images that its writer saw/s);
  Object.assign(LEARNED['r.y'],{written:null,from:[{id:'trn_1',src:'pictures/a.png',truth:'flag'}]});
  // A step without the way of its images still shows what its question was written from.
  show('k3');
  assert.match(images.block('r.y'),/kept no answers of single images for this step.*Written from/s);
});

test('an image shows its label, every answer and the way to the next one',async()=>{
  const {images,click,settle,seen,show}=page();
  images.block('r'); await settle();
  assert.equal(images.leaf(),null);
  click({tvImage:'hr1_validation_002 luna',tvFrom:'r.y'});
  assert.equal(images.leaf(),'r.y.y');
  let card=images.card();
  assert.match(card,/hr1_validation_002/);
  assert.match(card,/>Wrong<.*The tree says<\/dt><dd>flag<.*Its label<\/dt><dd>no_flag</s);
  assert.match(card,/data-tv-node="r"[^>]*>.*Question at r<.*is-yes">Yes<small>80%<.*<q>Two &lt;loops>\.<\/q>.*Question at r\.y</s);
  assert.match(card,/data-by="1" disabled.*2 of 2/s);
  click({tvImages:'step',by:'-1'});
  card=images.card();
  assert.match(card,/hr1_validation_001.*>Right<.*data-by="-1" disabled.*1 of 2/s);
  // The same image in another version of the tree, once its paths are there.
  show('t2');
  assert.equal(images.card(),'');
  await settle();
  assert.equal(images.leaf(),'r.y.n');
  // A version without a record of the paths says so, and the image comes back after it.
  show('k3');
  assert.equal(images.card(),'');
  assert.match(images.block('r'),/kept no answers of single images for this step/);
  show('t1');
  assert.equal(images.leaf(),'r.y.y');
  click({tvImages:'close'});
  assert.deepEqual(seen.closed,['r.y']);
  assert.equal(images.card(),'');
});

test('an unanswered question has no label, and playing or an old run shows no images',async()=>{
  const {images,click,settle,play}=page();
  click({tvImages:'ask'}); images.block('r'); await settle();
  click({tvImage:'hr1_validation_004 luna',tvFrom:'r.n'});
  assert.match(images.card(),/>Wrong<.*<dd>No answer</s);
  images.leave();
  assert.equal(images.card(),'');
  play(true);
  assert.equal(images.block('r'),'');
  const old=page({traced:null});
  old.images.block('r'); await old.settle();
  assert.equal(old.images.block('r'),'');
  assert.deepEqual(old.calls,['/api/tree-experiments/texp-1/images']);
  assert.equal(click({tvNode:'r'}),false);
});

test('an open image is found again in a version whose few images are others',async()=>{
  const {images,calls,click,settle,show}=page();
  images.block('r'); await settle();
  click({tvImage:'hr1_validation_009 luna',tvFrom:'r.y'});
  assert.equal(images.leaf(),null); await settle();
  assert.equal(calls.at(-1),'/api/tree-experiments/texp-1/images/t1');
  SETS.t2.push(row(9,'flag','yy'));
  show('t2'); images.leaf(); await settle();
  assert.equal(images.leaf(),'r.y.y');
  SETS.t2.pop();
});

test('a failed load can be tried again',async()=>{
  const {images,calls,click,settle}=page({fail:2});
  images.block('r'); await settle();
  assert.match(images.block('r'),/could not be loaded.*Try again/s);
  images.block('r');
  assert.equal(calls.length,2);
  click({tvImages:'retry'}); images.block('r'); await settle();
  assert.match(images.block('r'),/All 4 images/);
});
