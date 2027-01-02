const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const read = name => readFileSync(join(__dirname, '../web', name), 'utf8');

function page(replies = {}) {
  const calls = [], drawer = [], clicks = [];
  class Element {}
  const scope = {Element, window:{
    rushShowEvidence:record=>drawer.push(record),
    rushApiGetJson:async url=>{ calls.push(url); if (!(url in replies)) throw Error('404'); return structuredClone(replies[url]); }
  }, document:{addEventListener:(_, run)=>clicks.push(run)}};
  runInNewContext(read('study-format.js'), scope);
  runInNewContext(read('change-images.js'), scope);
  const images = scope.window.rushChangeImages;
  const tap = async dataset => {
    const button = Object.assign(new Element(), {dataset, isConnected:true, setAttribute(){}, removeAttribute(){}, closest:()=>button});
    clicks.forEach(run=>run({target:button}));
    await new Promise(resolve=>setImmediate(resolve));
  };
  const load = exp => new Promise(resolve=>images.load(exp, resolve));
  return {images, calls, drawer, tap, load};
}
const vote = (model, label) => ({model, label, confidence:.9});
const anchor = (id, truth, ...said) => ({image_id:id, repo_rel_path:`pictures/${id}.png`, sme_truth:truth, votes:said.map((label, i)=>vote(`judge-${i}`, label))});
const block = (images, exp, more = {}, selectedK) => images.block({exp, selectedK, chip:change=>`[${change}]`, kept:exp.cycles.filter(c=>c.status === 'accepted')
  .map(c=>({c, parts:[c], rules:[{title:'Look at hands', change:'added'}], facts:'', ...more}))});

const PHOTOS = {experiment_id:'exp-1', status:'completed', judge_models:['a','b','c'], cycles:[{k:0}, {k:2, status:'accepted',
  anchors:[anchor('t1','gen_ai','gen_ai','not_gen_ai','not_gen_ai')], aligned_anchors:[anchor('t2','gen_ai','gen_ai')]}]};
const card = (id, truth, was, now) => ({id, src:`pictures/${id}.png`, truth, said:[was, now], before:[['a',was,.8],['b',truth,.9]], after:[['a',now,.8],['b',truth,.9]]});
const PHOTO_STEPS = {steps:[{k:2, n:50, readings:1, judges:3, right:{n:1, images:[card('v1','gen_ai','not_gen_ai','gen_ai')]},
  wrong:{n:0, images:[]}, single:{n:2, images:[card('v2','gen_ai',null,'gen_ai')]}}]};

test('a kept change keeps apart the images it was written from and those whose answer turned', async () => {
  const {images, load} = page({'/api/experiments/exp-1/images':PHOTO_STEPS});
  assert.match(block(images, PHOTOS), /Reading the answers/);
  await load(PHOTOS);
  const html = block(images, PHOTOS);
  const [left, right] = html.split('What it turned');
  assert.match(left, /Written from this training image<.*At least one judge had misread each of them\. The writer also saw 1 that were read right\./s);
  assert.match(left, /data-photo="t1".*<b>AI<\/b> 1 of 3 right/s);
  assert.match(right, /on 50 validation images.*<b class="is-good">1<\/b> turned right by majority vote.*photo → AI.*<b>None<\/b> turned wrong/s);
  assert.match(right, /2 images where only single judges changed their answer.*data-photo="v2".*<b>AI<\/b> 1 → 2 right/s);
  assert.match(html, /No record says which image of the first group led to which of the second/);
  assert.doesNotMatch(html, /is-current/);
  assert.match(block(images, PHOTOS, {}, 2), /change-card is-current/);
  // Several rules of one iteration share the evidence.
  assert.match(block(images, PHOTOS, {rules:[{title:'A',change:'added'},{title:'B',change:'modified'}]}), /ties them to the 2 changes together, not to one of them/);
});

test('a step that no model wrote says what it did, and a long list of changes is folded', async () => {
  const {images, load} = page({'/api/experiments/exp-1/images':PHOTO_STEPS});
  await load(PHOTOS);
  const own = {...PHOTOS, cycles:[{k:0}, {k:2, status:'accepted', note:'An image in doubt is read again.', anchors:[]}]};
  assert.match(block(images, own), /<h6>No model wrote this change<\/h6><p class="photo-note">An image in doubt is read again\.<\/p>\s*<\/div>/);
  assert.match(block(images, own), /<p>The images on which the run checked a change, and whose answer turned\. Select one to read every answer\.<\/p>/);
  const silent = {...own, cycles:[{k:0}, {k:2, status:'accepted', anchors:[]}]};
  assert.match(block(images, silent), /The record names no images for this change/, 'without a note the gap stays visible');
  assert.match(block(images, silent), /<p>First the training images a change was written from, then other images/);
  const changes = n => Array.from({length:n}, (_, i)=>({title:`Pair ${i}`, change:'added'}));
  assert.doesNotMatch(block(images, own, {rules:changes(12)}), /more<\/summary>/);
  const [first, rest] = block(images, own, {rules:changes(43)}).split('<summary>35 more</summary>');
  assert.ok(first.includes('Pair 7<') && !first.includes('Pair 8<') && rest.includes('Pair 8<') && rest.includes('Pair 42<'));
});

test('a run without stored answers says so, and one that kept nothing shows nothing', async () => {
  const {images, load} = page({'/api/experiments/exp-1/images':{steps:[{k:2, n:0}]}});
  await load(PHOTOS);
  assert.match(block(images, PHOTOS), /Written from.*does not hold this run’s answers for single validation images/s);
  assert.equal(images.block({exp:PHOTOS, kept:[], chip:String}), '');
  const offline = page();
  await offline.load(PHOTOS);
  assert.match(block(offline.images, PHOTOS), /does not hold this run’s answers/);
});

test('a rule that is its labeled digits says so, and a rule in words shows its own beside its evidence', async () => {
  const pool = [{rule_id:'k1', examples:[{label:'8', src:'pictures/t1.png'}, {label:'2', src:'pictures/t9.png'}]},
    {rule_id:'k2', by_example:true, examples:[{label:'8', src:'pictures/t3.png'}]}];
  const digits = {experiment_id:'exp-2', status:'completed', judge_models:['a'], pool, cycles:[{k:0},
    {k:1, status:'accepted', draft_screen:{screens:[{rule_id:'k1'}]}, anchors:[anchor('t1','8','2')]},
    {k:2, status:'accepted', draft_screen:{screens:[{rule_id:'k2'}]}, anchors:[anchor('t3','8','9')]}]};
  const turned = {n:387, images:[card('v1','8','2','8')]};
  const {images, load} = page({'/api/experiments/exp-2/images':{steps:[1,2].map(k=>({k, n:10000, readings:3, judges:1, right:turned, wrong:{n:0, images:[]}, single:{n:0, images:[]}}))}});
  await load(digits);
  const [, words, example] = block(images, digits).split('<article');
  assert.match(words, /Written from this training image<.*The model had misread them\..*<b>8<\/b> read as 2.*The rule shows the model 2 labeled images.*data-photo="t9"/s);
  assert.match(example, /The change is this labeled image<.*<b>8<\/b> read as 9/s);
  assert.doesNotMatch(example, /Written from|The rule shows/);
  assert.match(example, /Counted over 3 readings.*387<\/b> turned right<small>1 of them, taken evenly.*2 → 8/s);
});

test('a tap opens every answer, or what the page knows where the site holds no more', async () => {
  const full = {image_id:'v1', votes:[{label:'gen_ai', justification:'Six fingers.'}], before:[{label:'not_gen_ai'}]};
  const {images, load, tap, drawer, calls} = page({'/api/experiments/exp-1/images':PHOTO_STEPS, '/api/experiments/exp-1/images/2/v1':full});
  await load(PHOTOS);
  block(images, PHOTOS);
  await tap({photo:'v1', photoRun:'exp-1', photoK:'2'});
  assert.deepEqual(JSON.parse(JSON.stringify(drawer[0])), full);
  await tap({photo:'t1', photoRun:'exp-1', photoK:'2'});
  assert.equal(calls.at(-1), '/api/experiments/exp-1/images/2/t1');
  assert.equal(drawer[1].repo_rel_path, 'pictures/t1.png');
  assert.equal(drawer[1].votes.length, 3);
});

test('the card of a rule shows the answers it decided and the images it was written from', async () => {
  const address = '/api/policy/images?area=Generative_AI&version=v5.3';
  const rules = {
    'GA.hands':{from:{k:2, change:'added', images:[{id:'t1', src:'a.png', truth:'gen_ai', votes:[['a','not_gen_ai',.9],['b','gen_ai',.9]]}]}, cited:3,
      decided:{n:2, right:3, wrong:1, images:[{id:'v1', src:'b.png', truth:'gen_ai', right:2, votes:[['a','gen_ai',.9],['b','gen_ai',.9]]}, {id:'v2', src:'c.png', truth:'not_gen_ai', right:0, votes:[['a','gen_ai',.9]]}]}},
    'GA.eyes':{cited:4, decided:{n:0, right:0, wrong:0, images:[]}}};
  const {images} = page({[address]:{run:'exp-1', k:3, n:50, judges:2, names:true, rules}});
  await new Promise(done=>assert.match(images.rule('Generative_AI','v5.3','GA.hands',done), /Looking/));
  const card = images.rule('Generative_AI','v5.3','GA.hands');
  assert.match(card, /The reason for 4 answers: 3 right, 1 wrong.*photo is-good.*data-photo="v1".*2 of 2 right.*photo is-risk.*data-photo="v2".*0 of 1 right.*on 2 of the 50 validation images\..*Added from this training image<.*data-photo="t1".*1 of 2 right/s);
  assert.match(images.rule('Generative_AI','v5.3','GA.eyes'), /No judge named this rule.*On 4 of them it was cited beside another rule/);
  assert.match(images.rule('Generative_AI','v5.3','GA.text'), /No judge named this rule[^<]*images\.</);
  assert.equal(images.rule('Generative_AI','v5.3','GA.root'), '');
  assert.match(images.few('Generative_AI','v5.3','GA.hands'), /data-photo="v2"/);
  assert.equal(images.few('Generative_AI','v5.3','GA.eyes'), '');
});

test('secondary citations show one photo per split and open the exact reading, including the baseline', async () => {
  const address = '/api/policy/images?area=Generative_AI&version=v5.3';
  const id = 'GA.exception.medical_prosthetic';
  const photo = (k, split, status, image = 'a') => ({id:image, k, src:'photos/' + image + '.jpg', split, status,
    truth:'not_gen_ai', votes:[['one', k === 1 ? 'not_gen_ai' : 'gen_ai', .95, 'GA.hands']]});
  const mentions = [photo(0,'validation','baseline'),photo(1,'validation','skipped','b'),
    photo(2,'validation','accepted'),photo(3,'training','accepted','c')];
  const record = {image_id:'a', votes:[{labeler_id:'a'},{labeler_id:'one', policy_citations:[id]}]};
  const {images,calls,drawer,tap} = page({[address]:{run:'exp-1', k:3, n:50, judges:5, names:true, rules:{[id]:{mentions}}},
    '/api/experiments/exp-1/images/0/a':record});
  await new Promise(done=>images.rule('Generative_AI','v5.3',id,done));
  const html = images.rule('Generative_AI','v5.3',id);
  assert.equal(html.match(/<img src="\/api\/thumbnail/g).length,3);
  const [refs, history] = html.split('<details class="rule-mentions">');
  assert.match(refs,/Prosthetic arm.*Prosthetic leg.*Museum references only.*CC BY 4\.0/s);
  assert.doesNotMatch(refs,/data-photo/);
  assert.match(history,/initial draft/);
  assert.equal(html.match(/data-photo-k=/g).length,4);
  assert.match(html,/Training.*Round 3.*False alarm.*Validation.*Round 2.*Baseline.*Round 1 · skipped.*Correct/s);
  assert.match(html,/No judge named this rule.*50 validation images/);
  assert.equal(images.few('Generative_AI','v5.3',id),'');
  await tap({photoRun:'exp-1',photo:'a',photoK:'0',citedRule:id,reading:'Validation · Baseline'});
  assert.equal(calls.at(-1),'/api/experiments/exp-1/images/0/a');
  assert.equal(drawer[0].citedRule,id);
  assert.equal(drawer[0].reading,'Validation · Baseline');
  assert.equal(drawer[0].votes.length,2);
});

test('an image of the trail knows its iteration, and all answers are loaded only to look one up', async () => {
  const js = read('experiment.js'), loaded = [], scope = {loadMisalignmentRecords:async run=>{
    loaded.push(run);
    return [{image_id:'t1', sme_truth:'gen_ai', votes:[{labeler_id:'judge-0', label:'gen_ai', justification:'Six fingers'}]}, {image_id:'t9', votes:[]}];
  }};
  runInNewContext(`${js.slice(js.indexOf('  const ofIteration'), js.indexOf('  async function fetchProposalDiffs'))}; this.fetchAnchors = fetchAnchors;`, scope);
  const whole = anchor('t2','gen_ai','gen_ai');
  for (const [name, cycle, ids, asks] of [
    ['whole', {anchors:[whole]}, ['t2'], 0], ['one without its answers', {anchors:[whole, {image_id:'t1'}]}, ['t2', 't1'], 1],
    ['only ids', {anchor_ids:['t1']}, ['t1'], 1], ['none', {anchors:[], anchor_ids:[]}, [], 0]]) {
    loaded.length = 0;
    const images = await scope.fetchAnchors({k:5, train_run_id:'pass', ...cycle});
    assert.deepEqual([images.map(one=>`${one.image_id} ${one.k}`).join(), loaded.length], [ids.map(id=>`${id} 5`).join(), asks], name);
    if (asks) assert.equal(images.at(-1).votes[0].justification, 'Six fingers');
  }
});

test('a graph without a run of its own shows no images', async () => {
  const {images} = page({'/api/policy/images?area=A&version=v1':{run:null, rules:{}}});
  await new Promise(done=>images.rule('A','v1','x',done));
  assert.equal(images.rule('A','v1','x') + images.few('A','v1','x'), '');
});

test('reference photos stay separate from experiment data, even with no saved answers', async () => {
  const {images} = page();
  const id = 'GA.exception.medical_prosthetic';
  await new Promise(done=>images.rule('Generative_AI','v0.1',id,done));
  const references = images.rule('Generative_AI','v0.1',id);
  for (const file of ['prosthetic-arm.jpg', 'prosthetic-leg.jpg']) {
    assert.ok(references.includes(file));
    assert.ok(read(file).length > 1000);
  }
  assert.doesNotMatch(references,/data-photo|data-reading|rule-mentions/);
  assert.equal(images.rule('Generative_AI','v0.1','GA.hands'),'');
});

test('the view is open from the start, and its images stand under the graph as well as in the trail', () => {
  const html = read('index.html');
  const view = html.slice(html.indexOf('<details id="runTimeline" open>'));
  const at = ['id="experimentKgCycles"', 'id="keptImages"', '<section id="lab-history"', '</details>', 'id="trainingTraces"'].map(part => view.indexOf(part));
  assert.ok(at.every((place, i) => place > (at[i - 1] ?? 0)), at.join(' '));
});
