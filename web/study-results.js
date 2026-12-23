// Results for the December 21 development studies. Read aggregate reports only.
(() => {
  'use strict';
  const host = document.getElementById('studyResults');
  const demo = window.rushActiveDemo?.()?.id;
  if (!host || !['genai','mnist'].includes(demo)) return;
  if (window.rushActiveDemo().task) return; // The published studies read digits.
  const digits = demo === 'mnist';
  const src = new URL(document.currentScript.src);
  const file = name => new URL(name + '.json' + src.search, src).href;
  const load = async name => {
    const response = await fetch(file(name), {mode:'same-origin'});
    if (!response.ok) throw new Error('Missing study');
    return response.json();
  };
  const pct = n => Number((n*100).toFixed(3)) + '%';
  const panel = rows => rows.find(row => row.model==='panel');
  const sum = (rows,key) => rows.reduce((n,row)=>n+row[key],0);
  const valid = n => Number.isInteger(n) && n>=0 && n<=200;
  const link = (hash, text) => `<a href="#${hash}">${text} <span aria-hidden="true">→</span></a>`;
  const check = ok => {if (!ok) throw new Error('Unexpected study record');};

  function paired(step) {
    const {before,after,fixed,lost} = step.validation;
    const pair = step.screens[0].pair;
    check(!digits || (step.iteration===1 ? pair==='06' : pair==='68'));
    for (const row of [before,after]) {
      check(row.model==='panel' && valid(row.correct) && [row.recall,row.fpr].every(n=>Number.isFinite(n)&&n>=0&&n<=1));
      if (digits) check(valid(row.ties));
    }
    check(valid(fixed) && valid(lost) && before.correct+fixed-lost===after.correct && lost>fixed);
    const metric = (label,key) => `<div><dt>${label}</dt><dd>${pct(before[key])} → ${pct(after[key])}</dd></div>`;
    return `<div class="sr-pair">
      <div class="sr-line"><b>${digits?pair.split('').join(' vs '):'Proposed rule'}</b><strong>${before.correct} → ${after.correct} right</strong></div>
      <dl>${metric('Recall','recall')}${metric('False positive rate','fpr')}</dl>
      <p>${fixed} fixed · ${lost} newly wrong${digits?` · Ties ${before.ties} → ${after.ties}`:''}</p>
    </div>`;
  }

  function graph(r) {
    check(r.run_number===(digits?15:21) && r.area===(digits?'MNIST_Digits':'Generative_AI') &&
      r.n===200 && r.status==='completed' && r.steps.length===5 && r.train_batch===40 &&
      r.steps.every(s=>s.kept===false && s.screens[0].attempt===1));
    const start=panel(r.start), final=panel(r.final);
    check(valid(start.correct) && ['correct','recall','fpr'].every(k=>start[k]===final[k]));
    const tried=r.steps.filter(s=>s.validation);
    const first=r.steps.map(s=>s.screens[0]);
    const prior=sum(first.map(s=>panel(s.baseline)),'correct');
    const after=sum(first.map(s=>panel(s.rows)),'correct');
    const fixed=sum(first,'fixed'), lost=sum(first,'newly_wrong');
    check(tried.length===(digits?2:1) && [prior,after,fixed,lost].every(valid) && prior+fixed-lost===after);
    const drafted=r.steps.flatMap(s=>s.screens).length;
    const firstCount=digits ? 200-final.correct-final.ties : 100-final.caught;
    const secondCount=digits ? final.ties : final.false_alarms;
    check(valid(firstCount) && valid(secondCount) && final.correct+firstCount+secondCount===200);
    const dots = (count,kind) => `<i class="sr-${kind}"></i>`.repeat(count);
    return `<header class="sr-head">
      <div class="sr-meta">${digits?'MNIST digits':'GenAI images'} · Graph run ${r.run_number} · Dec 21, 2026</div>
      <h2>No graph rule passed validation</h2>
    </header>
    <div class="sr-main">
      <div class="sr-score">
        <div class="sr-line"><b>Simple prompt &amp; final policy</b><span>Same score</span></div>
        <div class="sr-total"><strong>${start.correct}</strong> / 200 correct</div>
        <div class="sr-dots" aria-hidden="true">${dots(final.correct,'ok')}${dots(firstCount,'miss')}${dots(secondCount,'flag')}</div>
        <div class="sr-key"><span>${firstCount} ${digits?'wrong digits':'AI images missed'}</span><span>${secondCount} ${digits?'ties':'real photos flagged'}</span></div>
        <p>${pct(final.recall)} recall · ${pct(final.fpr)} false positive rate</p>
      </div>
      <div class="sr-decisions">
        <div class="sr-flow"><span><b>${drafted}</b> drafts</span><span><b>${tried.length}</b> in validation</span><span><b>0</b> kept</span></div>
        <div class="sr-meta">Validation · paired rechecks</div>
        ${tried.map(paired).join('')}
        <p class="sr-why">${digits?'Both rules lost correct answers. A tie counts as a miss without flagging a wrong digit.':'The rule prevented three false alarms but missed five more AI images.'}</p>
      </div>
    </div>
    <div class="sr-train"><div><b>Training · first draft per batch</b><p>${prior} → ${after} right · ${fixed} fixed · ${lost} newly wrong</p></div>
      ${link('lab-traces','View traces')}</div>`;
  }

  function evidence(study, impact) {
    const report = impact?.[demo];
    check(impact?.schema==='rush.training-impact/1' && report?.run===study.run_number);
    const {misses,unanimous,lowest20,shownErrors}=report.coverage;
    check(valid(misses) && misses>0 && [unanimous,lowest20,shownErrors].every(n=>valid(n) && n<=misses));
    const steps=study.steps;
    check(misses===200-sum(steps.map(s=>panel(s.screens[0].baseline)),'correct'));
    const bars = (title,n)=>`<div class="sr-bar"><div class="sr-line">${title}<b>${n} / ${misses}</b></div>
      <div aria-hidden="true">${'<i></i>'.repeat(n)}${'<i class="empty"></i>'.repeat(misses-n)}</div></div>`;
    const rows=steps.map((s,i)=>{
      const screen=s.screens[0];
      check(s.iteration===i+1 && s.feedback_steps===i && s.feedback_verified===true &&
        [s.anchors.images,screen.fixed,screen.newly_wrong].every(valid));
      return `<tr><th scope="row">${i+1}</th><td>${s.anchors.images}</td><td>${s.feedback_steps}</td><td>${screen.fixed}</td><td>${screen.newly_wrong}</td></tr>`;
    });
    return `<div class="sr-more"><div>
      <h3>Which training errors did the drafter see?</h3>
      ${bars('Sent to the drafter',shownErrors)}
      ${bars('Among the 20 least confident',lowest20)}
    </div><div>
      <h3>All three judges agreed on ${unanimous} of ${misses} errors</h3>
      <p>Picking only the 20 images with the lowest average confidence would have missed ${misses-lowest20} errors. This comparison uses the original training votes.</p>
    </div></div>
    <details><summary>Feedback reached the drafter in steps 2–5</summary>
      <p>Each step included the outcome of every earlier step. The gate rejected ${digits?'the first two rules':'the rule at step 2'} on validation. Later proposals stopped in training.</p>
      <table aria-label="Training changes after the first draft of each step">
        <thead><tr><th scope="col">Step</th><th scope="col">Images<br>shown</th><th scope="col">Prior<br>results</th><th scope="col">Fixed</th><th scope="col">Lost</th></tr></thead>
        <tbody>${rows.join('')}</tbody>
      </table>
      <p>Fixed and lost count answers that changed on the first draft of each 40-image batch. These runs alone can’t tell us how much the feedback helped.</p>
    </details>`;
  }

  function treeStudy(trees) {
    const [luna,gemini]=trees.studies.find(s=>s.area==='Generative_AI' && s.n===200).runs;
    check(luna.model==='decisions/gpt-6-luna' && gemini.model==='decisions/gemini-decision-2' &&
      [luna,gemini].every(r=>valid(r.direct.correct) && valid(r.final.correct) && r.direct.correct>r.final.correct) &&
      gemini.nodes.length===1);
    return `<div class="sr-more">
      <div><h3>Direct questions beat both trees</h3>
        <p>On the Decisions API, Luna got <b>${luna.direct.correct}/200</b> right directly and ${luna.final.correct} with the tree. Gemini got <b>${gemini.direct.correct}</b> directly and ${gemini.final.correct} with a tree that kept no split.</p>
        ${link('policy-tree','Explore the tree')}</div>
    </div>`;
  }

  // This compared two prompts for the hand-written graph, so it stands in the archive.
  function promptStudy(prompts) {
    const byKey=key=>prompts.passes.find(p=>p.key===key);
    const detailed=byKey('standard'), short=byKey('compact_kg'), plain=byKey('plain');
    check(prompts.area==='Generative_AI' && prompts.n===200 &&
      [detailed,short,plain].every(row=>valid(row.caught) && valid(row.false_alarms) && row.unanswered===0) &&
      short.caught>detailed.caught && short.false_alarms>detailed.false_alarms);
    return `<div class="sr-more">
      <div><h3>Shorter instructions helped Luna</h3>
        <p>In a test on 200 images, recall rose from <b>${detailed.caught}% to ${short.caught}%</b> with the same hand-written graph attached. False alarms rose from ${detailed.false_alarms} to ${short.false_alarms}. Asking without the graph caught ${plain.caught}%.</p>
        ${link('lab-prompt','Inspect the prompts')}</div>
    </div>`;
  }

  function context() {
    return `<p class="sr-note">Three judges · 200 training images · 200 separate validation images. The protected benchmark stayed closed.</p>
    <details><summary>Estimated spend up to these studies · $51.52 across both datasets</summary>
      <p>The final $4.60 covered both graph runs and the GenAI tree comparison. Earlier experiments accounted for $46.92.</p>
      <div class="sr-money"><span>GenAI graph <b>$1.89</b></span><span>GenAI trees <b>$1.60</b></span><span>MNIST graph <b>$1.11</b></span></div>
      ${link('run-history','See what every run cost')}
    </details>
    <details><summary>What these scores measure</summary>
      <p>Luna, Gemini 3.5 Flash-Lite and Haiku voted on each image. Drafts that reached validation had paired rechecks. Scores for the starting policy can vary between readings. The unchanged policy carries forward its initial score.</p>
      ${digits?'<p>Recall and false positive rates are averages across the ten digits.</p>':''}
      <p>We replaced ${digits?52:3} earlier validation images used in prior training. Compare scores within each study. Repeated validation makes these findings exploratory.</p>
      ${link('lab-graph','Open the policy graph')}
    </details>`;
  }

  (async () => {
    const study=await load(digits?'digit-expanded':'cold-expanded');
    host.innerHTML=graph(study)+'<div id="evidenceReview"></div><div id="srExtra"></div>'+context();
    host.dataset.ready='true';
    window.rushPublishedBaseline?.(study, panel(study.start));
    const review=host.querySelector('#evidenceReview');
    load('training-impact').then(impact=>{
      review.innerHTML=evidence(study,impact);
      if (location.hash==='#evidenceReview') review.scrollIntoView({block:'start'});
    }).catch(()=>{review.textContent='Training feedback counts are unavailable.';});
    if (digits) return;
    const fill=async (el,name,html,what)=>{
      try { el.innerHTML=html(await load(name)); } catch { el.textContent=`The ${what} comparison is unavailable.`; }
    };
    await Promise.all([fill(host.querySelector('#srExtra'),'tree-study',treeStudy,'tree'),
      fill(document.getElementById('archivedPrompts'),'luna-audit',promptStudy,'prompt')]);
  })().catch(()=>{
    host.textContent='The latest graph comparison is unavailable.';
  });
})();
