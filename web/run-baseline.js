// Compare the first validation votes on the starting and last retained policies.
// Gate rechecks can change either score. They belong to the iteration ledger.
(() => {
  'use strict';
  const host = document.getElementById('runBaseline');
  if (!host) return;
  const rate = value => Number.isFinite(value) && value >= 0 && value <= 1;
  const version = value => typeof value === 'string' && /^v\d+\.\d+$/.test(value);
  const valid = (p, n) => p?.n === n && [p.correct,p.undecided].every(x=>Number.isInteger(x) && x>=0)
    && p.correct+p.undecided<=n && rate(p.recall) && rate(p.fpr);

  function panel(run, cycle) {
    const n = run.test_n;
    if (cycle.validation_panel !== undefined) {
      return valid(cycle.validation_panel,n) ? cycle.validation_panel : null;
    }
    // Older reports store accuracy over decided votes only. Never use their
    // rates on a partial subset. Step 1 can supply step 0's all-image rates
    // verbatim, before any draft, when the first panel had ties.
    const m = cycle.metrics?.test?.system;
    if (!Number.isInteger(m?.n) || m.n<=0 || m.n>n || !rate(m.accuracy)) return null;
    const correct = Math.round(m.accuracy*m.n);
    if (Math.abs(m.accuracy-correct/m.n)>1e-6) return null;
    let rates = run.area==='Generative_AI' ? m.per_class?.gen_ai
      : {recall:m.macro_recall, fpr:m.macro_fpr};
    if (m.n<n) {
      const initial=run.cycles.find(c=>c.k===1)?.drafter_feedback;
      if (cycle.k!==0 || run.gate_basis!=='all' || initial?.edit_history_rows!==0) return null;
      rates={recall:initial.current_recall, fpr:initial.current_fpr};
    }
    const p = {n, correct, undecided:n-m.n, recall:rates?.recall, fpr:rates?.fpr};
    return valid(p,n) ? p : null;
  }

  function comparison(run, audit) {
    const {cycles,base_version:base,current_version:current,test_n:n}=run;
    const initial = base==='v0.0' && run.cold_start===true ? 'Simple prompt v0.0'
      : base==='v0.1' ? 'Round one v0.1' : 'Starting policy '+base;
    const note = text => `<p><b>${initial}</b> · ${text}</p>`;
    if (run.test_mode!=='fixed') return note('No fixed validation set recorded for comparison.');
    const ids=run.splits?.test_ids;
    if (!Number.isInteger(n) || n<=0 || (ids && (!Array.isArray(ids) || ids.length!==n || new Set(ids).size!==n))) {
      return note('Validation size could not be verified.');
    }
    const live=run.status==='running' || run.status==='open';
    const start=cycles.find(c=>c.k===0);
    if (!start) return note(live ? 'Waiting for the first validation score.' : 'No validation score recorded.');
    const kept=cycles.filter(c=>c.status==='accepted').at(-1);
    if (kept ? kept.new_version!==current : current!==base) return note('No matching policy record.');
    if (kept) {
      const scorers=c=>JSON.stringify(Object.keys(c.metrics?.test || {}).sort());
      if (!audit.panelLeftOut(run).same(0,kept.k) || scorers(start)!==scorers(kept)) {
        return note('The judging panel changed.');
      }
      if ((start.validation_panel===undefined)!==(kept.validation_panel===undefined)) {
        return note('Full validation scores are unavailable.');
      }
    }
    const a=panel(run,start), b=kept ? panel(run,kept) : a;
    if (!a || !b) return note('Full validation scores are unavailable.');
    return run.k_max===0 ? reading({a,n,initial,live,area:run.area}) : table({a,b,n,initial,kept,live,current,area:run.area});
  }

  const averaged = area => area==='MNIST_Digits' ? ' Rates average all ten digits.' : '';

  // A run without steps has one policy, so there is nothing to compare it with.
  function reading({a,n,initial,live,area}) {
    const share=value=>Number((100*value).toFixed(3))+'%';
    return `<h3>${initial} · ${live ? 'First reading' : 'Starting policy only'}</h3>
      <table aria-label="First-pass validation scores">
        <thead><tr><th scope="col">Panel</th><th scope="col">Score</th></tr></thead>
        <tbody><tr><th scope="row">Correct</th><td>${a.correct}</td></tr><tr><th scope="row">Recall</th><td>${share(a.recall)}</td></tr>
          <tr><th scope="row"><abbr title="False positive rate">FPR</abbr></th><td>${share(a.fpr)}</td></tr></tbody>
      </table>
      <p>First pass on ${Number(n).toLocaleString('en-US')} fixed validation images. This run tried no edits.${averaged(area)}${a.undecided ? ` Undecided images count as misses (${a.undecided}).` : ''}</p>`;
  }

  function table({a,b,n,initial,kept,live,current,area}) {
    const row=(label,key,lower=false)=>{
      const count=key==='correct';
      const format=x=>count ? x : Number((100*x).toFixed(3))+'%';
      const delta=count ? b[key]-a[key] : Number((100*(b[key]-a[key])).toFixed(3));
      const tone=delta===0 ? '' : (lower ? delta<0 : delta>0) ? 'better' : 'worse';
      const sign=delta<0 ? '−' : delta>0 ? '+' : '';
      return `<tr><th scope="row">${label}</th><td>${format(a[key])}</td><td>${format(b[key])}</td>
        <td class="${tone}">${sign}${Math.abs(delta)}${count?'':' pp'}</td></tr>`;
    };
    const outcome=kept ? ' → '+current : live ? ' · No edits kept yet' : ' · No edits kept';
    const undecided=a.undecided||b.undecided
      ? ` Undecided images count as misses (${a.undecided} → ${b.undecided}).` : '';
    return `<h3>${initial}${outcome}</h3>
      <table aria-label="First-pass validation scores">
        <thead><tr><th scope="col">Panel</th><th scope="col">Step 0</th><th scope="col">${live?'Current':'Final'}</th><th scope="col">Change</th></tr></thead>
        <tbody>${row('Correct','correct')}${row('Recall','recall')}${row('<abbr title="False positive rate">FPR</abbr>','fpr',true)}</tbody>
      </table>
      <p>First pass on ${n} fixed validation images.${kept?'':' Scores carry forward unchanged.'} Rate changes in percentage points (pp).${averaged(area)}${undecided}</p>`;
  }

  // The two published studies ran outside the hosted run registry. Keep
  // their scores separate from the archived run selected by the picker.
  const published=document.getElementById('studyBaseline');
  const records=document.getElementById('previousRunRecords');
  const linked=records && new URLSearchParams(location.search).has('run');
  let selected=linked;
  document.getElementById('experimentSelect')?.addEventListener('change',()=>{
    selected=true;
    render();
  });
  window.rushPublishedBaseline=(study,score)=>{
    if (!published || study.area!==window.rushRunAudit?.area() || study.n!==200
        || !Number.isInteger(study.run_number) || !study.steps.every(s=>s.kept===false)) return;
    const a={...score,n:study.n,undecided:score.ties??0};
    if (!valid(a,study.n)) return;
    const name=study.area==='MNIST_Digits'?'MNIST':'GenAI';
    published.innerHTML=table({a,b:a,n:study.n,area:study.area,
      initial:name+' · Run '+study.run_number+' · Simple prompt'})
      + '<a href="#findings">See the proposed rules and results →</a>';
    render();
  };

  function render() {
    const audit=window.rushRunAudit, run=audit?.run(), context=window.rushRunContext;
    const eligible=context?.state==='ready' && run && context.run?.id===run.experiment_id
      && ['Generative_AI','MNIST_Digits','Flagged_Digits'].includes(run.area) && run.area===audit.area()
      && !run.dry_run && !run.corrupt_labels && Array.isArray(run.cycles) && run.cycles.every(c=>c && Number.isInteger(c.k))
      && version(run.base_version) && version(run.current_version);
    host.innerHTML=eligible ? comparison(run,audit) : '';
    host.hidden=!eligible;
    if (!published || !records) return;
    const direct=eligible && run.cold_start===true && run.base_version==='v0.0';
    published.hidden=!!(selected || direct || !published.innerHTML);
    if (direct || selected) records.open=true;
  }
  window.addEventListener('rush-run-changed',render);
  window.addEventListener('rush-audit-refresh',render);
  render();
})();
