// The images behind what a run learned. For every change that it kept: the training images it was written
// from, and apart from them the validation images whose answer turned with it. Beside the graph: the same
// for one rule. GET /api/experiments/<run>/images and GET /api/policy/images. A tap on an image opens
// every judge's answer (justifications.js).
(() => {
  'use strict';
  const { esc, count, label, pictureUrl } = window.rushStudyFormat;
  const FIRST = 12, LISTED = 8;
  const loaded = new Map(); // address -> its answer, or null when it could not be read
  const shown = new Map(); // `${run} ${k} ${image}` -> what the page knows of an image that it shows
  const plural = (n, word) => `${count(n)} ${word}${n === 1 ? '' : 's'}`;
  const these = (n, word) => (n === 1 ? `this ${word}` : `these ${plural(n, word)}`);
  const short = (value) => (value === null || value === undefined ? 'split' : value === 'not_gen_ai' ? 'photo' : label(value));

  // Calls `done` once the address is read. True when it already is.
  function read(address, done) {
    if (loaded.has(address)) return true;
    window.rushApiGetJson(address).catch(() => null).then((value) => { loaded.set(address, value); done(); });
    return false;
  }

  // Images in a row, each with a line under it. `tone` is good, risk or nothing.
  function row(cards) {
    const one = ({ run, k, id, src, head, line, tone, says }) => `<li><button type="button" class="photo${tone ? ` is-${tone}` : ''}"
        data-photo="${esc(id)}" data-photo-run="${esc(run)}" data-photo-k="${esc(k)}" aria-label="${esc(`${says} Open every answer.`)}" title="${esc(says)}">
        ${src ? `<img src="${pictureUrl(src)}" alt="" loading="lazy" decoding="async">` : '<i>No picture</i>'}<span>${head ? `<b>${esc(head)}</b> ` : ''}${esc(line)}</span></button></li>`;
    const list = (some) => `<ul class="photo-row">${some.map(one).join('')}</ul>`;
    return cards.length ? `${list(cards.slice(0, FIRST))}${cards.length > FIRST ? `<details class="photo-more"><summary>${count(cards.length - FIRST)} more</summary>${list(cards.slice(FIRST))}</details>` : ''}` : '';
  }

  const remember = (run, k, id, src, truth, votes) => shown.set(`${run} ${k} ${id}`, {
    image_id: id, run_id: run, repo_rel_path: src, sme_truth: truth, votes: votes.map(([model, said, sure]) => ({ model, label: said, confidence: sure }))
  });

  // A training image as the judges read it before the change.
  function evidence(run, k, { id, src, truth, votes }) {
    remember(run, k, id, src, truth, votes);
    const right = votes.filter(([, said]) => said === truth).length;
    const line = votes.length === 1 ? (right ? 'read right' : `read as ${short(votes[0][1])}`) : votes.length ? `${right} of ${votes.length} right` : '';
    return { run, k, id, src, head: short(truth), line, says: `${id}. Right answer: ${label(truth)}. ${votes.length ? `${count(right)} of ${plural(votes.length, 'judge')} had it right.` : ''}` };
  }
  // A validation image whose answer turned.
  function turned(run, k, { id, src, truth, said, after }, tone) {
    remember(run, k, id, src, truth, after);
    return { run, k, id, src, tone, line: `${short(said[0])} → ${short(said[1])}`, says: `${id}. Right answer: ${label(truth)}. Before: ${short(said[0])}. After: ${short(said[1])}.` };
  }
  const lean = (anchor, k) => ({ k, id: anchor.image_id, src: anchor.repo_rel_path, truth: anchor.sme_truth, votes: (anchor.votes || []).map((vote) => [vote.model, vote.label, vote.confidence]) });

  // What a change was written from. A pool of drafts (writers side by side) stores the images of the first
  // draft that was checked, and a draft without words is its labeled images. Drafts that were checked as one
  // stack (`parts`) have their images in the iterations that wrote them.
  // A step of the program itself, such as the second look of a pair growth, says what it did and names no images.
  const byProgram = (c, parts) => Boolean(c.note) && !parts.some((part) => (part.anchors || []).some((one) => one.repo_rel_path || one.sme_truth));
  function source(exp, c, parts) {
    const run = exp.experiment_id, screens = c.draft_screen?.screens || [];
    const draft = exp.pool?.find((one) => one.rule_id && one.rule_id === screens.at(-1)?.rule_id);
    const anchors = parts.flatMap((part) => (part.anchors || []).filter((one) => one.repo_rel_path || one.sme_truth).map((one) => lean(one, part.k)));
    const labeled = (draft?.examples || []).filter((one) => one.src).map((one) => (anchors.find((other) => other.src === one.src)
      || { id: one.src.split('/').pop().replace(/\.\w+$/, ''), src: one.src, truth: one.label, votes: [] }));
    const cards = (list) => list.map((one) => evidence(run, one.k ?? c.k, one));
    if (draft?.by_example && labeled.length) {
      return { title: `The change is ${these(labeled.length, 'labeled image')}`, note: 'The model had misread them. Now it sees them, with their right answers, before every image.', cards: cards(labeled) };
    }
    if (byProgram(c, parts)) return { title: 'No model wrote this change', note: c.note, cards: [] };
    const beside = parts.reduce((n, part) => n + (part.aligned_anchors || []).length, 0);
    const kept = beside ? ` The writer also saw ${count(beside)} that were read right.` : '';
    return {
      title: exp.pool && screens.length > 1 ? `The writer of the first draft saw ${these(anchors.length, 'training image')}` : `Written from ${these(anchors.length, 'training image')}`,
      note: anchors.length ? `${exp.judge_models?.length === 1 || anchors.every((one) => one.votes.length === 1) ? 'The model had misread them.' : 'At least one judge had misread each of them.'}${kept}` : 'The record names no images for this change.',
      cards: cards(anchors), also: labeled.length ? { title: `The rule shows the model ${plural(labeled.length, 'labeled image')}`, cards: cards(labeled) } : null
    };
  }

  // What turned on the validation images. `step` is nothing while it is on its way.
  function effect(exp, c, step) {
    const run = exp.experiment_id;
    if (step === undefined) return '<p class="photo-note">Reading the answers…</p>';
    if (!step?.n) return '<h6>What it turned</h6><p class="photo-note">This site does not hold this run’s answers for single validation images, so it can’t show which ones turned.</p>';
    const several = step.readings > 1;
    const group = (way, tone, words) => {
      const { n, images } = step[way];
      return n ? `<p class="photo-count"><b class="is-${tone}">${count(n)}</b> ${words}${images.length < n ? `<small>${count(images.length)} of them, taken evenly</small>` : ''}</p>${row(images.map((one) => turned(run, c.k, one, tone)))}` : `<p class="photo-count"><b>None</b> ${words}</p>`;
    };
    const by = step.judges > 1 ? ' by majority vote' : '';
    const alone = step.single.n ? `<details class="photo-more"><summary>${plural(step.single.n, 'image')} where only single judges changed their answer</summary>${row(step.single.images.map((one) => {
      const card = turned(run, c.k, one, '');
      const right = (votes) => votes.filter(([, said]) => said === one.truth).length;
      return { ...card, head: short(one.truth), line: `${right(one.before)} → ${right(one.after)} right` };
    }))}</details>` : '';
    return `<h6>What it turned, on ${plural(step.n, 'validation image')}</h6>
      <p class="photo-note">${several ? `Counted over ${count(step.readings)} readings of the images it changed.` : 'A few answers also turn when nothing changes, because a judge doesn’t always repeat itself.'}</p>
      ${group('right', 'good', `turned right${by}`)}${group('wrong', 'risk', `turned wrong${by}`)}${alone}`;
  }

  // What changed, one rule under the other. Of a long list the first ones, and the rest in a fold.
  function changes(rules, chip) {
    const list = (some) => `<ul class="change-rules">${some.map((rule) => `<li>${chip(rule.change)}<b>${esc(rule.title)}</b></li>`).join('')}</ul>`;
    if (rules.length <= LISTED + 4) return list(rules);
    return `${list(rules.slice(0, LISTED))}<details class="photo-more"><summary>${count(rules.length - LISTED)} more</summary>${list(rules.slice(LISTED))}</details>`;
  }

  // The block of the view "How it learned". `kept`: [{c, parts, rules: [{title, change}], facts}], `facts` in html.
  function block({ exp, kept, chip, selectedK }) {
    if (!kept.length) return '';
    const address = addressOf(exp), steps = loaded.get(address)?.steps;
    const cards = kept.map(({ c, parts, rules, facts }) => {
      const from = source(exp, c, parts);
      const step = loaded.has(address) ? steps?.find((one) => one.k === c.k) || null : undefined;
      return `<article class="change-card${c.k === selectedK ? ' is-current' : ''}">
        <header><span class="ui-kicker">Kept in iteration ${esc(c.k)}</span>${facts ? `<span class="change-facts">${facts}</span>` : ''}
          ${changes(rules, chip)}</header>
        <div class="change-pair">
          <div><h6>${esc(from.title)}</h6><p class="photo-note">${esc(from.note)}${rules.length > 1 && from.cards.length ? ` The record ties them to the ${rules.length} changes together, not to one of them.` : ''}</p>${row(from.cards)}
            ${from.also ? `<h6>${esc(from.also.title)}</h6>${row(from.also.cards)}` : ''}</div>
          <div>${effect(exp, c, step)}</div>
        </div></article>`;
    }).join('');
    return `<section class="change-images" aria-labelledby="changeImagesTitle">
      <h4 id="changeImagesTitle">The images behind each kept change</h4>
      <p>${kept.every(({ c, parts }) => byProgram(c, parts)) ? 'The images on which the run checked a change, and whose answer turned.' : 'First the training images a change was written from, then other images, on which the run checked it, and whose answer turned. No record says which image of the first group led to which of the second.'} Select one to read every answer.</p>
      ${cards}</section>`;
  }
  const addressOf = (exp) => `/api/experiments/${encodeURIComponent(exp.experiment_id)}/images${exp.status === 'running' ? `?at=${encodeURIComponent(exp.updated_at || '')}` : ''}`;

  // ---- one rule of the graph ----------------------------------------------------------------

  const ruleAddress = (area, version) => `/api/policy/images?area=${encodeURIComponent(area)}&version=${encodeURIComponent(version)}`;
  // Images whose answer a judge gave with this rule as its reason.
  const decided = (reply, images) => images.map((one) => {
    remember(reply.run, reply.k, one.id, one.src, one.truth, one.votes);
    const n = one.votes.length, line = reply.judges === 1 ? `read as ${short(one.votes[0][1])}` : `${one.right} of ${n} right`;
    return { run: reply.run, k: reply.k, id: one.id, src: one.src, tone: one.right === n ? 'good' : one.right ? '' : 'risk', head: short(one.truth), line,
      says: `${one.id}. Right answer: ${label(one.truth)}. ${plural(n, 'judge')} gave this rule as the reason, ${one.right} ${one.right === 1 ? 'was' : 'were'} right.` };
  });

  // Museum references are for readers only. They never enter the model prompt,
  // the sample gallery or the evidence drawer.
  const prosthetics = `<section class="rule-reference">
    <h4>Examples from the museum</h4>
    <div>
      <a href="prosthetic-arm.jpg" target="_blank" rel="noopener"><img src="prosthetic-arm.jpg" alt="Articulated iron forearm and hand">Prosthetic arm</a>
      <a href="prosthetic-leg.jpg" target="_blank" rel="noopener"><img src="prosthetic-leg.jpg" alt="Wooden leg with a joint at the knee">Prosthetic leg</a>
    </div>
    <p class="photo-note">A prosthetic joint can explain an unusual shape. That detail alone gives no reason to label a photo AI-generated.</p>
    <small>Museum references only. These photos illustrate the rule and sit outside the experiment. Science Museum, London, via Wellcome Images ·
      <a href="https://commons.wikimedia.org/wiki/File:Iron_artificial_arm,_Europe,_1560-1600_Wellcome_L0057510.jpg" target="_blank" rel="noopener">Arm</a> ·
      <a href="https://commons.wikimedia.org/wiki/File:Artificial_left_leg,_Europe,_1901-1940_Wellcome_L0057722.jpg" target="_blank" rel="noopener">Leg</a> ·
      <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a></small>
  </section>`;

  // A secondary citation records what the judge considered. Keep each reading
  // available, but show a photo only once per split, newest reading first.
  function mentions(reply, ruleId, records) {
    const groups = new Map();
    for (const item of [...records].sort((a, b) => b.k - a.k)) {
      const key = item.split + '/' + item.id;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(item);
      remember(reply.run, item.k, item.id, item.src, item.truth, item.votes);
    }
    const button = (item, earlier = false) => {
      const { k, id, src, split, status, truth, votes } = item;
      const part = split === 'training' ? 'Training' : 'Validation';
      const when = status === 'baseline' ? 'Baseline' : `Round ${k}${status === 'skipped' ? ' · skipped' : ''}`;
      const right = votes.filter(([, said]) => said === truth).length;
      const answer = votes.length === 1 ? `Called ${short(votes[0][1])}` : `${right} of ${votes.length} right`;
      const result = votes.length > 1 ? answer : right ? 'Correct' :
        (truth === 'not_gen_ai' && votes[0][1] === 'gen_ai' ? 'False alarm' : 'Incorrect');
      const context = `${part} · ${when}`;
      return `<button type="button" class="${earlier ? 'mention-earlier' : 'mention-photo'}"
        data-photo="${esc(id)}" data-photo-run="${esc(reply.run)}" data-photo-k="${esc(k)}"
        data-cited-rule="${esc(ruleId)}" data-reading="${esc(context)}"
        aria-label="${esc(`${context}. ${answer}. Correct label: ${label(truth)}. Open the judge’s reasoning.`)}">${earlier ? esc(when) :
          `<img src="${pictureUrl(src)}" alt="" decoding="async">
           <strong>${part}</strong><span>${esc(when)}</span><span class="mention-result">${esc(result)}</span>`}</button>`;
    };
    const tiles = [...groups.values()].map(([latest, ...rest]) =>
      `<li>${button(latest)}${rest.map(item => button(item, true)).join('')}</li>`).join('');
    return `<details class="rule-mentions">
      <summary>Where a judge cited this rule (${groups.size})</summary>
      <p class="photo-note">The rule came from the initial draft. A judge later cited it on these images while giving another rule as the main reason. The labels describe image origin only.</p>
      <ul>${tiles}</ul>
    </details>`;
  }

  // For the card of a rule. Empty where the site knows no run for this graph.
  function rule(area, version, id, done) {
    const address = ruleAddress(area, version);
    const examples = area === 'Generative_AI' && id === 'GA.exception.medical_prosthetic' ? prosthetics : '';
    if (!read(address, done)) return examples || '<p class="photo-note">Looking for its images…</p>';
    const reply = loaded.get(address);
    if (!reply?.run) return examples;
    const { from, decided: by, cited, mentions: history } = reply.rules[id] || {};
    const verb = { added: 'Added', modified: 'Reworded', removed: 'Removed' }[from?.change] || 'Changed';
    const source = from?.images.length ? `<h4>${verb} from ${these(from.images.length, 'training image')}</h4>${row(from.images.map((one) => evidence(reply.run, from.k, one)))}` : '';
    const answers = by?.n ? `<h4>The reason for ${plural(by.right + by.wrong, 'answer')}: ${count(by.right)} right, ${count(by.wrong)} wrong</h4>${row(decided(reply, by.images))}
      <p class="photo-note">Judges named this rule as their reason on ${count(by.n)} of the ${count(reply.n)} validation images.${by.images.length < by.n ? ` Here are ${count(by.images.length)}, taken evenly.` : ''}</p>` : '';
    const nothing = reply.names && !by?.n && !/\.root$/.test(id) ? `<p class="photo-note">No judge named this rule as the main reason for an answer on the ${count(reply.n)} validation images${history?.length ? ' in this version' : ''}${cited ? `. On ${count(cited)} of them it was cited beside another rule` : ''}.</p>` : '';
    const references = history?.length && !by?.n ? mentions(reply, id, history) : '';
    return examples + (source || answers || nothing || references ? `<div class="rule-images">${answers}${source}${references}${nothing}</div>` : '');
  }
  // A few images of a rule, for a list of rules.
  function few(area, version, id, done) {
    const address = ruleAddress(area, version);
    if (!read(address, done)) return '';
    const reply = loaded.get(address), one = reply?.run && reply.rules[id];
    const images = one?.decided?.images || [];
    return images.length ? row(decided(reply, images).slice(0, 5)) : '';
  }

  // Every answer about an image, or what the page knows of it when the site holds no more.
  async function open(button, run, k, known) {
    button.setAttribute('aria-busy', 'true');
    const record = await window.rushApiGetJson(`/api/experiments/${encodeURIComponent(run)}/images/${encodeURIComponent(k)}/${encodeURIComponent(known.image_id)}`).catch(() => known);
    button.removeAttribute('aria-busy');
    if (!button.isConnected) return;
    const { citedRule, reading } = button.dataset;
    if (!citedRule) { window.rushShowEvidence?.(record); return; }
    const votes = record === known ? known.votes.map(vote => ({ ...vote, policy_citations: [citedRule] })) : record.votes;
    window.rushShowEvidence?.({ ...record, votes, citedRule, reading });
  }
  document.addEventListener('click', (event) => {
    const button = event.target instanceof Element && event.target.closest('[data-photo]');
    if (!button) return;
    const { photo, photoRun, photoK } = button.dataset;
    open(button, photoRun, photoK, shown.get(`${photoRun} ${photoK} ${photo}`));
  });

  window.rushChangeImages = {
    block, rule, few, open,
    // Reads the answers of a run, then calls `done`, unless they are here already.
    load: (exp, done) => { read(addressOf(exp), done); }
  };
})();
