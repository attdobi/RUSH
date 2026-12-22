(() => {
  const DOCS = 'https://github.com/attdobi/RUSH/blob/main/docs/';

  const MNIST_PROMPT = `You are RUSH's policy-graph MNIST digit labeler.

Classify the supplied image as one of the ten digit classes defined in
MNIST_Digits.v0.1, using ONLY the policy document and graph context
pack below. Do not import outside priors about MNIST, do not rely on
filenames, indices, or metadata. If the policy is silent on something
you observe, say so and abstain.

[IMAGE]
{{image}}

[POLICY DOCUMENT]
{{policy_document_markdown}}   # MD.root.md + MD.digit.0..9.md

[GRAPH CONTEXT PACK]
Nodes:
{{node_context}}               # id, title, positive criteria, distinguishing features
Confused-with edges:
{{confused_with_edges}}        # e.g. 8 ↔ 3, 8 ↔ 0, per MD.digit.8.md
Canonical examples:
{{canonical_examples}}         # empty in v0.1

Workflow (hidden reasoning; only the final JSON is returned):
1. Inspect the glyph. Note observable features: loops (enclosed
   regions), strokes, crossbars, tails, top/bottom bowls, symmetry.
2. For each MD.digit.N node, check whether the Positive criteria are
   satisfied.
3. If more than one node's positive criteria are satisfied, walk each
   confused_with edge and apply the Distinguishing feature that
   separates the pair (e.g. "8 vs 3: closed left side → 8; open left
   side → 3").
4. Commit to the digit whose criteria are most fully satisfied. If two
   or more remain tied, abstain.
5. Set difficulty by how many distinguishing steps you needed; set
   is_boundary=true if you traversed any confused_with edge; set
   confidence honestly.

Return EXACTLY this JSON shape and no extra text:
{
  "label": "0|1|2|3|4|5|6|7|8|9|abstain",
  "justification": "<policy-grounded rationale naming MD.digit.N and, if used, the confused_with sibling>",
  "difficulty": "low|medium|high",
  "confidence": <number in [0,1]>,
  "is_boundary": <true|false>
}`;

  const esc = value => String(value ?? '').replace(/[&<>'"]/g, char => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    "'": '&#39;',
    '"': '&quot;'
  }[char]));

  function activeDemo() {
    return typeof window.rushActiveDemo === 'function'
      ? window.rushActiveDemo()
      : { id: 'genai', title: 'GenAI Image Classification' };
  }

  const OUT = '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="M8 16 16 8M9.5 8H16v6.5"/></svg>';
  const COPY = '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="10" height="10" rx="2"/><path d="M15 9V7a2 2 0 0 0-2-2H7a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h2"/></svg>';

  function renderMnist() {
    return `
      <article class="provenance-card">
        <div class="provenance-card-head">
          <div>
            <p class="provenance-kicker ui-kicker">Round one draft</p>
            <h3>MNIST digits</h3>
          </div>
          <span class="provenance-status ui-chip">v0.1 · retired December 22, 2026</span>
        </div>
        <div class="provenance-grid">
          <section class="provenance-subsection">
            <h4 class="ui-kicker">Rules</h4>
            <p>New runs start from one question with no rules. This draft stays for reading the runs that started from it. Its guidelines describe strokes, loops and pairs of digits that are easy to confuse, including 4 and 9, 3 and 5, 7 and 1, and 8 and 3.</p>
          </section>
          <section class="provenance-subsection">
            <h4 class="ui-kicker">Drafting model</h4>
            <p>The original prompt specification credits an agent using <strong>Claude Opus 4-8</strong>. The agent used knowledge of digit shapes before any image was labeled.</p>
          </section>
        </div>
        <section class="provenance-subsection provenance-prompt-block">
          <div class="provenance-subsection-head">
            <h4 class="ui-kicker">Labeling prompt of round one</h4>
            <div class="provenance-actions">
              <button type="button" class="ui-btn ui-btn--sm provenance-copy" data-copy-prompt>${COPY}<span>Copy prompt</span></button>
              <a class="ui-btn ui-btn--sm" href="${DOCS}mnist-prompt-v0.md" target="_blank" rel="noopener">Read the specification${OUT}</a>
            </div>
          </div>
          <pre tabindex="0" aria-label="MNIST prompt text"><code>${esc(MNIST_PROMPT)}</code></pre>
        </section>
      </article>`;
  }

  function renderGenai() {
    return `
      <article class="provenance-card">
        <div class="provenance-card-head">
          <div>
            <p class="provenance-kicker ui-kicker">Round one draft</p>
            <h3>GenAI image classification</h3>
          </div>
          <span class="provenance-status ui-chip">v0.1 · retired December 22, 2026</span>
        </div>
        <div class="provenance-grid">
          <section class="provenance-subsection">
            <h4 class="ui-kicker">Rules</h4>
            <p>New runs start from one question with no rules. This draft of 17 guidelines was written by an AI model before any image was labeled. It stays for reading the runs that started from it.</p>
          </section>
          <section class="provenance-subsection">
            <h4 class="ui-kicker">Drafting model</h4>
            <p>New runs use <strong>GPT-6.3 Astra (medium)</strong> to draft one rule per step. Older runs name their own drafter in the run record.</p>
          </section>
        </div>
        <section class="provenance-subsection provenance-reference-block">
          <h4 class="ui-kicker">Labeling prompt of round one</h4>
          <p>The template defined the two image classes and asked judges to justify each answer with a rule.</p>
          <a class="ui-btn ui-btn--sm" href="${DOCS}llm-prompt-template.md" target="_blank" rel="noopener">Read the prompt template${OUT}</a>
        </section>
      </article>`;
  }

  // Copies the prompt text shown on the page. Nothing leaves the browser.
  async function copyPrompt(button) {
    const label = button.querySelector('span');
    let done = false;
    try {
      await navigator.clipboard.writeText(MNIST_PROMPT);
      done = true;
    } catch (error) {
      done = false;
    }
    if (!label) return;
    label.textContent = done ? 'Copied' : 'Copy failed';
    button.toggleAttribute('data-copied', done);
    window.setTimeout(() => {
      label.textContent = 'Copy prompt';
      button.removeAttribute('data-copied');
    }, 1800);
  }

  function renderProvenance() {
    const panel = document.getElementById('provenancePanel');
    if (!panel) return;
    const demo = activeDemo();
    panel.innerHTML = demo?.id === 'mnist' ? renderMnist() : renderGenai();
    panel.querySelector('[data-copy-prompt]')?.addEventListener('click', event => copyPrompt(event.currentTarget));
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', renderProvenance, { once: true });
  } else {
    renderProvenance();
  }

  document.getElementById('demoSelector')?.addEventListener('change', renderProvenance);
})();
