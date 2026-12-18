(() => {
  const DEFAULT_GROW_MODEL = 'openai/gpt-5.5';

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

  function renderMnist() {
    return `
      <article class="provenance-card">
        <div class="provenance-card-head">
          <div>
            <p class="provenance-kicker">Initial policy</p>
            <h3>MNIST digits</h3>
          </div>
          <span class="provenance-status">Version 0.1</span>
        </div>
        <div class="provenance-grid">
          <section class="provenance-subsection">
            <h4>Starting rules</h4>
            <p>The first guidelines describe strokes, loops and pairs of digits that are easy to confuse, including 4 and 9, 3 and 5, 7 and 1, and 8 and 3.</p>
          </section>
          <section class="provenance-subsection">
            <h4>Drafting model</h4>
            <p>The original prompt specification credits an agent using <strong>Claude Opus 4-8</strong>. The agent used knowledge of digit shapes before image labeling began.</p>
          </section>
        </div>
        <section class="provenance-subsection provenance-prompt-block">
          <div class="provenance-subsection-head">
            <h4>Initial labeling prompt</h4>
            <a href="../docs/mnist-prompt-v0.md">Read the specification</a>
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
            <p class="provenance-kicker">Policy source</p>
            <h3>GenAI image classification</h3>
          </div>
        </div>
        <div class="provenance-grid">
          <section class="provenance-subsection">
            <h4>Starting rules</h4>
            <p>The original RUSH demo uses the Generative_AI policy graph. Choose a version in Policy evolution to inspect the guidelines for that version.</p>
          </section>
          <section class="provenance-subsection">
            <h4>Default drafting model</h4>
            <p>Policy proposals default to <strong>${esc(DEFAULT_GROW_MODEL)}</strong>. Check the run record for the model that drafted a specific edit.</p>
          </section>
        </div>
        <section class="provenance-subsection provenance-reference-block">
          <h4>Labeling prompt</h4>
          <p>The prompt template defines the two image classes and how judges should justify their decisions using policy evidence.</p>
          <a href="../docs/llm-prompt-template.md">Read the prompt template</a>
        </section>
      </article>`;
  }

  function renderProvenance() {
    const panel = document.getElementById('provenancePanel');
    if (!panel) return;
    const demo = activeDemo();
    panel.innerHTML = demo?.id === 'mnist' ? renderMnist() : renderGenai();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', renderProvenance, { once: true });
  } else {
    renderProvenance();
  }

  document.getElementById('demoSelector')?.addEventListener('change', renderProvenance);
})();
