// Appendix for the About view. No API calls or run data are required.
(() => {
  // eq(rows, footnote): one display-math block. Each row is [lhs, op, rhs, note].
  const eq = (rows, span) => `<div class="about-eq">${rows.map(([l, o, r, n]) =>
    `<span class="eq-l">${l}</span><span class="eq-op">${o}</span><span class="eq-r">${r}</span><span class="eq-note">${n || ''}</span>`).join('')}${span ? `<span class="about-eq-span">${span}</span>` : ''}</div>`;

  window.rushReference = `
  <div class="about-doc">
    <details class="doc-fold" id="about-architecture">
      <summary><span>Architecture and agents</span><small>One iteration through the default gate, and who does what</small></summary>
    <div class="doc-body">
    <section class="about-section about-arch">
      <h3>One iteration through the default gate</h3>
      <div class="arch-scroll">
      <svg class="arch-svg" viewBox="0 0 1200 545" role="img"
           aria-label="RUSH multi-agent architecture: policy graph, judge panel, anchor selection, drafter, candidate eval, gate, SME">
        <defs>
          <marker id="archArrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--muted)"/>
          </marker>
          <marker id="archArrowGreen" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--green)"/>
          </marker>
        </defs>

        <!-- Policy graph: the parameter -->
        <rect x="430" y="16" width="340" height="80" rx="14" class="arch-node" stroke="var(--blue)" stroke-width="1.6"/>
        <text x="600" y="46" text-anchor="middle" fill="var(--text)" font-size="15" font-weight="800">POLICY GRAPH G<tspan baseline-shift="sub" font-size="11">k</tspan> — the parameter</text>
        <text x="600" y="68" text-anchor="middle" fill="var(--muted)" font-size="11">versioned markdown KG · the exact prompt the judges run</text>
        <text x="600" y="84" text-anchor="middle" fill="var(--muted)" font-size="11">accepted edits mint v&lt;run&gt;.&lt;k&gt;</text>

        <!-- Data splits -->
        <rect x="28" y="150" width="200" height="150" rx="14" class="arch-node" stroke="var(--line)" stroke-width="1.4"/>
        <text x="128" y="176" text-anchor="middle" fill="var(--text)" font-size="12.5" font-weight="800">DATA — seeded splits</text>
        <text x="44" y="200" fill="var(--muted)" font-size="11">training batch N · new each iteration</text>
        <text x="44" y="220" fill="var(--muted)" font-size="11">validation V · fixed (the gate’s)</text>
        <text x="44" y="240" fill="var(--muted)" font-size="11">benchmark (test) · locked, at end</text>
        <text x="44" y="260" fill="var(--muted)" font-size="11">benchmark (test) · cross-run</text>
        <text x="44" y="285" fill="var(--muted)" font-size="10" font-style="italic">same seed ⇒ same data path</text>

        <!-- Judge panel -->
        <rect x="272" y="150" width="240" height="150" rx="14" class="arch-node" stroke="var(--blue)" stroke-width="1.6"/>
        <text x="392" y="176" text-anchor="middle" fill="var(--text)" font-size="13" font-weight="800">JUDGE PANEL</text>
        <text x="392" y="194" text-anchor="middle" fill="var(--muted)" font-size="11">MAS labelers — 2–5 independent mLLMs</text>
        <g font-size="10.5" text-anchor="middle">
          <rect x="290" y="208" width="46" height="22" rx="7" class="arch-pill" stroke="var(--blue)" stroke-width="1"/>
          <text x="313" y="223" fill="var(--text)">J1</text>
          <rect x="342" y="208" width="46" height="22" rx="7" class="arch-pill" stroke="var(--blue)" stroke-width="1"/>
          <text x="365" y="223" fill="var(--text)">J2</text>
          <rect x="394" y="208" width="46" height="22" rx="7" class="arch-pill" stroke="var(--blue)" stroke-width="1"/>
          <text x="417" y="223" fill="var(--text)">J3</text>
          <rect x="446" y="208" width="46" height="22" rx="7" class="arch-pill" stroke="var(--blue)" stroke-width="1"/>
          <text x="469" y="223" fill="var(--text)">J4</text>
        </g>
        <text x="392" y="252" text-anchor="middle" fill="var(--muted)" font-size="11">ŷ, confidence, difficulty,</text>
        <text x="392" y="268" text-anchor="middle" fill="var(--muted)" font-size="11">boundary flag, justification</text>
        <text x="392" y="289" text-anchor="middle" fill="var(--muted)" font-size="10" font-style="italic">label only · never draft · never gate</text>

        <!-- Anchor selection / stack ranking -->
        <rect x="556" y="150" width="200" height="150" rx="14" class="arch-node" stroke="var(--line)" stroke-width="1.4"/>
        <text x="656" y="176" text-anchor="middle" fill="var(--text)" font-size="12.5" font-weight="800">STACK RANK &amp; SELECT</text>
        <text x="656" y="196" text-anchor="middle" fill="var(--muted)" font-size="11">anchors: ≤15 misaligned + ≤5 aligned</text>
        <text x="656" y="216" text-anchor="middle" fill="var(--muted)" font-size="11">random / top |g| / importance</text>
        <text x="656" y="236" text-anchor="middle" fill="var(--muted)" font-size="11">judge votes + SME truth</text>
        <text x="656" y="256" text-anchor="middle" fill="var(--muted)" font-size="11">(+ images, if Input allows)</text>
        <text x="656" y="285" text-anchor="middle" fill="var(--muted)" font-size="10" font-style="italic">random = the null hypothesis</text>

        <!-- Drafter -->
        <rect x="800" y="150" width="240" height="150" rx="14" class="arch-node" stroke="var(--purple)" stroke-width="1.6"/>
        <text x="920" y="176" text-anchor="middle" fill="var(--text)" font-size="13" font-weight="800">DRAFTER</text>
        <text x="920" y="194" text-anchor="middle" fill="var(--muted)" font-size="11">the policy-iteration agent (optimizer)</text>
        <text x="920" y="222" text-anchor="middle" fill="var(--muted)" font-size="11">one edit per iteration · ≤5 node files</text>
        <text x="920" y="242" text-anchor="middle" fill="var(--muted)" font-size="11">no per-image answers · no reword</text>
        <text x="920" y="262" text-anchor="middle" fill="var(--muted)" font-size="11">revises selected policy nodes</text>
        <text x="920" y="289" text-anchor="middle" fill="var(--muted)" font-size="10" font-style="italic">drafts only · never scores</text>

        <!-- Candidate eval -->
        <rect x="800" y="380" width="240" height="110" rx="14" class="arch-node" stroke="var(--line)" stroke-width="1.4"/>
        <text x="920" y="408" text-anchor="middle" fill="var(--text)" font-size="12.5" font-weight="800">CANDIDATE EVAL</text>
        <text x="920" y="432" text-anchor="middle" fill="var(--muted)" font-size="11">the same judge panel re-labels</text>
        <text x="920" y="450" text-anchor="middle" fill="var(--muted)" font-size="11">the validation set V under G ⊕ e</text>
        <text x="920" y="472" text-anchor="middle" fill="var(--muted)" font-size="11">→ recall and FPR before vs after</text>

        <!-- Gate -->
        <rect x="430" y="380" width="300" height="110" rx="14" class="arch-node" stroke="var(--gold)" stroke-width="1.6"/>
        <text x="580" y="406" text-anchor="middle" fill="var(--text)" font-size="13" font-weight="800">GATE</text>
        <text x="580" y="428" text-anchor="middle" fill="var(--muted)" font-size="11">metric rule (default): recall ↑, FPR ↓, within a tolerance</text>
        <text x="580" y="446" text-anchor="middle" fill="var(--muted)" font-size="11">optional gate agent — the acceptance critic</text>
        <text x="580" y="462" text-anchor="middle" fill="var(--muted)" font-size="11">(persona: lenient · moderate · strict)</text>
        <text x="580" y="481" text-anchor="middle" fill="var(--muted)" font-size="10" font-style="italic">verdicts only · never edits</text>

        <!-- SME -->
        <rect x="28" y="380" width="340" height="110" rx="14" class="arch-node" stroke="var(--green)" stroke-width="1.6"/>
        <text x="198" y="406" text-anchor="middle" fill="var(--text)" font-size="13" font-weight="800">SME — the human principal</text>
        <text x="198" y="430" text-anchor="middle" fill="var(--muted)" font-size="11">owns the golden labels y · works the re-adjudication queue</text>
        <text x="198" y="448" text-anchor="middle" fill="var(--muted)" font-size="11">reviews gate verdicts — the critic-of-the-critic</text>
        <text x="198" y="472" text-anchor="middle" fill="var(--muted)" font-size="10" font-style="italic">independent, evidence based review</text>

        <!-- Flows -->
        <g fill="none" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#archArrow)">
          <path d="M470,96 C440,118 410,130 396,146"/>
          <path d="M228,225 L268,225"/>
          <path d="M512,225 L552,225"/>
          <path d="M756,225 L796,225"/>
          <path d="M730,96 C800,112 870,128 912,146"/>
          <path d="M920,300 L920,376"/>
          <path d="M800,435 L734,435"/>
          <path d="M310,380 C420,344 540,330 640,304"/>
        </g>
        <!-- Post-run flow (dashed): only AFTER the last iteration closes does the
             driver stack-rank the residual misalignments under the final
             policy into the SME re-adjudication queue. Routed around the page
             edge to read as outside the per-cycle loop. -->
        <path d="M426,56 L18,56 L18,430 L24,430" fill="none" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="6 4" marker-end="url(#archArrow)"/>
        <g fill="none" stroke="var(--green)" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#archArrowGreen)">
          <path d="M368,435 L426,435"/>
        </g>
        <path d="M534,380 L534,233" fill="none" stroke="var(--green)" stroke-width="1.8"/>
        <path d="M534,217 L534,100" fill="none" stroke="var(--green)" stroke-width="1.8" marker-end="url(#archArrowGreen)"/>

        <!-- Flow labels -->
        <text class="arch-flow" x="256" y="132" fill="var(--muted)" font-size="10.5">policy = the judges’ prompt</text>
        <text class="arch-flow" x="795" y="110" fill="var(--muted)" font-size="10.5" text-anchor="end">drafter reads the full policy</text>
        <text class="arch-flow" x="930" y="340" fill="var(--muted)" font-size="10.5">candidate edit e (≤5 files)</text>
        <text class="arch-flow" x="365" y="356" fill="var(--muted)" font-size="10.5">golden truth y → misalignment</text>
        <text class="arch-flow" x="18" y="30" fill="var(--muted)" font-size="10.5">AFTER THE RUN — residuals still misaligned under the final policy</text>
        <text class="arch-flow" x="18" y="46" fill="var(--muted)" font-size="10.5">→ re-adjudication queue: misaligned + high LLM consensus (T1) first</text>
        <text class="arch-flow" x="544" y="330" fill="var(--green)" font-size="10.5" font-weight="700">accept ⇒ G ⊕ e mints v&lt;run&gt;.&lt;k&gt;</text>
        <text class="arch-flow" x="544" y="348" fill="var(--red)" font-size="10.5">skip ⇒ the incumbent stays</text>

        <text x="600" y="530" text-anchor="middle" fill="var(--muted)" font-size="11" font-style="italic">One iteration k (solid): label → stack rank &amp; select → draft → eval → gate. After the last iteration (dashed): residuals → SME queue. No agent approves its own work.</text>
      </svg>

      <!-- Portrait variant for phones: same nodes, same copy, vertical flow.
           Shown only ≤720px (CSS swaps the two). Marker ids suffixed M to
           avoid colliding with the landscape svg's defs. -->
      <svg class="arch-svg-mobile" viewBox="0 0 390 1470" role="img"
           aria-label="RUSH multi-agent architecture (mobile): policy graph, data splits, judge panel, anchor selection, drafter, candidate eval, gate, SME">
        <defs>
          <marker id="archArrowM" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--muted)"/>
          </marker>
          <marker id="archArrowGreenM" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--green)"/>
          </marker>
        </defs>

        <!-- Policy graph -->
        <rect x="24" y="16" width="342" height="84" rx="14" class="arch-node" stroke="var(--blue)" stroke-width="1.6"/>
        <text x="195" y="44" text-anchor="middle" fill="var(--text)" font-size="14" font-weight="800">POLICY GRAPH G<tspan baseline-shift="sub" font-size="10">k</tspan> — the parameter</text>
        <text x="195" y="66" text-anchor="middle" fill="var(--muted)" font-size="10.5">versioned markdown KG · the judges' exact prompt</text>
        <text x="195" y="84" text-anchor="middle" fill="var(--muted)" font-size="10.5">accepted edits mint v&lt;run&gt;.&lt;k&gt;</text>

        <!-- Data splits -->
        <rect x="24" y="150" width="342" height="130" rx="14" class="arch-node" stroke="var(--line)" stroke-width="1.4"/>
        <text x="195" y="176" text-anchor="middle" fill="var(--text)" font-size="12.5" font-weight="800">DATA — seeded splits</text>
        <text x="42" y="198" fill="var(--muted)" font-size="10.5">development: training batch N · new each iteration</text>
        <text x="42" y="215" fill="var(--muted)" font-size="10.5">development: validation V · fixed, the gate’s</text>
        <text x="42" y="232" fill="var(--muted)" font-size="10.5">benchmark (test): locked · read at the end of the job</text>
        <text x="42" y="249" fill="var(--muted)" font-size="10.5">benchmark (test): cross-run · same images every run</text>
        <text x="195" y="270" text-anchor="middle" fill="var(--muted)" font-size="10" font-style="italic">same seed ⇒ same data path</text>

        <!-- Judge panel -->
        <rect x="24" y="330" width="342" height="160" rx="14" class="arch-node" stroke="var(--blue)" stroke-width="1.6"/>
        <text x="195" y="356" text-anchor="middle" fill="var(--text)" font-size="13" font-weight="800">JUDGE PANEL</text>
        <text x="195" y="374" text-anchor="middle" fill="var(--muted)" font-size="10.5">MAS labelers — 2–5 independent mLLMs</text>
        <g font-size="10.5" text-anchor="middle">
          <rect x="93" y="388" width="46" height="22" rx="7" class="arch-pill" stroke="var(--blue)" stroke-width="1"/>
          <text x="116" y="403" fill="var(--text)">J1</text>
          <rect x="145" y="388" width="46" height="22" rx="7" class="arch-pill" stroke="var(--blue)" stroke-width="1"/>
          <text x="168" y="403" fill="var(--text)">J2</text>
          <rect x="197" y="388" width="46" height="22" rx="7" class="arch-pill" stroke="var(--blue)" stroke-width="1"/>
          <text x="220" y="403" fill="var(--text)">J3</text>
          <rect x="249" y="388" width="46" height="22" rx="7" class="arch-pill" stroke="var(--blue)" stroke-width="1"/>
          <text x="272" y="403" fill="var(--text)">J4</text>
        </g>
        <text x="195" y="432" text-anchor="middle" fill="var(--muted)" font-size="10.5">ŷ, confidence, difficulty, boundary flag, justification</text>
        <text x="195" y="460" text-anchor="middle" fill="var(--muted)" font-size="10" font-style="italic">label only · never draft · never gate</text>

        <!-- Stack rank -->
        <rect x="24" y="540" width="342" height="150" rx="14" class="arch-node" stroke="var(--line)" stroke-width="1.4"/>
        <text x="195" y="566" text-anchor="middle" fill="var(--text)" font-size="12.5" font-weight="800">STACK RANK &amp; SELECT</text>
        <text x="195" y="588" text-anchor="middle" fill="var(--muted)" font-size="10.5">anchors: ≤15 misaligned + ≤5 aligned</text>
        <text x="195" y="608" text-anchor="middle" fill="var(--muted)" font-size="10.5">random / top |g| / importance</text>
        <text x="195" y="628" text-anchor="middle" fill="var(--muted)" font-size="10.5">judge votes + SME truth (+ images, if Input allows)</text>
        <text x="195" y="662" text-anchor="middle" fill="var(--muted)" font-size="10" font-style="italic">random = the null hypothesis</text>

        <!-- Drafter -->
        <rect x="24" y="740" width="342" height="150" rx="14" class="arch-node" stroke="var(--purple)" stroke-width="1.6"/>
        <text x="195" y="766" text-anchor="middle" fill="var(--text)" font-size="13" font-weight="800">DRAFTER</text>
        <text x="195" y="784" text-anchor="middle" fill="var(--muted)" font-size="10.5">the policy-iteration agent (optimizer)</text>
        <text x="195" y="810" text-anchor="middle" fill="var(--muted)" font-size="10.5">one edit per iteration · ≤5 node files</text>
        <text x="195" y="830" text-anchor="middle" fill="var(--muted)" font-size="10.5">no per-image answers · no reword</text>
        <text x="195" y="850" text-anchor="middle" fill="var(--muted)" font-size="10.5">revises selected policy nodes</text>
        <text x="195" y="876" text-anchor="middle" fill="var(--muted)" font-size="10" font-style="italic">drafts only · never scores</text>

        <!-- Candidate eval -->
        <rect x="24" y="940" width="342" height="110" rx="14" class="arch-node" stroke="var(--line)" stroke-width="1.4"/>
        <text x="195" y="968" text-anchor="middle" fill="var(--text)" font-size="12.5" font-weight="800">CANDIDATE EVAL</text>
        <text x="195" y="992" text-anchor="middle" fill="var(--muted)" font-size="10.5">the same judge panel re-labels the validation set V</text>
        <text x="195" y="1010" text-anchor="middle" fill="var(--muted)" font-size="10.5">under G ⊕ e → recall and FPR before vs after</text>

        <!-- Gate -->
        <rect x="24" y="1100" width="342" height="122" rx="14" class="arch-node" stroke="var(--gold)" stroke-width="1.6"/>
        <text x="195" y="1126" text-anchor="middle" fill="var(--text)" font-size="13" font-weight="800">GATE</text>
        <text x="195" y="1148" text-anchor="middle" fill="var(--muted)" font-size="10.5">metric rule (default): recall ↑, FPR ↓, within a tolerance</text>
        <text x="195" y="1166" text-anchor="middle" fill="var(--muted)" font-size="10.5">optional gate agent — the acceptance critic</text>
        <text x="195" y="1182" text-anchor="middle" fill="var(--muted)" font-size="10.5">(persona: lenient · moderate · strict)</text>
        <text x="195" y="1204" text-anchor="middle" fill="var(--muted)" font-size="10" font-style="italic">verdicts only · never edits</text>

        <!-- SME -->
        <rect x="24" y="1310" width="342" height="118" rx="14" class="arch-node" stroke="var(--green)" stroke-width="1.6"/>
        <text x="195" y="1336" text-anchor="middle" fill="var(--text)" font-size="13" font-weight="800">SME — the human principal</text>
        <text x="195" y="1358" text-anchor="middle" fill="var(--muted)" font-size="10.5">owns the golden labels y · works the queue</text>
        <text x="195" y="1376" text-anchor="middle" fill="var(--muted)" font-size="10.5">reviews gate verdicts — the critic-of-the-critic</text>
        <text x="195" y="1400" text-anchor="middle" fill="var(--muted)" font-size="10" font-style="italic">independent, evidence based review</text>

        <!-- Main chain (center verticals) -->
        <g fill="none" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#archArrowM)">
          <path d="M195,280 L195,326"/>
          <path d="M195,490 L195,536"/>
          <path d="M195,690 L195,736"/>
          <path d="M195,890 L195,936"/>
          <path d="M195,1050 L195,1096"/>
        </g>
        <!-- Policy -> judges, routed down the right edge past DATA -->
        <path d="M366,74 C382,90 382,120 382,180 L382,360 C382,390 376,398 370,404" fill="none" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#archArrowM)"/>
        <text class="arch-flow" x="378" y="230" fill="var(--muted)" font-size="10" transform="rotate(90 378,230)">policy = the judges' prompt</text>
        <!-- SME truth -> stack rank, up the right edge -->
        <g fill="none" stroke="var(--green)" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#archArrowGreenM)">
          <path d="M366,1340 C382,1320 382,1260 382,1100 L382,660 C382,636 376,626 370,618"/>
        </g>
        <text class="arch-flow" x="374" y="1000" fill="var(--green)" font-size="10" transform="rotate(90 374,1000)">golden truth y → misalignment</text>
        <!-- Accept: gate -> policy, up the left edge (green) -->
        <path d="M24,1160 C8,1140 8,1080 8,700 L8,120 C8,80 14,66 20,58" fill="none" stroke="var(--green)" stroke-width="1.8" marker-end="url(#archArrowGreenM)"/>
        <text class="arch-flow" x="16" y="960" fill="var(--green)" font-size="10" font-weight="700" transform="rotate(-90 16,960)">accept ⇒ G ⊕ e mints v&lt;run&gt;.&lt;k&gt;</text>
        <text class="arch-flow" x="195" y="1246" text-anchor="middle" fill="var(--red)" font-size="10.5">skip ⇒ the incumbent stays</text>
        <!-- Post-run residuals -> SME queue -->
        <text class="arch-flow" x="195" y="1272" text-anchor="middle" fill="var(--muted)" font-size="10">AFTER THE RUN — residuals still misaligned under the final policy</text>
        <text class="arch-flow" x="195" y="1288" text-anchor="middle" fill="var(--muted)" font-size="10">→ re-adjudication queue: misaligned + high LLM consensus (T1) first</text>
        <path d="M195,1294 L195,1306" fill="none" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="6 4" marker-end="url(#archArrowM)"/>

        <text x="195" y="1456" text-anchor="middle" fill="var(--muted)" font-size="10" font-style="italic">One iteration k: label → rank → draft → eval → gate. No agent approves its own work.</text>
      </svg>
      </div>
    </section>

    <section class="about-section">
      <h3>Who does what</h3>
      <p>The judges label the inputs independently. The drafter reads selected examples and proposes a patch to the policy graph. The default gate compares the panel’s recall and false positive rate on the validation set before and after the patch, each within a small tolerance (see the next section). The optional critic can veto a passing edit. Critic only and ungated modes are separate experiments.</p>
      <p>Reviewers can revisit labels and inspect decisions. A production release would also require an independent audit and explicit Policy approval of the exact version. A validation set the gate has read again and again cannot supply that audit; a benchmark (test) can.</p>
    </section>
    </div>
    </details>
    <details class="doc-fold" id="about-gate"><summary><span>The gate: recall and false positives, not F1</span><small>Why one score is not enough, and how far a step may slip</small></summary>
    <div class="doc-body">
    <section class="about-section about-section--span">
      <h3>Each iteration is a step of descent</h3>
      <p>RUSH tunes the judges’ instructions the way gradient descent tunes weights. The wrong answers on a training batch are the gradient. The drafter turns them into one small edit, a step. The gate decides whether to take the step, by scoring the edited instructions on a fixed validation set.</p>
      <h3>Development and benchmark (test)</h3>
      <p>The images are split in two, and the two never overlap. Development is what a run learns from and decides on. The benchmark (test) is held out until the whole job ends, and “validation” only ever means the gate’s set.</p>
      <ul>
        <li><strong>Training set</strong> (development): a new batch each iteration. The judges’ wrong answers on it are what the drafter learns from.</li>
        <li><strong>Validation set</strong> (development): fixed when the run starts. The gate scores every proposed edit on it and keeps or rejects the edit. Because it decides, it is read again and again, so its scores flatter the final policy.</li>
        <li><strong>Benchmark (test)</strong>: held-out images scored only at the end of the job; they never decide anything. The cross-run benchmark keeps the same images for every run, so runs can be compared. The locked benchmark is drawn from the locked pool.</li>
      </ul>
      <p>Older runs, the data files and the command-line flags keep earlier names: the validation set appears as test or selection, and the benchmark (test) as holdout or validation.</p>
      <h3>Why not F1</h3>
      <p>F1 folds two kinds of error into one number, so it can rise while one of them gets worse. A made-up example with 20 generated and 20 real images:</p>
      <table class="about-compare">
        <thead><tr><th>Measure</th><th>Before</th><th>After</th></tr></thead>
        <tbody>
          <tr><td>Recall: generated images caught</td><td>70%</td><td>90%</td></tr>
          <tr><td>False positive rate: real images flagged</td><td>5%</td><td>20%</td></tr>
          <tr><td>Macro F1</td><td>82.2%</td><td>85.0%</td></tr>
        </tbody>
      </table>
      <p>F1 went up, and four times as many real images were flagged. In trust and safety work a false positive is a real person’s content taken down, so that step must not pass. The gate therefore watches the two rates separately: raise recall and lower false positives, while keeping time and cost down.</p>
      <h3>The rule</h3>
      <p>The gate scores both versions on every image of the validation set. An image the panel leaves undecided, because the judges tie, counts as not flagged: a miss if it is generated, no false alarm if it is real, so an edit cannot look better by leaving hard images undecided. The judges the gate counts are fixed when the run starts. On a two-class set the rates are those of the generated (positive) class; with more classes they are macro averages.</p>
      <ul>
        <li>False positives may rise by up to 3 points (0.03) as long as recall improves.</li>
        <li>Recall may fall by up to 3 points as long as false positives improve.</li>
        <li>At least one of the two must strictly improve.</li>
        <li>The same amounts hold against the policy the run started from, so small allowed losses cannot add up over many iterations.</li>
        <li>The room is never less than one image’s worth of the rate on the counted images.</li>
        <li>The images the edit changed must lean right. Only the validation images whose answer changed are counted, wrong to right against right to wrong, and a one-sided sign test must say more went right than a coin flip would give (p at most 0.10). Four fixed and none broken pass; three and none do not. On 100 images a two- or three-image gain can be luck.</li>
      </ul>
      <p>Why a fixed amount: the first setting, 5% of the value before, was too strict on a small validation set. With 50 real images one extra false positive moves the rate by 2 points, while 5% of a 10% rate is half a point, and a policy that starts with no false positives would get no room at all. A fixed 3 points means the same on every set: on 50 real images it allows one extra false alarm, on 100 it allows three. Some slack matters: with two objectives, a step that costs a little on one can open the way to a better policy a few iterations later. The amounts are a first choice, to be tested.</p>
      <p>F1 is still recorded, and the Prompt lab keeps its F1 lanes. Runs from before 20 December 2026 were gated on macro F1. The Run page and the Prompt lab’s Audit part draw each run as a path of missed (1 − recall) against false positives, where the bottom left is better, with the room each step was allowed and the story of what led to each step.</p>
    </section>
    </div>
    </details>
    <details class="doc-fold" id="about-scoring"><summary><span>Scoring and review priority</span><small>Confidence, alignment signals, priority levels and the adjudication fields</small></summary>
    <div class="doc-body about-columns">
    <section class="about-section">
      <h3>Confidence and disagreement</h3>
      <p>Each judge reports a label <var>ŷ</var> and its own confidence <var>c</var>. Compare that label with the reference <var>y</var>. For binary tasks the following score approximates confidence in the reference class. In multiclass tasks the remaining probability can belong to several classes. Treat this as a ranking heuristic.</p>
      ${eq([
        ['<var>p</var>', '=', '<var>c</var>', 'matches the reference (<var>ŷ</var> = <var>y</var>)'],
        ['<var>p</var>', '=', '1 − <var>c</var>', 'differs from the reference (<var>ŷ</var> ≠ <var>y</var>)'],
        ['|<var>g</var>|', '=', '1 − <var>p</var>', 'ranking score'],
        ['<var>h</var>', '=', '<var>c</var>·(1 − <var>c</var>)', 'curvature — peaks at <var>c</var> = 0.5, blind to correctness'],
        ['loss', '=', '−ln <var>p</var>', 'per-sample cross-entropy'],
      ])}
      <p>At 90% confidence, the score is 0.1 for a match and 0.9 for a disagreement. At 50% confidence, both receive 0.5. These are model judgments. Check their calibration against independently reviewed cases.</p>
    </section>

    <section class="about-section">
      <h3>Two alignment signals</h3>
      <p>A multi-LLM panel gives two <em>different</em> agreement numbers, and RUSH keeps them separate:</p>
      ${eq([
        ['<var>a</var>', '=', '(# judges with <var>ŷ</var> = <var>y</var>) / <var>N</var>', '<strong>SME agreement</strong> — LLM↔human, graded (3/4, 2/4, …)'],
        ['<var>m</var>', '=', '1 − <var>a</var>', 'misalignment'],
        ['<var>κ</var>', '=', '(# judges on the modal label) / <var>N</var>', '<strong>LLM consensus</strong> — LLM↔LLM, computed SME-blind'],
        ['<var>b</var>', '=', '(# judges flagging boundary) / <var>N</var>', 'boundary rate'],
      ])}
      <p>All judges can agree with one another (κ = 1) while disagreeing with the reference (a = 0). Review the underlying evidence. Agreement alone cannot certify correctness.</p>
    </section>

    <section class="about-section">
      <h3>Four priority levels</h3>
      <p>Strong consensus against a label raises review priority. Sample agreements too, including cases the panel would clear without escalation.</p>
      <table class="about-tier-table about-tier-table--levels">
        <thead><tr><th>Tier</th><th>Alignment</th><th>LLM consensus</th><th>Meaning</th></tr></thead>
        <tbody>
          <tr><td><span class="ui-chip ui-chip--risk">T1</span></td><td>misaligned</td><td>high</td><td>Review a shared discrepancy first.</td></tr>
          <tr><td><span class="ui-chip ui-chip--warm">T2</span></td><td>misaligned</td><td>low</td><td>Inspect split votes against the reference.</td></tr>
          <tr><td><span class="ui-chip ui-chip--cool">T3</span></td><td>aligned</td><td>low</td><td>Look for a disputed exception.</td></tr>
          <tr><td><span class="ui-chip ui-chip--good">T4</span></td><td>aligned</td><td>high</td><td>Include a probability sample in audits.</td></tr>
        </tbody>
      </table>
      <p>A single continuous score reproduces that ordering and interpolates the graded signals:</p>
      ${eq([
        ['<var>I</var><sub>base</sub>', '=', '( <var>m</var> + <var>κ</var>·(2<var>m</var> − 1) + 1 ) / 3', '∈ [0, 1]'],
      ], 'Higher consensus raises the score when m exceeds 0.5 and lowers it when m is below 0.5.')}
    </section>

    <section class="about-section">
      <h3>Anchor value and review priority</h3>
      <p>The multiplier combines the average disagreement score, boundary flags and the share of discrepant votes citing a flagged policy node. For review priority the citation factor is omitted.</p>
      ${eq([
        ['amp', '=', '(1 + mean|<var>g</var>|) · (1 + ½·<var>b</var>) · (1 + <var>s</var><sub>blame</sub>)', ''],
        ['<var>s</var><sub>blame</sub>', '=', 'flagged citations among discrepant votes / discrepant votes', 'anchor-selection side only'],
        ['anchor value', '=', '<var>I</var><sub>base</sub> · amp', 'ranks policy-learning anchors'],
        ['re-adjudication', '=', '<var>I</var><sub>base</sub> · amp · (1 − <var>p</var><sub>human</sub>)', 'ranks the human queue (s_blame = 0 here)'],
      ])}
      <h4>Shared clause citations</h4>
      <p>The <code>policy_blame</code> table counts clause citations in correct and incorrect votes. A node cited by at least two distinct judges in errors becomes a candidate for review. Shared training or an incorrect reference can also explain correlated errors. Replay the proposed change before attributing a gain to one clause.</p>
      <p><strong>Compliance flag.</strong> A judge that votes for one class at least 90% of the time can be excluded from in-run aggregation. Check the class mix and policy render before attributing the pattern to the judge. Report the excluded judge and evaluate the complete panel separately.</p>
      <p><strong>Anchor value</strong> drives the <code>top_importance</code> selection strategy —
      which misalignments the drafter studies. <strong>Re-adjudication priority</strong> is the same
      score, but faded by how confident we already are in the golden label:</p>
      <h4>Confidence in the reference</h4>
      <p>The golden label carries its own confidence, growing with the number of SME confirmations
      <var>m</var><sub>SME</sub>:</p>
      ${eq([
        ['<var>p</var><sub>human</sub>', '=', '1 − 1 / (<var>m</var><sub>SME</sub> + 4)', 'm=1 → 0.80 (default) · m=2 → 0.83 · m=3 → 0.86'],
      ])}
      <p>This heuristic reduces review priority after repeated confirmations. One confirmation leaves 20% of the original weight. The value is not an empirical probability that the reference is correct. Preserve independent sampling and critical harm escalation.</p>
    </section>

    <section class="about-section">
      <h3>Adjudication fields</h3>
      <p>Each row is one image; every column is click-sortable, and hovering a header shows the same
      short definition. <strong>Importance is the default sort — it is the re-adjudication priority
      score above (<code>anchor value × (1 − p_human)</code>), recomputed after any SME action.</strong>
      A high Importance means "a human should look here first."</p>
      <table class="about-tier-table">
        <thead><tr><th>Column</th><th>What it means</th></tr></thead>
        <tbody>
          <tr><td><strong>Tier</strong></td><td>The four-tier bucket (T1 highest priority, T4 lowest). After an overturn, re-scored against the new label.</td></tr>
          <tr><td><strong>SME truth</strong></td><td>The human (golden) label.</td></tr>
          <tr><td><strong>SME agree</strong></td><td>LLM↔human: fraction of judges matching the SME label (<code>a = 1 − m</code>). Low = misaligned.</td></tr>
          <tr><td><strong>LLM consensus</strong></td><td>LLM↔LLM, SME-blind: fraction on the modal label (<code>κ</code>). High consensus against a reference warrants review.</td></tr>
          <tr><td><strong>Avg conf</strong></td><td>Mean self-reported judge confidence <code>c</code>.</td></tr>
          <tr><td><strong>Difficulty</strong></td><td>low=0, medium=0.5, high=1, averaged across judges.</td></tr>
          <tr><td><strong>Boundary</strong></td><td>Fraction of judges flagging a documented confusion boundary (<code>b</code>).</td></tr>
          <tr><td><strong>|g|</strong></td><td>Gradient magnitude <code>1 − p</code>; confident-wrong ≈ 1, confident-right ≈ 0.</td></tr>
          <tr><td><strong>Importance</strong></td><td><strong>The default rank.</strong> Re-adjudication priority = <code>I_base(misalignment×consensus) × (1+|g|) × (1+½·boundary) × (1 − p_human)</code>. Fades as SMEs confirm.</td></tr>
          <tr><td><strong>Status</strong></td><td>SME verdict: open · confirmed ×N · overturned X→Y · uncertain. Resolved = two or more SMEs agree.</td></tr>
        </tbody>
      </table>
    </section>

    <section class="about-section">
      <h3>Where to look for evidence</h3>
      <p>Open Run summary for per image votes, confidence, boundary flags and costs. In the Prompt lab, inspect the knowledge graph and the version history for clause citations and accepted changes. The Benchmarks board links to the policy bundle. Inspect both the full and compressed renders before comparing models.</p>
      <p>For implementation details see <code>panel_signal</code>, <code>importance_scores</code> and <code>human_confidence</code> in <code>pipeline/experiment</code>.</p>
    </section>

    <section class="about-section">
      <h3>How to read the scores</h3>
      <p>RUSH searches over discrete edits. A large ranking score suggests a case to investigate. It cannot establish which label is correct, prove that a clause caused a mistake or guarantee convergence. Compare selected examples with a random baseline at matched budgets.</p>
    </section>
    </div>
    </details>
    <details class="doc-fold" id="about-noise"><summary><span>Experiments with incorrect labels</span><small>A clean control compared with matched runs that flip some labels</small></summary>
    <div class="doc-body">
      <p>Compare a clean control with matched runs using the same seed. The random option flips a fraction of the combined development pool. The targeted option uses only initial disagreements. Report the count and denominator for each. Keep the protected evaluation set clean.</p>
      <p>The numerical simulation in <code>sim/label-noise</code> explores mechanisms. Textual edits can behave differently. Compare the selected versions on independent evidence.</p>
      <p>For earlier comparisons with PPO, GEPA and VISTA see <a href="https://github.com/attdobi/RUSH/blob/main/docs/TECHNICAL-REPORT.md">the technical report</a>. Treat numerical optimization analogies as hypotheses.</p>
    </div>
    </details>
    <details class="doc-fold" id="about-parameters"><summary><span>Run settings and defaults</span><small>Each run setting, its default and what it does</small></summary>
    <div class="doc-body">
    <section class="about-section about-section--span" id="about-knobs">
      <h3>Run settings</h3>
      <p>The gate uses the validation set. Keep a benchmark (test) apart for an independent evaluation. Actual sizes depend on the available manifest.</p>
      <table class="about-knob-table">
        <thead><tr><th>Knob</th><th>Default</th><th>What it does</th></tr></thead>
        <tbody>
          <tr><td>Judges</td><td>GPT-6 Luna, Claude Haiku 5.5 and Gemini 3.1 Flash-Lite</td><td>Each judge receives the same examples. The default uses the lowest-cost judge from each of three providers. Change the panel to compare two to five models.</td></tr>
          <tr><td>Iterations <var>k</var></td><td>5</td><td>Optimization steps per run — each iteration proposes at most one policy edit. Accepted edits mint version <code>v&lt;run&gt;.&lt;k&gt;</code>.</td></tr>
          <tr><td>Training batch <var>N</var></td><td>20</td><td>Fresh seeded mini-batch from the training set, labeled every iteration. Its misalignments are the raw gradient signal.</td></tr>
          <tr><td>Validation set size <var>V</var></td><td>100</td><td>The run's fixed validation set, drawn once at k=0 and reused all run — the gate's yardstick. Older runs call it the test set (<code>--test-n</code>).</td></tr>
          <tr><td>Seed</td><td>13</td><td>Fixes the validation set and every batch draw. Same seed ⇒ same data path (reproducibility, and the handle for the chaos/Lyapunov ablation).</td></tr>
          <tr><td>Drafter</td><td>GPT-6.2 Sol · medium</td><td>Proposes an edit using selected examples and the current policy. Run history records its cost separately from the judges.</td></tr>
          <tr><td>Input</td><td>text only</td><td>What the drafter gets per anchor. <code>text only</code> (default): every judge's full text output — label, confidence, difficulty, boundary flag, justification — plus the SME truth. The justifications describe what the judges saw, so this is usually enough, and it keeps optimizer cost flat as anchor counts grow. <code>images + text</code>: additionally attaches the anchor image bytes so the drafter can inspect the pixels itself — stronger evidence on visual boundary cases (a 9 with a broken loop, a plastic-skin artifact) at extra input-token cost per iteration.</td></tr>
          <tr><td>Prompt compression</td><td>Qwen 7B only by default</td><td>Compare full policy text with a structural digest. Keep the same render for model comparisons. Test compression separately.</td></tr>
          <tr><td>Anchors (method)</td><td>random (S1)</td><td>How misalignments are picked for the drafter: <code>random</code> = the null hypothesis every gradient must beat; <code>top |g|</code> = confident-wrong first; <code>top importance</code> = the four-tier rank explained above.</td></tr>
          <tr><td>Misaligned</td><td>15</td><td>The <strong>negatives</strong>: how many misaligned examples go to the drafter each iteration.</td></tr>
          <tr><td>Aligned</td><td>5</td><td>The <strong>positives</strong>: correctly-labeled images sent alongside, so the drafter sees what already works and does not over-correct (0 = off).</td></tr>
          <tr><td>Max changes</td><td>3</td><td>The edit clip: at most 3 node files touched per proposal (hard cap 5) — the trust region that keeps every step human-reviewable.</td></tr>
          <tr><td>Gate objective</td><td>recall and FPR · CLI only</td><td><code>recall_fpr</code> (the default): recall may not fall and the false positive rate may not rise by more than the tolerance, one of them must improve, and the same holds against the starting policy. <code>macro_f1</code> brings back the older rule. Set it with <code>--gate-objective</code>.</td></tr>
          <tr><td>Tolerance</td><td>3 points each, at least 1 image · CLI only</td><td>How far a rate may move the wrong way while the other improves, per step and over the run: <code>--gate-fpr-tol</code> and <code>--gate-recall-tol</code>, 0.03 each. The room is at least <code>--gate-min-items</code> images’ worth (1; 0 turns it off). <code>--gate-rel-tol</code> adds a share of the value before and <code>--gate-abs-tol</code> a floor for both rates; both are off by default. A first choice, to be tested.</td></tr>
          <tr><td>Flip check</td><td>p ≤ 0.10 · CLI only</td><td>The images an edit changed must go from wrong to right more often than chance, by a one-sided sign test. <code>--gate-flip-alpha</code> sets the p it must reach; 1 turns the check off. Older runs have no flip check.</td></tr>
          <tr><td>Gate basis</td><td>all images · CLI only</td><td><code>all</code> (the default): every validation image counts, an undecided one as not flagged. <code>common</code>: only the images both versions decided, as the older F1 rule did; it cannot see an edit that gets the judges to agree on more generated images. Set it with <code>--gate-basis</code>.</td></tr>
          <tr><td>Gate mode</td><td>metric rule</td><td>Four modes: <strong>metric rule</strong> (the default — accept only when the gate objective passes); + agent veto (rule stays the hard wall, agent can only reject); critic agent only (the agent's verdict decides, metric recorded as advisory, never enforced; agent failure falls back to the rule); OFF (accept every edit — the unfiltered-drift demo).</td></tr>
          <tr><td>Gate persona</td><td>lenient</td><td>The critic's stance, appended to its system prompt. <code>lenient</code>: a flat metric on a small validation set is sampling noise — skip only clear defects or large multi-judge regressions. <code>moderate</code>: weigh measured movement and structural value together. <code>strict</code>: any regression or unmeasured claimed value skips.</td></tr>
          <tr><td><var>ε</var> (epsilon)</td><td>0 · API/CLI only</td><td>Only with the <code>macro_f1</code> objective: extra margin the candidate must clear (accept iff F1<sub>after</sub> &gt; F1<sub>before</sub> + ε). Not on the run form yet — set it per run via the API payload or <code>--epsilon</code> on the CLI. ε&gt;0 is the first winner's-curse mitigation on the research list.</td></tr>
          <tr><td>Label cache</td><td>On</td><td>Reuses eligible matching votes. A cache miss or unavailable cache can trigger a paid call in live mode.</td></tr>
          <tr><td>Deweight noncompliant</td><td>On</td><td>Excludes judges with near constant votes from the panel decision. Inspect class balance before interpreting this signal.</td></tr>
          <tr><td>Randomize validation per iteration</td><td>Off</td><td>Draw another validation batch and rescore the incumbent on it. The added calls cost extra.</td></tr>
          <tr><td>Corrupt labels</td><td>0% random</td><td>Changes a seeded fraction of the eligible pool in memory for the experiment. The maximum is 60%. Historical labels remain intact.</td></tr>
          <tr><td>Benchmark readout</td><td>When available</td><td>Score the starting and final versions on the cross-run benchmark (test), the same held-out images for every run. Reading it again and again turns it into a validation set, so a fresh audit needs new benchmark images.</td></tr>
          <tr><td>Parallelism</td><td>4 · API/CLI only</td><td>Concurrent labeling calls per judge; hosted judges of one provider run side by side in a shared, per-model-sized pool. The web launcher pins 4 (the validator's cap); the CLI takes <code>--concurrency</code>.</td></tr>
        </tbody>
      </table>
    </section>
    </div>
    </details>
  </div>`;

})();
