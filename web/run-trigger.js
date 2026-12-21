(() => {
  const POLL_MS = 2000;
  // Safety cap only — the poll loop already stops when the run reports
  // running:false, so this just guards a truly stuck tab. Long local runs
  // (slow single-GPU models) routinely exceed 30 min, so keep it generous.
  const MAX_POLL_MS = 12 * 60 * 60 * 1000;

  // The cheapest judge per provider. Keep earlier models available for replay.
  // Attila 2026-12-19: Gemini 3.1 Flash-Lite by default, the bare minimum to start
  // testing. 3.5 Flash-Lite is its named successor (3.1 shuts down on 2027-05-07)
  // and Helium stays an option. Swap the checked flags to switch.
  const MODEL_LIST = [
    { id: 'openai/gpt-6.1-terra-low', checked: false },
    { id: 'openai/gpt-6.2-sol-medium', checked: false },
    { id: 'openai/gpt-6.3-astra-medium', checked: false },
    { id: 'anthropic/claude-fable-5-2-high', checked: false },
    { id: 'google/gemini-helium-low', checked: false },
    { id: 'google/gemini-4-neon-medium', checked: false },
    { id: 'google/gemini-4-carbon-medium', checked: false },
    { id: 'google/gemini-3.8-flash-low', checked: false },
    { id: 'openai/gpt-5.5-xhigh', checked: false },
    { id: 'openai/gpt-5.5-high', checked: false },
    { id: 'openai/gpt-5.5-medium', checked: false },
    { id: 'openai/gpt-5.5-low', checked: false },
    { id: 'anthropic/claude-opus-4-6', checked: false },
    { id: 'anthropic/claude-opus-4-7', checked: false },
    { id: 'google/gemini-3.1-pro-preview', checked: false },
    { id: 'anthropic/claude-sonnet-4-6', checked: false },
    { id: 'anthropic/claude-sonnet-5-low', checked: false },
    { id: 'anthropic/claude-sonnet-5-medium', checked: false },
    { id: 'openai/gpt-5.4-mini-xhigh', checked: false },
    { id: 'openai/gpt-5.4-mini-high', checked: false },
    { id: 'openai/gpt-5.4-mini-medium', checked: false },
    { id: 'openai/gpt-5.4-mini-low', checked: false },
    { id: 'openai/gpt-6-luna-low', checked: true },
    { id: 'anthropic/claude-haiku-5-5-low', checked: true },
    { id: 'anthropic/claude-sonnet-5-5-medium', checked: false },
    { id: 'anthropic/claude-opus-5-5-medium', checked: false },
    { id: 'google/gemini-3.6-flash', checked: false },
    { id: 'google/gemini-3.5-flash-lite', checked: false },
    { id: 'local/qwen3.8-27b', checked: false },
    { id: 'local/qwen4-35b-a3b', checked: false },
    { id: 'local/inkling-2-mini', checked: false },
    { id: 'google/gemini-3-flash-preview', checked: false },
    // Attila 2026-07-07: haiku out of the defaults (too expensive per
    // unit of quality on this task) — still selectable.
    { id: 'anthropic/claude-haiku-4-5-low', checked: false },
    { id: 'anthropic/claude-haiku-4-5-medium', checked: false },
    { id: 'google/gemini-3.1-flash-lite', checked: true },
    { id: 'local/qwen3.6-27b', checked: false },
    { id: 'local/qwen3.6-35b-a3b', checked: false },
    { id: 'local/qwen2.5-vl-7b', checked: false },
    { id: 'local/gemma-4-26b-a4b-qat', checked: false }
  ];

  const defaults = MODEL_LIST.filter(entry => entry.checked).map(entry => entry.id);
  const panels = {
    default: defaults,
    extended: [...defaults, 'openai/gpt-6.1-terra-low', 'anthropic/claude-sonnet-5-5-medium'],
    frontier: ['openai/gpt-6.3-astra-medium', 'anthropic/claude-opus-5-5-medium', 'google/gemini-4-carbon-medium']
  };

  // Ordered PROVIDER display groups (Attila's reorg): scan by family, not by
  // cost tier. Each row still carries a cost-tier BADGE so relative price is
  // never lost. Within each generation, rows sort by ascending cost.
  const PROVIDER_GROUP_ORDER = ['OpenAI', 'Anthropic', 'Gemini', 'Local / Open'];

  function providerGroupFor(modelId) {
    const id = String(modelId || '');
    if (id.startsWith('openai/')) return 'OpenAI';
    if (id.startsWith('anthropic/')) return 'Anthropic';
    if (id.startsWith('google/')) return 'Gemini';
    return 'Local / Open';
  }

  // Display only: the class slug, label and monogram that mark a provider on a judge card.
  const PROVIDER_MARKS = {
    'OpenAI': { slug: 'openai', label: 'OpenAI', mark: 'O' },
    'Anthropic': { slug: 'anthropic', label: 'Anthropic', mark: 'A' },
    'Gemini': { slug: 'google', label: 'Google', mark: 'G' },
    'Local / Open': { slug: 'local', label: 'Local', mark: 'L' }
  };

  function providerMarkFor(modelId) {
    return PROVIDER_MARKS[providerGroupFor(modelId)];
  }

  // July input and output profiles are planning assumptions for new judges.
  const INPUT_TOKENS_PER_LABEL = 7500;
  const OUTPUT_TOKENS_BY_TIER = { none: 300, low: 450, medium: 950, high: 1160, xhigh: 1670 };
  // Optional per-model measured medians; empty by default (anchor to tiers).
  const MEASURED_OUTPUT_TOKENS = {};
  // Buckets on the real input-dominated scale: HIGH>=$20, MEDIUM>=$5, else LOW.
  const COST_TIER_THRESHOLDS = { high: 20.0, medium: 5.0 };
  const REASONING_SUFFIXES = ['xhigh', 'high', 'medium', 'low'];
  // v2 holds a reasoning level per local model; v1 held on/off booleans.
  const LOCAL_REASONING_SESSION_KEY = 'rush_local_reasoning_overrides_v2';
  // Reasoning levels offered per local model and the level it starts at.
  // Only models that differ from LOCAL_REASONING_FALLBACK are listed. Mirrors
  // local_reasoning_choices / local_reasoning_default in
  // pipeline/providers/registry.py; tests/test_local_reasoning_levels.py
  // keeps the two in step. Thinking is off by default (Attila, 2026-12-20);
  // Inkling cannot switch it fully off, so it starts at its low end.
  const LOCAL_REASONING_LEVELS = /* local-reasoning-levels:start */ {"local/inkling-2-mini": {"default": "low", "choices": ["none", "minimal", "low", "medium", "high"]}, "local/qwen3.6-27b-low": {"default": "low", "choices": ["none", "low", "medium", "high"]}} /* local-reasoning-levels:end */;
  const LOCAL_REASONING_FALLBACK = { default: 'none', choices: ['none', 'low', 'medium', 'high'] };
  const LOCAL_REASONING_LABELS = { none: 'Off', minimal: 'Minimal', low: 'Low', medium: 'Medium', high: 'High', xhigh: 'Extra high' };
  const localReasoningOverrides = readLocalReasoningOverrides();
  // Per-judge policy render (the policy-rendering × judge-scale knob): judges
  // toggled "compressed" label under the deterministic structural digest of
  // the policy bundle instead of the full render. Default ON only for the
  // measured drowned judge (qwen-7B: 0/6 under the full bundle, 8/8 under a
  // short prompt — 2026-07-09 probe).
  // _v2 (r58): the _v1 era shipped with a visually-dead toggle (r56 CSS
  // scoping bug), so stray clicks silently stored overrides users never saw
  // — e.g. sonnet-5-low stuck "On". Bumping the key discards those; the only
  // intended default is qwen-7B (the measured prompt-drowned judge).
  const COMPRESSED_POLICY_SESSION_KEY = 'rush_compressed_policy_overrides_v2';
  const DEFAULT_COMPRESSED_MODELS = new Set(['local/qwen2.5-vl-7b']);
  const compressedPolicyOverrides = readCompressedPolicyOverrides();

  // BEGIN generated rates (python -m scripts.sync_model_prices)
  const REVIEW_DATE = '2026-12-18';
  const FLASH_CHANGE_DATE = '2027-01-01';
  const PRICING_PER_MTOK = {
    "anthropic/claude-fable-5-2-high": {"input": 8.0, "output": 40.0},
    "anthropic/claude-haiku-4-5-low": {"input": 1.0, "output": 5.0},
    "anthropic/claude-haiku-4-5-medium": {"input": 1.0, "output": 5.0},
    "anthropic/claude-haiku-5-5-low": {"input": 0.1, "output": 0.5},
    "anthropic/claude-opus-4-6": {"input": 5.0, "output": 25.0},
    "anthropic/claude-opus-4-7": {"input": 5.0, "output": 25.0},
    "anthropic/claude-opus-5-5-medium": {"input": 4.0, "output": 20.0},
    "anthropic/claude-sonnet-4-6": {"input": 3.0, "output": 15.0},
    "anthropic/claude-sonnet-5-5-medium": {"input": 2.0, "output": 10.0},
    "anthropic/claude-sonnet-5-low": {"input": 2.0, "output": 10.0},
    "anthropic/claude-sonnet-5-medium": {"input": 2.0, "output": 10.0},
    "google/gemini-3-flash-preview": {"input": 0.5, "output": 3.0},
    "google/gemini-3.1-flash-lite": {"input": 0.25, "output": 1.5},
    "google/gemini-3.1-pro-preview": {"input": 2.0, "output": 12.0},
    "google/gemini-3.5-flash": {"input": 0.75, "output": 3.75},
    "google/gemini-3.5-flash-lite": {"input": 0.3, "output": 2.5},
    "google/gemini-3.6-flash": {"input": 0.75, "output": 3.75},
    "google/gemini-3.8-flash-low": {"input": 0.75, "output": 3.75},
    "google/gemini-4-carbon-medium": {"input": 4.0, "output": 20.0},
    "google/gemini-4-neon-medium": {"input": 3.0, "output": 15.0},
    "google/gemini-helium-low": {"input": 1.5, "output": 7.5},
    "local/gemma-4-26b-a4b-qat": {"input": 0.0, "output": 0.0},
    "local/inkling-2-mini": {"input": 0.0, "output": 0.0},
    "local/qwen2.5-vl-7b": {"input": 0.0, "output": 0.0},
    "local/qwen3.6-27b": {"input": 0.0, "output": 0.0},
    "local/qwen3.6-27b-low": {"input": 0.0, "output": 0.0},
    "local/qwen3.6-35b-a3b": {"input": 0.0, "output": 0.0},
    "local/qwen3.8-27b": {"input": 0.0, "output": 0.0},
    "local/qwen4-35b-a3b": {"input": 0.0, "output": 0.0},
    "openai/gpt-5.4-mini": {"input": 0.75, "output": 4.5},
    "openai/gpt-5.4-mini-high": {"input": 0.75, "output": 4.5},
    "openai/gpt-5.4-mini-low": {"input": 0.75, "output": 4.5},
    "openai/gpt-5.4-mini-medium": {"input": 0.75, "output": 4.5},
    "openai/gpt-5.4-mini-xhigh": {"input": 0.75, "output": 4.5},
    "openai/gpt-5.5": {"input": 5.0, "output": 30.0},
    "openai/gpt-5.5-high": {"input": 5.0, "output": 30.0},
    "openai/gpt-5.5-low": {"input": 5.0, "output": 30.0},
    "openai/gpt-5.5-medium": {"input": 5.0, "output": 30.0},
    "openai/gpt-5.5-xhigh": {"input": 5.0, "output": 30.0},
    "openai/gpt-6-luna-low": {"input": 0.1, "output": 0.5},
    "openai/gpt-6-luna-none": {"input": 0.1, "output": 0.5},
    "openai/gpt-6.1-terra-low": {"input": 1.0, "output": 5.0},
    "openai/gpt-6.2-sol-medium": {"input": 2.0, "output": 10.0},
    "openai/gpt-6.3-astra-medium": {"input": 8.0, "output": 40.0}
  };
  const SCHEDULED_PRICES = {
    "google/gemini-3.5-flash": {"input": 1.5, "output": 7.5},
    "google/gemini-3.6-flash": {"input": 1.5, "output": 7.5},
    "google/gemini-3.8-flash-low": {"input": 1.5, "output": 7.5}
  };
  const LONG_RATES = {
    "anthropic/claude-haiku-5-5-low": {"limit": 100000, "input": 0.5, "output": 2.5},
    "google/gemini-3.1-pro-preview": {"limit": 200000, "input": 4.0, "output": 18.0},
    "openai/gpt-5.5": {"limit": 272000, "input": 10.0, "output": 45.0},
    "openai/gpt-5.5-high": {"limit": 272000, "input": 10.0, "output": 45.0},
    "openai/gpt-5.5-low": {"limit": 272000, "input": 10.0, "output": 45.0},
    "openai/gpt-5.5-medium": {"limit": 272000, "input": 10.0, "output": 45.0},
    "openai/gpt-5.5-xhigh": {"limit": 272000, "input": 10.0, "output": 45.0},
    "openai/gpt-6-luna-low": {"limit": 272000, "input": 0.2, "output": 0.75},
    "openai/gpt-6-luna-none": {"limit": 272000, "input": 0.2, "output": 0.75},
    "openai/gpt-6.1-terra-low": {"limit": 272000, "input": 2.0, "output": 7.5},
    "openai/gpt-6.2-sol-medium": {"limit": 272000, "input": 4.0, "output": 15.0},
    "openai/gpt-6.3-astra-medium": {"limit": 272000, "input": 16.0, "output": 60.0}
  };
  // END generated rates

  const scheduled = new Date().toISOString().slice(0, 10) >= FLASH_CHANGE_DATE;
  if (scheduled) Object.assign(PRICING_PER_MTOK, SCHEDULED_PRICES);

  function ratesFor(model, inputTokens = INPUT_TOKENS_PER_LABEL) {
    const long = LONG_RATES[model];
    if (long && inputTokens > long.limit) return { input: long.input, output: long.output };
    return Object.hasOwn(PRICING_PER_MTOK, model) ? PRICING_PER_MTOK[model] : null;
  }

  function displayName(id) {
    const name = id.split('/').pop().replace(/-(xhigh|high|low|medium)$/, '');
    if (name.startsWith('gpt-')) return name.replace(/^gpt-/, 'GPT-')
      .replace(/-(luna|terra|astra|sol)$/, (_, family) => ' ' + family[0].toUpperCase() + family.slice(1))
      .replace('-mini', ' mini');
    if (name.startsWith('claude-')) return name.replace(/^claude-(\w+)-(\d+)(?:-(\d+))?.*$/,
      (_, family, major, minor) => 'Claude ' + family[0].toUpperCase() + family.slice(1) + ' ' + major + (minor ? '.' + minor : ''));
    return name.split('-').map(part => /^(vl|qat|\d+b|a\d+b)$/.test(part)
      ? part.toUpperCase() : part[0].toUpperCase() + part.slice(1)).join(' ').replace('Flash Lite', 'Flash-Lite');
  }

  window.RushCatalog = {
    displayName, panels,
    version: scheduled ? FLASH_CHANGE_DATE : REVIEW_DATE,
    models: MODEL_LIST,
    prices: PRICING_PER_MTOK,
    inputTokens: INPUT_TOKENS_PER_LABEL,
    outputTokens: estimateOutputTokensFor,
    ratesFor,
    estimate: estimatePerThousandLabels
  };

  const state = {
    runId: '',
    runModels: [],
    pollTimer: null,
    pollStartedAt: 0,
    finished: false,
    lastPayload: null,
    elapsedTimer: null,
    canceling: false,
    cancelError: ''
  };

  // Format a duration in seconds as mm:ss, or hh:mm:ss once it crosses an hour.
  function formatElapsed(totalSeconds) {
    const s = Math.max(0, Math.floor(Number(totalSeconds) || 0));
    const hh = Math.floor(s / 3600);
    const mm = Math.floor((s % 3600) / 60);
    const ss = s % 60;
    const pad = (n) => String(n).padStart(2, '0');
    return hh > 0 ? `${hh}:${pad(mm)}:${pad(ss)}` : `${pad(mm)}:${pad(ss)}`;
  }

  function payloadStatusValues(payload) {
    return [
      payload?.status,
      payload?.run_status,
      payload?.state,
      payload?.liveness_status,
      payload?.liveness?.status,
      payload?.liveness?.state
    ].filter(value => value !== undefined && value !== null).map(value => String(value).toLowerCase());
  }

  function runErroredCount(payload) {
    const direct = Number(payload?.errored_calls);
    if (Number.isFinite(direct)) return direct;
    const totals = payload?.totals && typeof payload.totals === 'object' ? Number(payload.totals.errored_calls) : 0;
    return Number.isFinite(totals) ? totals : 0;
  }

  function truthyApiFlag(value) {
    if (value === true || value === 1) return true;
    if (typeof value === 'string') return ['1', 'true', 'yes'].includes(value.toLowerCase());
    return false;
  }

  function completedWithErrors(payload) {
    const values = payloadStatusValues(payload);
    if (values.some(value => value.includes('abort') || value.includes('fail') || value.includes('cancel'))) return false;
    if (truthyApiFlag(payload?.completed_with_errors)) return true;
    if (values.some(value => value.includes('completed_with_errors'))) return true;
    const errored = runErroredCount(payload);
    if (errored <= 0) return false;
    if (values.some(value => value.includes('complete') || value.includes('success') || value.includes('finish'))) return true;
    return !!payload?.finished_at && payload?.running !== true;
  }

  function runStateLabel(payload) {
    const values = payloadStatusValues(payload);
    if (payload?.stale === true || payload?.is_stale === true || payload?.liveness?.stale === true) return 'stale';
    if (values.some(value => value.includes('stale'))) return 'stale';
    if (values.some(value => value === 'cancel' || value.includes('canceled') || value.includes('cancelled'))) return 'canceled';
    if (values.some(value => value.includes('abort'))) return 'aborted';
    if (completedWithErrors(payload)) return 'completed-with-errors';
    if (payload?.returncode !== undefined && payload?.returncode !== null && Number(payload.returncode) !== 0) return 'failed';
    if (values.some(value => value.includes('fail') || value.includes('error'))) return 'failed';
    if (payload?.running === true) {
      const start = new Date(payload.started_at || '').getTime();
      if (Number.isFinite(start) && Date.now() - start > MAX_POLL_MS) return 'stale';
      return 'running';
    }
    if (values.some(value => value.includes('complete') || value.includes('success') || value.includes('finish'))) return 'finished';
    if (payload?.finished_at) return 'finished';
    if (payload?.running === false && payload?.finished_at == null) return 'stopped';
    return payload ? 'finished' : 'unknown';
  }

  function isLiveRun(payload) {
    return runStateLabel(payload) === 'running';
  }

  // Live elapsed: from started_at to finished_at (frozen) or now only while live.
  function elapsedSecondsFor(payload) {
    if (!payload || !payload.started_at) return null;
    const start = new Date(payload.started_at).getTime();
    if (!Number.isFinite(start)) return null;
    if (!isLiveRun(payload) && !payload.finished_at) {
      return isNumber(payload.elapsed_seconds) && payload.elapsed_seconds < (MAX_POLL_MS / 1000)
        ? payload.elapsed_seconds
        : null;
    }
    const end = payload.finished_at ? new Date(payload.finished_at).getTime() : Date.now();
    if (!Number.isFinite(end)) return null;
    return Math.max(0, (end - start) / 1000);
  }

  function elapsedTextFor(payload) {
    const label = runStateLabel(payload);
    if (['aborted', 'canceled', 'stale', 'failed', 'stopped'].includes(label) && !payload?.finished_at) return label;
    const secs = elapsedSecondsFor(payload);
    return secs === null ? '—' : formatElapsed(secs);
  }

  function updateElapsed() {
    const el = $('#runTriggerElapsed');
    if (!el) return;
    el.textContent = elapsedTextFor(state.lastPayload);
  }

  function stopElapsedTicker() {
    if (state.elapsedTimer) window.clearInterval(state.elapsedTimer);
    state.elapsedTimer = null;
  }

  function startElapsedTicker() {
    stopElapsedTicker();
    updateElapsed();
    state.elapsedTimer = window.setInterval(updateElapsed, 1000);
  }

  function arrayFromMaybeObject(value) {
    if (Array.isArray(value)) return value;
    if (!value || typeof value !== 'object') return [];
    return Object.entries(value).map(([key, row]) => (
      row && typeof row === 'object' ? { model: key, ...row } : { model: key, value: row }
    ));
  }

  function numericField(row, fields) {
    for (const field of fields) {
      const value = row?.[field];
      if (isNumber(value)) return value;
      if (typeof value === 'string' && value.trim() !== '') {
        const parsed = Number(value);
        if (Number.isFinite(parsed)) return parsed;
      }
    }
    return null;
  }

  function modelIdFromRow(row) {
    return String(row?.model || row?.model_id || row?.labeler_id || row?.id || '').trim();
  }

  function extractRequestedModels(payload) {
    const candidates = [
      payload?.models,
      payload?.model_ids,
      payload?.request?.models,
      payload?.manifest?.models
    ];
    for (const candidate of candidates) {
      const models = arrayFromMaybeObject(candidate).map(item => {
        if (typeof item === 'string') return item;
        return item?.model || item?.model_id || item?.id || '';
      }).filter(Boolean);
      if (models.length) return Array.from(new Set(models.map(String)));
    }
    return Array.isArray(state.runModels) ? state.runModels : [];
  }

  function mergeModelTelemetry(speedRows, costRows) {
    const byModel = new Map();
    const mergeRow = (base, row, model) => {
      const merged = { ...(base || {}), model };
      for (const [key, value] of Object.entries(row || {})) {
        if (value === undefined || value === null || value === '') continue;
        merged[key] = value;
      }
      return merged;
    };
    for (const row of speedRows) {
      const model = modelIdFromRow(row);
      if (!model) continue;
      byModel.set(model, mergeRow(byModel.get(model), row, model));
    }
    for (const row of costRows) {
      const model = modelIdFromRow(row);
      if (!model) continue;
      byModel.set(model, mergeRow(byModel.get(model), row, model));
    }
    return Array.from(byModel.values());
  }

  function modelSpeedSummaryRows(summary) {
    const nestedRows = [
      ...arrayFromMaybeObject(summary?.models),
      ...arrayFromMaybeObject(summary?.per_model)
    ];
    const hasNestedShape = summary && typeof summary === 'object' && !Array.isArray(summary)
      && ('models' in summary || 'per_model' in summary);
    if (nestedRows.length || hasNestedShape) {
      return nestedRows;
    }
    return arrayFromMaybeObject(summary);
  }

  function normalizedModelTelemetryRows(payload) {
    // Consumed telemetry fields:
    // model/model_id, avg_s_per_call (fallback avg_latency_ms/1000),
    // tokens_per_sec, total_input/output_tokens, total_cost/total_cost_usd, calls_done.
    const speedRows = [
      ...modelSpeedSummaryRows(payload?.model_speed_summary),
      ...arrayFromMaybeObject(payload?.model_speed),
      ...arrayFromMaybeObject(payload?.per_model_speed),
      ...arrayFromMaybeObject(payload?.speed?.per_model),
      ...arrayFromMaybeObject(payload?.telemetry?.per_model),
      ...arrayFromMaybeObject(payload?.per_model)
    ];
    const costRows = arrayFromMaybeObject(payload?.cost?.per_model);
    let rows = mergeModelTelemetry(speedRows, costRows);
    const requested = extractRequestedModels(payload);
    if (requested.length) {
      const allowed = new Set(requested);
      const filtered = rows.filter(row => allowed.has(modelIdFromRow(row)));
      rows = filtered.length ? filtered : [];
    }
    return rows.map(row => {
      const avgSec = numericField(row, ['avg_s_per_call', 'avg_seconds_per_call', 'avg_sec_per_call', 'avg_latency_s', 'avg_latency_seconds']);
      const avgMs = numericField(row, ['avg_latency_ms', 'latency_ms_avg']);
      const inputTokens = numericField(row, ['total_input_tokens', 'input_tokens']);
      const outputTokens = numericField(row, ['total_output_tokens', 'output_tokens']);
      const totalTokens = numericField(row, ['total_tokens', 'tokens_total'])
        ?? (inputTokens !== null || outputTokens !== null ? (inputTokens || 0) + (outputTokens || 0) : null);
      const callsDone = numericField(row, ['calls_done', 'n_calls', 'completed_calls', 'calls', 'images']);
      const callsTotal = numericField(row, ['calls_total', 'expected_calls', 'total_calls']);
      return {
        model: modelIdFromRow(row),
        avg_s_per_call: avgSec !== null ? avgSec : (avgMs !== null ? avgMs / 1000 : null),
        tokens_per_sec: numericField(row, ['tokens_per_sec', 'tokens_per_second', 'output_tokens_per_sec', 'output_tokens_per_second']),
        images_per_min: numericField(row, ['images_per_min', 'imgs_per_min', 'images_per_minute', 'throughput_imgs_per_min']),
        total_tokens: totalTokens,
        total_cost: numericField(row, ['total_cost', 'total_cost_usd', 'cost_usd']),
        calls_done: callsDone,
        calls_total: callsTotal,
        done: row?.done === true || (callsDone !== null && callsTotal !== null && callsTotal > 0 && callsDone >= callsTotal)
      };
    }).filter(row => row.model);
  }

  function formatNumber(value, digits = 1) {
    return isNumber(value) ? value.toLocaleString(undefined, { maximumFractionDigits: digits }) : '—';
  }

  function formatInteger(value) {
    return isNumber(value) ? Math.round(value).toLocaleString() : '—';
  }

  function renderModelSpeed(payload) {
    const target = $('#runTriggerModelSpeed');
    if (!target) return;
    const rows = normalizedModelTelemetryRows(payload);
    if (!rows.length) { target.innerHTML = ''; return; }
    const body = rows.map((r) => {
      const callTotal = isNumber(r.calls_total) ? `/${esc(formatInteger(r.calls_total))}` : '';
      const doneText = r.done ? ' · done' : '';
      const callNote = isNumber(r.calls_done)
        ? `<small>${esc(formatInteger(r.calls_done))}${callTotal} call(s)${doneText}</small>`
        : (r.done ? `<small>done</small>` : '');
      return `<tr class="run-model-speed-row${r.done ? ' run-model-speed-row--done' : ''}">`
        + `<td><code>${esc(compactModelName(r.model))}</code>${callNote}</td>`
        + `<td>${esc(isNumber(r.avg_s_per_call) ? r.avg_s_per_call.toFixed(2) : '—')}</td>`
        + `<td>${esc(formatNumber(r.tokens_per_sec, 1))}</td>`
        + `<td>${esc(formatNumber(r.images_per_min, 1))}</td>`
        + `<td>${esc(formatInteger(r.total_tokens))}</td>`
        + `<td>${esc(formatUsd(r.total_cost))}</td></tr>`;
    }).join('');
    target.innerHTML = `<div class="compact-table"><table class="run-model-speed-table misalignment"><thead><tr>`
      + `<th>Model</th><th>Avg s/call</th><th>Tokens/sec</th><th>Images/min</th><th>Total tokens</th><th>Total cost</th>`
      + `</tr></thead><tbody>${body}</tbody></table></div>`;
  }

  function activeDemo() {
    return typeof window.rushActiveDemo === 'function'
      ? window.rushActiveDemo()
      : { id: 'genai', policyGraph: { area: 'Generative_AI' } };
  }

  function reasoningTierFor(model) {
    const tail = String(model || '').split('-').pop();
    return REASONING_SUFFIXES.includes(tail) ? tail : 'none';
  }

  // Estimated OUTPUT tokens: measured median when present, else the tier table.
  function estimateOutputTokensFor(model) {
    const measured = MEASURED_OUTPUT_TOKENS[model];
    if (measured !== undefined) return measured;
    return OUTPUT_TOKENS_BY_TIER[reasoningTierFor(model)];
  }

  // Standard list rates with no cache, one request per item.
  function estimatePerThousandLabels(
    model, inputTokens = INPUT_TOKENS_PER_LABEL, outputTokens = estimateOutputTokensFor(model)
  ) {
    const pricing = ratesFor(model, inputTokens);
    if (!pricing || !Number.isFinite(inputTokens) || !Number.isFinite(outputTokens)
      || inputTokens < 0 || outputTokens < 0) return null;
    return (pricing.input * inputTokens + pricing.output * outputTokens) / 1000;
  }

  // Derive the display bucket from the computed estimate (Bug 2). Locals get
  // their own dedicated tier (Bug 3).
  function costTierFor(model) {
    if (isLocalModel(model)) return 'LOCAL';
    const estimate = estimatePerThousandLabels(model);
    if (estimate === null) return 'LOW';
    if (estimate >= COST_TIER_THRESHOLDS.high) return 'HIGH';
    if (estimate >= COST_TIER_THRESHOLDS.medium) return 'MEDIUM';
    return 'LOW';
  }

  function selectedModels() {
    const picker = $('#runTriggerModels');
    return Array.from(picker?.querySelectorAll('input.model-select-input[type="checkbox"]:checked') || [])
      .map(input => input.value)
      .filter(Boolean);
  }

  function isLocalModel(modelId) {
    return String(modelId || '').startsWith('local/');
  }

  function activePolicyArea() {
    return activeDemo().policyGraph?.area || 'Generative_AI';
  }

  function localReasoningLevels(modelId) {
    // Same default on every demo (Attila 2026-07-09: unify GenAI and MNIST).
    return LOCAL_REASONING_LEVELS[modelId] || LOCAL_REASONING_FALLBACK;
  }

  function localReasoningLabel(modelId, level) {
    // LM Studio calls Inkling's lowest level None, but measured in RUSH
    // (2026-12-20) it reasons about twice as much there as on Minimal or Low
    // and is slowest; for Qwen and the rest none means thinking off.
    if (level === 'none' && localReasoningLevels(modelId).choices.includes('minimal')) return 'None (reasons more)';
    return LOCAL_REASONING_LABELS[level] || level;
  }

  function readLocalReasoningOverrides() {
    try {
      const raw = window.sessionStorage.getItem(LOCAL_REASONING_SESSION_KEY);
      if (!raw) return {};
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
    } catch (error) {
      return {};
    }
  }

  function writeLocalReasoningOverrides() {
    try {
      window.sessionStorage.setItem(LOCAL_REASONING_SESSION_KEY, JSON.stringify(localReasoningOverrides));
    } catch (error) {
      /* sessionStorage is optional; the in-memory object still tracks this page. */
    }
  }

  function hasLocalReasoningOverride(modelId) {
    return Object.prototype.hasOwnProperty.call(localReasoningOverrides, modelId);
  }

  function localReasoningLevel(modelId) {
    const { default: fallback, choices } = localReasoningLevels(modelId);
    const picked = hasLocalReasoningOverride(modelId) ? localReasoningOverrides[modelId] : null;
    return choices.includes(picked) ? picked : fallback;
  }

  function localReasoningForSelectedModels(models = selectedModels()) {
    return models.filter(isLocalModel).reduce((payload, modelId) => {
      payload[modelId] = localReasoningLevel(modelId);
      return payload;
    }, {});
  }

  function readCompressedPolicyOverrides() {
    try {
      const raw = window.sessionStorage.getItem(COMPRESSED_POLICY_SESSION_KEY);
      if (!raw) return {};
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
    } catch (error) {
      return {};
    }
  }

  function writeCompressedPolicyOverrides() {
    try {
      window.sessionStorage.setItem(COMPRESSED_POLICY_SESSION_KEY, JSON.stringify(compressedPolicyOverrides));
    } catch (error) { /* in-memory object still tracks this page */ }
  }

  function compressedPolicyEnabled(modelId) {
    if (Object.prototype.hasOwnProperty.call(compressedPolicyOverrides, modelId)) {
      return compressedPolicyOverrides[modelId] === true;
    }
    return DEFAULT_COMPRESSED_MODELS.has(modelId);
  }

  function compressedModelsForSelected(models = selectedModels()) {
    return models.filter(compressedPolicyEnabled);
  }
  // The experiment form (experiment.js) reads the same picker.
  window.rushCompressedModelsForSelected = compressedModelsForSelected;

  function renderCompressedPolicyToggle(model) {
    const enabled = compressedPolicyEnabled(model);
    return `
      <div class="local-reasoning-control" data-compressed-policy-for="${attr(model)}">
        <span class="local-reasoning-label" title="Prompt compression. On = this judge labels under the compressed policy (the deterministic structural digest: rationale/SME-workflow/curation sections dropped, every decision rule kept verbatim). Off = the full policy bundle. Small judges measurably collapse under the full bundle (qwen-7B: 0/6 detected under the full ~25k-char policy, 8/8 under a short prompt). The policy-length × judge-capacity research knob; recorded on every run.">Compress</span>
        <label class="local-reasoning-switch" aria-label="Prompt compression for ${attr(model)}">
          <input class="compressed-policy-input" type="checkbox" data-compressed-policy-model="${attr(model)}"${enabled ? ' checked' : ''} />
          <span class="local-reasoning-slider" aria-hidden="true"></span>
          <span class="local-reasoning-state">${enabled ? 'On' : 'Off'}</span>
        </label>
      </div>`;
  }

  function renderLocalReasoningToggle(model) {
    const level = localReasoningLevel(model);
    const { default: fallback, choices } = localReasoningLevels(model);
    const options = choices.map(choice => {
      const label = localReasoningLabel(model, choice) + (choice === fallback ? ' (default)' : '');
      return `<option value="${attr(choice)}"${choice === level ? ' selected' : ''}>${esc(label)}</option>`;
    }).join('');
    return `
      <div class="local-reasoning-control" data-local-reasoning-for="${attr(model)}">
        <span class="local-reasoning-label" title="How much this local model thinks before it answers. Off (or the lowest level) is fastest and is the default for labeling.">Reasoning</span>
        <select class="local-reasoning-select" data-local-reasoning-model="${attr(model)}" aria-label="Reasoning for ${attr(model)}">${options}</select>
      </div>`;
  }

  function syncLocalReasoningControls() {
    document.querySelectorAll('.local-reasoning-select').forEach(select => {
      const model = select.dataset.localReasoningModel || '';
      select.value = localReasoningLevel(model);
    });
  }

  function parsePositiveInt(raw, fallback, label) {
    const text = String(raw ?? '').trim();
    if (text && !/^\d+$/.test(text)) {
      throw new Error(`${label} must be a positive integer.`);
    }
    const value = text ? Number.parseInt(text, 10) : fallback;
    if (!Number.isInteger(value) || value < 1) {
      throw new Error(`${label} must be a positive integer.`);
    }
    return value;
  }

  function renderModelPick(model, checked, isLocal) {
    const badgeTier = isLocal ? 'LOCAL' : costTierFor(model);
    // The card shows the price, its unit and a note as separate parts of one estimate line.
    let priceText = '';
    let unitText;
    let noteText = '';
    if (isLocal) {
      priceText = '$0';
      unitText = 'API fees';
      noteText = model === 'local/qwen4-35b-a3b' ? 'test alone on both 3090s' : 'hardware excluded';
    } else {
      const estimate = estimatePerThousandLabels(model);
      const tier = reasoningTierFor(model);
      if (estimate === null) {
        unitText = 'estimate unavailable';
      } else {
        priceText = `$${estimate.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 4 })}`;
        unitText = '/ 1k calls';
        noteText = tier === 'none' ? '' : `${tier} reasoning`;
      }
    }
    // Measured throughput from this machine's recent runs, when we have it:
    // seconds/image (call latency) and output tokens/second.
    const speed = MODEL_SECONDS_PER_IMAGE[model];
    const speedBits = [];
    if (speed && speed.seconds) {
      speedBits.push(`~${speed.seconds < 10 ? speed.seconds.toFixed(1) : Math.round(speed.seconds)}s/img`);
    }
    if (speed && speed.toks) {
      speedBits.push(`${speed.toks >= 100 ? Math.round(speed.toks) : speed.toks.toFixed(1)} tok/s`);
    }
    const speedText = speedBits.length
      ? `<em class="model-speed" title="median over ${speed.samples} recent run(s) on this machine: seconds/image · tokens/second">${speedBits.join(' · ')}</em>`
      : '';
    const localClass = isLocal ? ' model-pick--local' : '';
    const badge = `<span class="cost-badge cost-badge--${badgeTier.toLowerCase()}" title="Relative COST tier from the estimated $/1k labels${isLocal ? ' (local GPU, no API fee)' : ''}">${isLocal ? 'Local' : esc(badgeTier[0] + badgeTier.slice(1).toLowerCase()) + ' cost'}</span>`;
    const reasoningToggle = isLocal ? renderLocalReasoningToggle(model) : '';
    const policyToggle = renderCompressedPolicyToggle(model);
    const provider = providerMarkFor(model);
    const note = noteText ? `<span class="model-note">${esc(noteText)}</span>` : '';
    const price = priceText ? `<b>${esc(priceText)}</b> ` : '';
    return `
      <div class="model-pick model-pick--${provider.slug}${localClass}">
        <label class="model-pick-select">
          <input class="model-select-input" type="checkbox" value="${attr(model)}"${checked ? ' checked' : ''} />
          <span class="model-mark" aria-hidden="true">${esc(provider.mark)}</span>
          <span class="model-pick-body">
            <span class="model-provider">${esc(provider.label)}</span>
            <strong title="${attr(model)}">${esc(displayName(model))}</strong>
            <code class="model-id" aria-hidden="true">${esc(model)}</code>
            ${note}
            <em class="rough-estimate">${price}${esc(unitText)}</em>
            ${speedText}
          </span>
          ${badge}
        </label>
        <div class="model-pick-options">
          ${reasoningToggle}
          ${policyToggle}
        </div>
      </div>`;
  }

  // model_id -> { seconds: median s/image, toks: median output tokens/s,
  // samples: n runs } aggregated from this machine's recent runs' per-model
  // timing (server-recorded).
  let MODEL_SECONDS_PER_IMAGE = {};

  async function refreshModelSpeedEstimates() {
    try {
      // Speed is per-model / demo-agnostic; pull both demo lists for more samples.
      const results = await Promise.all(
        ['mnist', 'genai'].map(demo =>
          rushApiGetJson(`/api/runs?demo=${encodeURIComponent(demo)}`).catch(() => null))
      );
      const perModel = {};
      for (const data of results) {
        for (const run of (data && Array.isArray(data.runs) ? data.runs : [])) {
          const rows = run.model_speed_summary && Array.isArray(run.model_speed_summary.models)
            ? run.model_speed_summary.models : [];
          for (const m of rows) {
            const s = Number(m.avg_s_per_call);
            const t = Number(m.tokens_per_sec);
            if (m.model_id && Number.isFinite(s) && s > 0) {
              (perModel[m.model_id] = perModel[m.model_id] || []).push({
                s, t: Number.isFinite(t) && t > 0 ? t : null
              });
            }
          }
        }
      }
      const median = (values) => {
        if (!values.length) return null;
        const sorted = [...values].sort((a, b) => a - b);
        return sorted[Math.floor(sorted.length / 2)];
      };
      const next = {};
      for (const [id, arr] of Object.entries(perModel)) {
        next[id] = {
          seconds: median(arr.map(r => r.s)),
          toks: median(arr.map(r => r.t).filter(v => v !== null)),
          samples: arr.length
        };
      }
      MODEL_SECONDS_PER_IMAGE = next;
      populateModels();  // re-render rows with the measured speed
    } catch (_e) { /* speed estimate is best-effort */ }
  }

  function populateModels() {
    const picker = $('#runTriggerModels');
    if (!picker) return;
    // The "view compressed render" link follows the active demo's area — it
    // serves the exact digest a compressed judge labels under.
    const renderLink = document.getElementById('compressedRenderLink');
    if (renderLink) {
      renderLink.href = `/api/policy/render?area=${encodeURIComponent(activePolicyArea())}&version=v0.1&render=compressed`;
    }
    // Group every model by PROVIDER so a family is easy to scan (Attila's
    // reorg). Within a group, sort by price high-to-low; each row still carries its
    // computed $/1k estimate and a cost-tier badge.
    const groups = new Map(PROVIDER_GROUP_ORDER.map(group => [group, []]));
    for (const entry of MODEL_LIST) {
      const group = providerGroupFor(entry.id);
      (groups.get(group) || groups.get('Local / Open')).push(entry);
    }
    // Timing history arrives after the first render. Keep user choices, including an empty panel.
    const selected = new Map([...picker.querySelectorAll('.model-select-input')].map(el => [el.value, el.checked]));
    picker.innerHTML = PROVIDER_GROUP_ORDER.map(group => {
      const entries = groups.get(group);
      if (!entries.length) return '';
      // Within each vendor, put the latest generation above legacy choices.
      const current = id => /^(openai\/gpt-6|anthropic\/claude-\w+-5-[25]-|google\/gemini-(helium|4-|3\.8-|3\.[15]-flash-lite))/.test(id);
      entries.sort((a, b) => Number(current(b.id)) - Number(current(a.id)) ||
        (estimatePerThousandLabels(a.id) || 0) - (estimatePerThousandLabels(b.id) || 0));
      const localClass = group === 'Local / Open' ? ' model-picker-provider--local' : '';
      const provider = PROVIDER_MARKS[group];
      // Each provider is a SELF-CONTAINED block: a full-width header sitting
      // directly above a 2-up grid of ONLY that provider's model rows. Groups
      // stack vertically so a header can never split away from its models
      // across a column break (Attila's screenshot bug).
      const rows = entries.map(entry => renderModelPick(entry.id, selected.get(entry.id) ?? entry.checked, isLocalModel(entry.id))).join('');
      return `
      <div class="model-picker-group model-picker-group--${provider.slug}">
        <div class="model-picker-provider${localClass}">
          <span class="model-mark" aria-hidden="true">${esc(provider.mark)}</span>
          <span class="model-picker-provider-name">${esc(group)}</span>
          <span class="model-picker-provider-count">${entries.length} ${entries.length === 1 ? 'model' : 'models'}</span>
        </div>
        <div class="model-picker-grid">${rows}</div>
      </div>`;
    }).join('');
    syncLocalReasoningControls();
  }

  function populatePolicies() {
    const current = window.RUSH_API?.catalog?.currentPolicyVersion || '';
    const select = $('#runTriggerPolicyVersion');
    if (select) select.innerHTML = rushApiPolicyVersionOptions(current, false);
  }

  function status(message, isError = false) {
    rushApiStatus('#runTriggerStatusLine', message, isError);
  }

  function lifecycleTitle(lifecycle, payload = null) {
    if (lifecycle === 'completed-with-errors') {
      const count = runErroredCount(payload);
      return `Completed · ${count} errored`;
    }
    const titles = {
      aborted: 'Aborted',
      canceled: 'Canceled',
      failed: 'Failed',
      finished: 'Finished',
      running: 'Running',
      stale: 'Stale',
      stopped: 'Stopped',
      unknown: 'Unknown'
    };
    return titles[lifecycle] || lifecycle;
  }

  function runToken(payload) {
    return payload?.run_id || payload?.job_id || state.runId;
  }

  function ensureRunStatusControls() {
    const row = $('#runTriggerStatusPanel .progress-row');
    if (!row) return {};

    let lifecycleBadge = $('#runTriggerLifecycleBadge');
    if (!lifecycleBadge) {
      lifecycleBadge = document.createElement('span');
      lifecycleBadge.id = 'runTriggerLifecycleBadge';
      lifecycleBadge.className = 'run-status-chip';
      row.appendChild(lifecycleBadge);
    }

    let cancelButton = $('#cancelRunButton');
    if (!cancelButton) {
      cancelButton = document.createElement('button');
      cancelButton.id = 'cancelRunButton';
      cancelButton.type = 'button';
      cancelButton.className = 'cancel-run-button';
      cancelButton.textContent = 'Cancel run';
      cancelButton.addEventListener('click', cancelRun);
      row.appendChild(cancelButton);
    }

    let cancelMessage = $('#runTriggerCancelMessage');
    if (!cancelMessage) {
      cancelMessage = document.createElement('small');
      cancelMessage.id = 'runTriggerCancelMessage';
      cancelMessage.className = 'cancel-run-message';
      cancelMessage.hidden = true;
      row.appendChild(cancelMessage);
    }

    return { lifecycleBadge, cancelButton, cancelMessage };
  }

  function renderRunStatusControls(payload, lifecycle, running) {
    const { lifecycleBadge, cancelButton, cancelMessage } = ensureRunStatusControls();
    if (lifecycleBadge) {
      lifecycleBadge.textContent = lifecycleTitle(lifecycle, payload);
      lifecycleBadge.className = `run-status-chip status-${lifecycle}`;
      lifecycleBadge.hidden = lifecycle === 'unknown';
    }
    if (cancelButton) {
      cancelButton.hidden = !running;
      cancelButton.disabled = state.canceling;
      cancelButton.textContent = state.canceling ? 'canceling…' : 'Cancel run';
      cancelButton.dataset.runToken = runToken(payload) || '';
    }
    if (cancelMessage) {
      cancelMessage.textContent = state.cancelError;
      cancelMessage.hidden = !state.cancelError;
    }
  }

  function ensureRunErrorsPanel() {
    let panel = $('#runTriggerErrors');
    if (panel) return panel;
    const host = $('#runTriggerModelSpeed') || $('#runTriggerSummary');
    if (!host || !host.parentNode) return null;
    panel = document.createElement('div');
    panel.id = 'runTriggerErrors';
    panel.className = 'run-error-panel';
    panel.hidden = true;
    host.insertAdjacentElement('afterend', panel);
    return panel;
  }

  async function updateRunErrors(payload) {
    const panel = ensureRunErrorsPanel();
    if (!panel) return;
    const runId = payload?.run_id || state.runId;
    const errored = runErroredCount(payload);
    if (!runId || errored <= 0) {
      panel.hidden = true;
      panel.innerHTML = '';
      return;
    }
    const rows = typeof window.rushFetchRunErrors === 'function'
      ? await window.rushFetchRunErrors(runId)
      : [];
    if ((payload?.run_id || state.runId) !== runId) return;
    const renderer = window.rushRenderRunErrorDetails;
    panel.innerHTML = typeof renderer === 'function'
      ? renderer(rows, errored)
      : `<p class="muted">${errored} errored call(s) recorded.</p>`;
    panel.hidden = false;
  }

  async function cancelRun() {
    const token = runToken(state.lastPayload);
    if (!token || state.canceling) return;
    if (!window.confirm('Cancel this run? The job will be terminated.')) return;
    state.canceling = true;
    state.cancelError = '';
    renderRunStatusControls(state.lastPayload, runStateLabel(state.lastPayload), true);
    try {
      await rushApiPostJson(`/api/runs/${encodeURIComponent(token)}/cancel`, {});
      status(`Cancel requested for ${token}; waiting for terminal status…`);
      schedulePoll();
    } catch (error) {
      state.canceling = false;
      state.cancelError = `Cancel failed: ${error.message}`;
      renderRunStatusControls(state.lastPayload, runStateLabel(state.lastPayload), isLiveRun(state.lastPayload));
      status(state.cancelError, true);
    }
  }

  function buildStartPayload() {
    const models = selectedModels();
    const split = ($('#runTriggerSplit')?.value || 'all').trim() || 'all';
    const sampleIds = ($('#runTriggerSampleIds')?.value || '').trim();
    const kPerSplit = parsePositiveInt($('#runTriggerBatchSize')?.value, 20, 'k per split');
    const requestedImagesPerCall = parsePositiveInt($('#runTriggerImagesPerCall')?.value, 5, 'Images per API call');
    const allSelectedModelsAreLocal = models.length > 0 && models.every(isLocalModel);
    const batchSize = allSelectedModelsAreLocal ? 1 : requestedImagesPerCall;
    const limit = sampleIds ? null : kPerSplit;
    const allowSpend = $('#runTriggerAllowSpend')?.checked === true;
    let concurrency = parsePositiveInt($('#runTriggerConcurrency')?.value, 4, 'Parallelism');
    if (concurrency > 4) concurrency = 4;
    if (!models.length) throw new Error('Select at least one model.');
    const localReasoning = localReasoningForSelectedModels(models);
    return {
      demo: activeDemo().id || 'genai',
      area: activePolicyArea(),
      models,
      local_reasoning: localReasoning,
      compressed_models: compressedModelsForSelected(models),
      label_cache: $('#runTriggerLabelCache')?.checked === true,
      split,
      limit: sampleIds ? null : limit,
      sample_ids: sampleIds || null,
      policy_version: $('#runTriggerPolicyVersion')?.value || window.RUSH_API?.catalog?.currentPolicyVersion || 'v0.1',
      mode: $('#runTriggerMode')?.value || 'cold_start',
      allow_spend: allowSpend,
      allow_holdout: (split === 'holdout' || split === 'all') && allowSpend,
      concurrency,
      batch_size: batchSize
    };
  }

  function addLaunchPin(payload) {
    const pin = window.prompt('Enter code to run');
    if (pin === null) throw new Error('Run launch canceled.');
    const normalized = String(pin).trim();
    if (!normalized) throw new Error('Enter code to run.');
    return { ...payload, launch_pin: normalized };
  }

  function stopPolling() {
    if (state.pollTimer) window.clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }

  function schedulePoll() {
    stopPolling();
    if (!state.runId || state.finished) return;
    if (Date.now() - state.pollStartedAt > MAX_POLL_MS) {
      status('Stopped polling after 12 hours. Refresh the page to resume watching the run.', true);
      return;
    }
    state.pollTimer = window.setTimeout(() => pollStatus(), POLL_MS);
  }

  function formatUsd(value) {
    return isNumber(value) ? `$${value.toFixed(value >= 1 ? 2 : 4)}` : '—';
  }

  // Prefer the manifest-recorded per-batch total once the run finalizes; fall
  // back to the live running estimate summed from label votes mid-run.
  function costValue(payload) {
    if (payload && isNumber(payload.recorded_cost_usd)) return payload.recorded_cost_usd;
    return payload ? payload.running_cost_usd_estimate : undefined;
  }

  function costNote(payload) {
    const cost = payload && payload.cost;
    if (cost && Array.isArray(cost.per_batch) && cost.per_batch.length) {
      const cpi = isNumber(cost.cost_per_image_usd) ? `$${cost.cost_per_image_usd.toFixed(4)}/img` : '—/img';
      return `${cost.per_batch.length} batch(es) recorded · ${cpi}`;
    }
    return 'estimated live spend';
  }

  function compactModelName(model) {
    return String(model || 'unknown')
      .replace(/^openai\//, 'OpenAI ')
      .replace(/^anthropic\//, 'Anthropic ')
      .replace(/^google\//, 'Google ');
  }

  function renderStatusSummary(payload, completed, expected, errored) {
    const target = $('#runTriggerSummary');
    if (!target) return;
    const models = extractRequestedModels(payload);
    const modelCount = models.length || '—';
    const imageCount = expected && models.length ? Math.ceil(expected / models.length) : ($('#runTriggerBatchSize')?.value || '20');
    const succeeded = completed;
    const started = payload.started_at ? new Date(payload.started_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '—';
    const lifecycle = runStateLabel(payload);
    const modelBreakdown = models.length ? models.map(compactModelName).join(' · ') : 'No models selected';
    const elapsedText = elapsedTextFor(payload);
    const timeNote = `started ${started}${payload.finished_at ? ' · final' : lifecycle !== 'running' ? ` · ${lifecycle}` : ''}`;
    const cards = [
      ['Images', imageCount, `split ${$('#runTriggerSplit')?.value || 'all'}`],
      ['Models', modelCount, modelBreakdown],
      ['Time', `__ELAPSED__${elapsedText}`, timeNote],
      ['Cost', formatUsd(costValue(payload)), costNote(payload)],
      ['Calls', `${succeeded}/${expected || '—'}`, errored ? `${errored} error(s)` : 'no errors reported']
    ];
    target.innerHTML = cards.map(([label, value, note]) => {
      const raw = String(value);
      const valueHtml = raw.startsWith('__ELAPSED__')
        ? `<strong id="runTriggerElapsed">${esc(raw.slice('__ELAPSED__'.length))}</strong>`
        : `<strong>${esc(raw)}</strong>`;
      return `
      <article class="run-summary-metric">
        <span>${esc(label)}</span>
        ${valueHtml}
        <p>${esc(note)}</p>
      </article>`;
    }).join('');
  }

  function renderStatus(payload) {
    state.lastPayload = payload;
    const requestedModels = extractRequestedModels(payload);
    if (requestedModels.length) state.runModels = requestedModels;
    const panel = $('#runTriggerStatusPanel');
    if (panel) panel.hidden = false;
    const completed = Number(payload.completed_calls || 0);
    const expected = Number(payload.expected_calls || 0);
    const errored = Number(payload.errored_calls || 0);
    const attempted = completed + errored;
    const progress = completedWithErrors(payload) && expected > 0
      ? Math.min(1, attempted / expected)
      : (isNumber(payload.progress) ? payload.progress : (expected > 0 ? attempted / expected : 0));
    const width = Math.max(0, Math.min(100, progress * 100));
    const runId = payload.run_id || state.runId;
    const runIdEl = $('#runTriggerRunId');
    if (runIdEl) runIdEl.textContent = runId ? `Run ${runId}` : 'Run status';
    const progressEl = $('#runTriggerProgressText');
    if (progressEl) progressEl.textContent = `${completed} / ${expected || '—'} ${errored ? 'successful calls' : 'calls'}${errored ? ` · ${errored} errored` : ''}`;
    const costBadge = $('#runTriggerCostBadge');
    if (costBadge) {
      const cv = costValue(payload);
      if (isNumber(cv)) {
        costBadge.textContent = `$${cv.toFixed(4)} ${isNumber(payload.recorded_cost_usd) ? 'recorded' : 'spent'}`;
        costBadge.hidden = false;
      } else {
        costBadge.hidden = true;
      }
    }
    const bar = $('#runTriggerProgressBar');
    if (bar) bar.style.width = `${width.toFixed(1)}%`;
    renderStatusSummary(payload, completed, expected, errored);
    renderModelSpeed(payload);
    updateRunErrors(payload).catch(() => {});
    const raw = $('#runTriggerRawJson');
    if (raw) raw.textContent = JSON.stringify(payload, null, 2);
    const log = $('#runTriggerLogTail');
    if (log) log.textContent = Array.isArray(payload.log_tail) ? payload.log_tail.slice(-8).join('\n') : '';
    const lifecycle = runStateLabel(payload);
    const running = lifecycle === 'running';
    if (!running) {
      state.canceling = false;
      state.cancelError = '';
    }
    renderRunStatusControls(payload, lifecycle, running);
    const score = $('#scoreRunNow');
    if (score) score.hidden = running || payload.scoring_done === true;
    state.finished = !running;
    if (running) {
      startElapsedTicker();
    } else {
      stopElapsedTicker();
      updateElapsed();
    }
    const runNoun = state.kind === 'cascade' ? 'Cascade' : 'Run';
    status(running ? `${runNoun} ${runId} is running…` : `${runNoun} ${runId} ${lifecycleTitle(lifecycle, payload).toLowerCase()}${payload.scoring_done ? ' and is already scored.' : '.'}`, ['aborted', 'stale', 'failed'].includes(lifecycle));
    if (!running) {
      stopPolling();
      rushApiLoadCatalog().catch(() => {});
    }
  }

  async function pollStatus() {
    if (!state.runId) return;
    try {
      const payload = await rushApiGetJson(`/api/runs/${encodeURIComponent(state.runId)}/status`);
      renderStatus(payload);
      if (payload.running === true) schedulePoll();
      else refreshModelSpeedEstimates();  // run finished -> update measured seconds/image
    } catch (error) {
      status(`Status check failed: ${error.message}`, true);
      schedulePoll();
    }
  }

  async function startRun() {
    try {
      const payload = addLaunchPin(buildStartPayload());
      status('Starting labeling run…');
      const btn = $('#startCascadeRun');
      if (btn) btn.disabled = true;
      const response = await rushApiPostJson('/api/runs/start', payload);
      state.runId = response.run_id || response.job_id || '';
      state.runModels = payload.models || [];
      state.kind = 'run';
      state.pollStartedAt = Date.now();
      state.finished = false;
      if (!state.runId) throw new Error('API did not return a run_id.');
      status(`Started ${state.runId}; polling status…`);
      await pollStatus();
    } catch (error) {
      status(`Could not start run: ${error.message}`, true);
    } finally {
      const btn = $('#startCascadeRun');
      if (btn) btn.disabled = false;
    }
  }

  // Tier-2 judge choices for the run button. "None" runs the cheap panel
  // only; the model options are reasoning-capable steps up from the cheap
  // default panel (the first three are the planned next escalation tiers).
  const CASCADE_ESCALATE_OPTIONS = [
    ['', 'None (panel only)'],
    ...[...panels.frontier, 'openai/gpt-6.1-terra-low', 'openai/gpt-6.2-sol-medium',
      'google/gemini-4-neon-medium'].map(id => [id, displayName(id)]),
    ['openai/gpt-5.5-low', 'openai/gpt-5.5-low'],
    ['google/gemini-3.6-flash', 'google/gemini-3.6-flash'],
    ['anthropic/claude-sonnet-5-5-medium', 'anthropic/claude-sonnet-5-5-medium'],
    ['anthropic/claude-opus-5-5-medium', 'anthropic/claude-opus-5-5-medium'],
    ['anthropic/claude-sonnet-5-low', 'anthropic/claude-sonnet-5-low'],
    ['anthropic/claude-sonnet-5-medium', 'anthropic/claude-sonnet-5-medium'],
    ['anthropic/claude-haiku-4-5-medium', 'anthropic/claude-haiku-4-5-medium'],
    ['openai/gpt-5.5-medium', 'openai/gpt-5.5-medium'],
    ['google/gemini-3.1-pro-preview', 'google/gemini-3.1-pro-preview'],
    ['anthropic/claude-opus-4-7', 'anthropic/claude-opus-4-7'],
    ['local/qwen3.8-27b', 'local/qwen3.8-27b'],
    ['local/qwen4-35b-a3b', 'local/qwen4-35b-a3b (two GPUs)'],
    ['local/inkling-2-mini', 'local/inkling-2-mini (local GPU)'],
    ['local/qwen3.6-35b-a3b', 'local/qwen3.6-35b-a3b (local GPU)']
  ];

  function populateCascadeEscalate() {
    const select = $('#cascadeEscalateModel');
    if (!select) return;
    select.innerHTML = CASCADE_ESCALATE_OPTIONS
      .map(([value, label]) => `<option value="${attr(value)}">${esc(label)}</option>`)
      .join('');
  }

  function selectedEscalateModel() {
    return ($('#cascadeEscalateModel')?.value || '').trim();
  }

  // One button, two paths: escalate model chosen -> two-tier cascade;
  // "None" (or explicit sample IDs, a plain-run feature) -> plain panel run.
  async function startRunOrCascade() {
    const sampleIds = ($('#runTriggerSampleIds')?.value || '').trim();
    if (!selectedEscalateModel() || sampleIds) return startRun();
    return startCascade();
  }

  async function startCascade() {
    try {
      const payload = addLaunchPin(buildStartPayload());
      // Cascade takes a split+limit slice; explicit sample IDs stay a
      // plain-run feature.
      payload.sample_ids = null;
      if (payload.limit == null) payload.limit = currentK();
      const escalateModel = selectedEscalateModel();
      payload.escalate_models = [escalateModel];
      status('Starting escalation cascade (tier 1 cheap panel → tier 2 judge)…');
      $('#startCascadeRun').disabled = true;
      const response = await rushApiPostJson('/api/runs/start-cascade', payload);
      state.runId = response.run_id || response.job_id || '';
      state.runModels = payload.models || [];
      state.kind = 'cascade';
      state.pollStartedAt = Date.now();
      state.finished = false;
      if (!state.runId) throw new Error('API did not return a run_id.');
      status(`Cascade ${state.runId} running — tier 1 cheap panel first…`);
      await pollStatus();
    } catch (error) {
      status(`Could not start cascade: ${error.message}`, true);
    } finally {
      $('#startCascadeRun').disabled = false;
    }
  }

  async function scoreRun() {
    if (!state.runId) return;
    try {
      status(`Scoring ${state.runId}…`);
      $('#scoreRunNow').disabled = true;
      const payload = await rushApiPostJson(`/api/runs/${encodeURIComponent(state.runId)}/score`, {});
      status(`Scored ${payload.run_id || state.runId}.`);
      await pollStatus();
      await rushApiLoadCatalog();
    } catch (error) {
      status(`Score failed: ${error.message}`, true);
    } finally {
      $('#scoreRunNow').disabled = false;
    }
  }

  function currentK() {
    const raw = Number.parseInt(($('#runTriggerBatchSize')?.value || '').trim(), 10);
    return Number.isInteger(raw) && raw > 0 ? raw : 20;
  }

  function refreshRunButtonLabel() {
    const btn = $('#startCascadeRun');
    if (!btn) return;
    const ids = ($('#runTriggerSampleIds')?.value || '').trim();
    if (ids) {
      btn.textContent = 'Run panel · sample IDs';
    } else {
      btn.textContent = selectedEscalateModel()
        ? `Run cascade · k=${currentK()}`
        : `Run panel · k=${currentK()}`;
    }
  }

  function bind() {
    $('#startCascadeRun')?.addEventListener('click', startRunOrCascade);
    $('#scoreRunNow')?.addEventListener('click', scoreRun);
    $('#runTriggerBatchSize')?.addEventListener('input', refreshRunButtonLabel);
    $('#runTriggerSampleIds')?.addEventListener('input', refreshRunButtonLabel);
    $('#cascadeEscalateModel')?.addEventListener('change', refreshRunButtonLabel);
    $('#runTriggerModels')?.addEventListener('change', event => {
      const input = event.target;
      if (!(input instanceof HTMLInputElement)) return;
      if (input.classList.contains('compressed-policy-input')) {
        const model = input.dataset.compressedPolicyModel || '';
        compressedPolicyOverrides[model] = input.checked === true;
        writeCompressedPolicyOverrides();
        const stateEl = input.closest('.local-reasoning-switch')?.querySelector('.local-reasoning-state');
        if (stateEl) stateEl.textContent = input.checked ? 'On' : 'Off';
        return;
      }
    });
    $('#runTriggerModels')?.addEventListener('change', event => {
      const select = event.target;
      if (!(select instanceof HTMLSelectElement) || !select.classList.contains('local-reasoning-select')) return;
      const model = select.dataset.localReasoningModel || '';
      if (!isLocalModel(model)) return;
      localReasoningOverrides[model] = select.value;
      writeLocalReasoningOverrides();
      syncLocalReasoningControls();
    });
  }

  async function initRunTrigger(api) {
    const section = $('#label');
    const hint = $('#apiUnavailableHint');
    if (!api.available) {
      if (section) section.hidden = true;
      if (hint) hint.hidden = false;
      return;
    }
    if (section) section.hidden = false;
    if (hint) hint.hidden = true;
    populateModels();
    populateCascadeEscalate();
    bind();
    refreshRunButtonLabel();
    await rushApiLoadCatalog();
    populatePolicies();
    status('Connected. Ready to run.');
    resumeActiveRun();
    refreshModelSpeedEstimates();  // fill in measured seconds/image (async, best-effort)
  }

  // On (re)load, re-attach to an already-running run so a browser refresh does
  // not abandon the live view (the job keeps running server-side regardless).
  async function resumeActiveRun() {
    if (state.runId) return;
    try {
      const data = await rushApiGetJson('/api/runs');
      const runs = (data && data.runs) || [];
      const active = runs.find(r => r && r.running === true && r.run_id);
      if (!active) return;
      state.runId = active.run_id;
      state.runModels = Array.isArray(active.models) ? active.models : [];
      state.pollStartedAt = Date.now();
      state.finished = false;
      status(`Resumed watching in-flight run ${state.runId}\u2026`);
      await pollStatus();
    } catch (error) {
      /* non-fatal: no active run or API hiccup */
    }
  }

  // Display only. experiment.js writes one line of text into #panelEstimate, for example
  // "3 selected · $16.575 per 1,000 items". Show the same words as a large readout beside it.
  // #panelEstimate stays in the page as the live region that screen readers announce.
  function mirrorPanelEstimate() {
    const source = document.getElementById('panelEstimate');
    const host = source?.parentElement;
    if (!source || !host || !('MutationObserver' in window)) return;
    const readout = document.createElement('div');
    readout.className = 'panel-readout';
    readout.setAttribute('aria-hidden', 'true');
    source.insertAdjacentElement('afterend', readout);
    const paint = () => {
      const text = source.textContent.trim();
      host.classList.toggle('is-mirrored', text !== '');
      if (!text) {
        readout.replaceChildren();
        return;
      }
      const [count, ...rest] = text.split(' · ');
      const detail = rest.join(' · ');
      const priced = detail.match(/^(\$[\d,.]+)\s+(.+)$/);
      readout.dataset.state = priced ? 'priced' : 'open';
      readout.innerHTML = priced
        ? `<strong>${esc(priced[1])}</strong><span>${esc(priced[2])}</span><em>${esc(count)}</em>`
        : `<strong>${esc(detail || text)}</strong>${detail ? `<em>${esc(count)}</em>` : ''}`;
    };
    new MutationObserver(paint).observe(source, { childList: true, characterData: true, subtree: true });
    paint();
  }

  mirrorPanelEstimate();
  rushApiOnReady(initRunTrigger);
  window.addEventListener('rush-api-catalog', populatePolicies);
})();
