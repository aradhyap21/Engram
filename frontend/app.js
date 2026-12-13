/* ==========================================================================
   Engram — frontend
   Plain JavaScript, no build step. Talks to the FastAPI backend over HTTP.
   ========================================================================== */
'use strict';

/* ---------- Config ---------- */

const STORAGE_KEY = 'engram.apiBase';
const DEFAULT_API = 'http://localhost:8000';
const HEALTH_INTERVAL_MS = 15000;

function defaultApiBase() {
  // When the page is served by the API itself, talk to the same origin.
  if (location.protocol.startsWith('http') && location.port === '8000') return location.origin;
  return DEFAULT_API;
}

let apiBase = (localStorage.getItem(STORAGE_KEY) || defaultApiBase()).replace(/\/+$/, '');

/* ---------- Helpers ---------- */

const $ = (sel, root = document) => root.querySelector(sel);

function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function plural(n, word) {
  return `${n} ${word}${n === 1 ? '' : 's'}`;
}

function formatNumber(n) {
  return Number(n || 0).toLocaleString();
}

class ApiError extends Error {
  constructor(message, { network = false, status = 0 } = {}) {
    super(message);
    this.network = network;
    this.status = status;
  }
}

async function api(path, { method = 'GET', body } = {}) {
  let res;
  try {
    res = await fetch(apiBase + path, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new ApiError(`Can't reach the API at ${apiBase}.`, { network: true });
  }

  let data = null;
  try { data = await res.json(); } catch { /* non-JSON body */ }

  if (!res.ok || (data && data.error)) {
    let message = data?.error || `Request failed with status ${res.status}.`;
    if (Array.isArray(data?.detail)) {
      message = data.detail.map((d) => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join('; ');
    } else if (typeof data?.detail === 'string') {
      message = data.detail;
    }
    throw new ApiError(message, { status: res.status });
  }
  return data;
}

function toast(message, kind = 'info') {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = message;
  $('#toasts').append(el);
  setTimeout(() => el.remove(), 4500);
}

function setBusy(button, busy, label) {
  if (busy) {
    button.dataset.label = button.innerHTML;
    button.innerHTML = `<span class="spinner" aria-hidden="true"></span>${escapeHtml(label)}`;
  } else if (button.dataset.label) {
    button.innerHTML = button.dataset.label;
  }
  button.disabled = busy;
}

function errorCard(err) {
  const hint = err.network
    ? `Make sure the backend is running (<code>uvicorn backend.main:app --port 8000</code>) or change the address in the connection settings.`
    : '';
  return `
    <div class="card error-card" role="alert">
      <h3>${err.network ? 'API unreachable' : 'Something went wrong'}</h3>
      <p>${escapeHtml(err.message)}</p>
      ${hint ? `<p class="muted" style="margin-top:8px">${hint}</p>` : ''}
    </div>`;
}

function skeletonCard(lines = 3) {
  return `<div class="card">${'<div class="skeleton"></div>'.repeat(lines)}</div>`;
}

/* ---------- Tabs ---------- */

const VIEWS = ['store', 'explore', 'rlm'];

function showView(name, { focus = false } = {}) {
  if (!VIEWS.includes(name)) name = 'store';
  for (const v of VIEWS) {
    const active = v === name;
    $(`#tab-${v}`).setAttribute('aria-selected', String(active));
    $(`#tab-${v}`).tabIndex = active ? 0 : -1;
    $(`#view-${v}`).hidden = !active;
  }
  if (location.hash !== `#${name}`) history.replaceState(null, '', `#${name}`);
  if (focus) $(`#tab-${name}`).focus();
}

function initTabs() {
  document.querySelectorAll('.tab').forEach((tab) => {
    tab.addEventListener('click', () => showView(tab.dataset.view));
    tab.addEventListener('keydown', (e) => {
      const i = VIEWS.indexOf(tab.dataset.view);
      if (e.key === 'ArrowRight') showView(VIEWS[(i + 1) % VIEWS.length], { focus: true });
      if (e.key === 'ArrowLeft') showView(VIEWS[(i + VIEWS.length - 1) % VIEWS.length], { focus: true });
    });
  });
  window.addEventListener('hashchange', () => showView(location.hash.slice(1)));
  showView(location.hash.slice(1) || 'store');
}

/* ---------- API status & settings ---------- */

let healthTimer = null;

async function checkHealth() {
  const dot = $('#status-dot');
  const text = $('#status-text');
  dot.dataset.state = 'checking';
  try {
    const res = await fetch(apiBase + '/health', { cache: 'no-store' });
    const ok = res.ok && (await res.json())?.status === 'ok';
    dot.dataset.state = ok ? 'online' : 'offline';
    text.textContent = ok ? 'API online' : 'API error';
  } catch {
    dot.dataset.state = 'offline';
    text.textContent = 'API offline';
  }
  $('#status-btn').title = `API: ${apiBase} — click to change`;
}

function startHealthChecks() {
  clearInterval(healthTimer);
  checkHealth();
  healthTimer = setInterval(checkHealth, HEALTH_INTERVAL_MS);
}

function initSettings() {
  const dialog = $('#settings');
  const input = $('#api-base');
  $('#status-btn').addEventListener('click', () => {
    input.value = apiBase;
    dialog.showModal();
    input.select();
  });
  $('#settings-cancel').addEventListener('click', () => dialog.close());
  $('#settings-form').addEventListener('submit', () => {
    const value = input.value.trim().replace(/\/+$/, '');
    if (!value) return;
    apiBase = value;
    localStorage.setItem(STORAGE_KEY, apiBase);
    startHealthChecks();
    toast(`Connecting to ${apiBase}`);
  });
}

/* ---------- Store ---------- */

const EXAMPLES = [
  'The Industrial Revolution caused urbanization and led to the invention of the steam engine by James Watt.',
  'Marie Curie discovered polonium and radium, which led to advances in cancer radiotherapy.',
  'Sarah Chen moved from Boston to Seattle in March 2024 to join Northwind as a data engineer.',
  'The invention of the printing press by Johannes Gutenberg accelerated the spread of the Reformation.',
];
let exampleIndex = 0;
let storedCount = 0;

function updateCount(textarea, label) {
  label.textContent = `${formatNumber(textarea.value.length)} characters`;
}

function addHistory(text, result) {
  const list = $('#store-history');
  list.querySelector('.empty')?.remove();
  const item = document.createElement('li');
  item.className = 'history-item flash';
  const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  item.innerHTML = `
    <p>${escapeHtml(text)}</p>
    <div class="history-meta">
      <span><strong>${result.nodes_stored ?? 0}</strong> nodes</span>
      <span><strong>${result.edges_stored ?? 0}</strong> edges</span>
      <span style="margin-left:auto">${time}</span>
    </div>`;
  list.prepend(item);
  storedCount += 1;
  $('#history-total').textContent = `${storedCount} ${storedCount === 1 ? 'memory' : 'memories'}`;
}

function initStore() {
  const form = $('#store-form');
  const textarea = $('#store-text');
  const count = $('#store-count');
  const submit = $('#store-submit');

  textarea.addEventListener('input', () => updateCount(textarea, count));
  textarea.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) form.requestSubmit();
  });
  $('#store-sample').addEventListener('click', () => {
    textarea.value = EXAMPLES[exampleIndex++ % EXAMPLES.length];
    updateCount(textarea, count);
    textarea.focus();
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const text = textarea.value.trim();
    if (!text) return;
    setBusy(submit, true, 'Storing…');
    try {
      const result = await api('/memory', { method: 'POST', body: { text } });
      addHistory(text, result);
      toast(`Stored ${plural(result.nodes_stored ?? 0, 'node')} and ${plural(result.edges_stored ?? 0, 'edge')}.`);
      textarea.value = '';
      updateCount(textarea, count);
    } catch (err) {
      toast(err.message, 'error');
    } finally {
      setBusy(submit, false);
    }
  });
}

/* ---------- Explore: graph layout ---------- */

const NODE_H = 44;
const COL_GAP = 110;
const ROW_GAP = 22;
const PAD = 32;

const measureCtx = document.createElement('canvas').getContext('2d');

function textWidth(text, font = '500 13px system-ui, sans-serif') {
  measureCtx.font = font;
  return measureCtx.measureText(text).width;
}

function truncate(text, max = 28) {
  return text.length > max ? text.slice(0, max - 1) + '…' : text;
}

/**
 * Merge every path into one graph and lay it out left-to-right:
 * a node's column is the earliest position it appears at in any path.
 */
function layoutGraph(paths) {
  const nodes = new Map();
  const edges = new Map();

  paths.forEach((p, pi) => {
    (p.path || []).forEach((n, depth) => {
      const existing = nodes.get(n.id);
      if (!existing) {
        nodes.set(n.id, { ...n, depth, paths: new Set([pi]), source: depth === 0 });
      } else {
        existing.depth = Math.min(existing.depth, depth);
        existing.paths.add(pi);
        existing.source ||= depth === 0;
      }
    });
    (p.edges || []).forEach((e, i) => {
      const from = p.path[i]?.id;
      const to = p.path[i + 1]?.id;
      if (!from || !to) return;
      const key = `${from}→${to}`;
      if (!edges.has(key)) edges.set(key, { from, to, label: e.relationship, weight: e.decayed_weight, paths: new Set() });
      edges.get(key).paths.add(pi);
    });
  });

  // Group into columns, measure widths.
  const columns = [];
  for (const n of nodes.values()) {
    n.label = truncate(String(n.content ?? ''));
    n.w = Math.max(96, Math.ceil(textWidth(n.label)) + 28);
    (columns[n.depth] ||= []).push(n);
  }

  let x = PAD;
  let maxRows = 0;
  columns.forEach((col = []) => {
    const colW = Math.max(...col.map((n) => n.w), 0);
    col.forEach((n, row) => {
      n.x = x + (colW - n.w) / 2;
      n.y = PAD + row * (NODE_H + ROW_GAP);
    });
    maxRows = Math.max(maxRows, col.length);
    x += colW + COL_GAP;
  });

  return {
    nodes: [...nodes.values()],
    edges: [...edges.values()],
    width: x - COL_GAP + PAD,
    height: PAD * 2 + maxRows * NODE_H + Math.max(0, maxRows - 1) * ROW_GAP,
  };
}

function edgePath(a, b) {
  const y1 = a.y + NODE_H / 2;
  const y2 = b.y + NODE_H / 2;
  if (b.x > a.x + a.w) {
    const x1 = a.x + a.w;
    const x2 = b.x - 2;
    const dx = (x2 - x1) / 2;
    return { d: `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`, lx: (x1 + x2) / 2, ly: (y1 + y2) / 2 - 6 };
  }
  // Backward or same-column edge: loop underneath.
  const x1 = a.x + a.w / 2;
  const x2 = b.x + b.w / 2;
  const yb = Math.max(a.y, b.y) + NODE_H + 30;
  return { d: `M${x1},${a.y + NODE_H} C${x1},${yb} ${x2},${yb} ${x2},${b.y + NODE_H + 2}`, lx: (x1 + x2) / 2, ly: yb - 4 };
}

function renderGraph(paths) {
  const g = layoutGraph(paths);
  const byId = new Map(g.nodes.map((n) => [n.id, n]));
  const height = g.height + (g.edges.some((e) => byId.get(e.to).x <= byId.get(e.from).x) ? 40 : 0);

  const edgesSvg = g.edges.map((e) => {
    const { d, lx, ly } = edgePath(byId.get(e.from), byId.get(e.to));
    const pathIdx = [...e.paths].join(' ');
    return `
      <g data-paths="${pathIdx}">
        <path class="edge" d="${d}" marker-end="url(#arrow)"/>
        <text class="edge-label" x="${lx}" y="${ly}" text-anchor="middle">${escapeHtml(e.label || 'related')}</text>
      </g>`;
  }).join('');

  const nodesSvg = g.nodes.map((n) => `
    <g class="node${n.source ? ' source' : ''}" data-paths="${[...n.paths].join(' ')}" transform="translate(${n.x},${n.y})">
      <title>${escapeHtml(n.content)}${n.entity_type ? ` (${escapeHtml(n.entity_type)})` : ''}</title>
      <rect width="${n.w}" height="${NODE_H}" rx="9"/>
      <text x="${n.w / 2}" y="${n.entity_type ? 19 : 27}" text-anchor="middle">${escapeHtml(n.label)}</text>
      ${n.entity_type ? `<text class="type" x="${n.w / 2}" y="34" text-anchor="middle">${escapeHtml(n.entity_type)}</text>` : ''}
    </g>`).join('');

  return `
    <svg class="graph" width="${g.width}" height="${height}" viewBox="0 0 ${g.width} ${height}" role="img" aria-label="Graph of ${plural(g.nodes.length, 'memory node')}">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path class="arrow" d="M0,0 L10,5 L0,10 z"/>
        </marker>
      </defs>
      ${edgesSvg}
      ${nodesSvg}
    </svg>`;
}

function renderPathList(paths) {
  const costs = paths.map((p) => Number(p.total_cost) || 0);
  const best = Math.min(...costs);
  return paths.map((p, i) => {
    const chain = (p.path || []).map((n, j) => {
      const rel = j > 0 ? `<span class="rel">${escapeHtml(p.edges?.[j - 1]?.relationship || 'related')}</span>` : '';
      return `${rel}<span class="chip" title="${escapeHtml(n.entity_type || '')}">${escapeHtml(n.content)}</span>`;
    }).join('');
    const cost = costs[i];
    const score = cost > 0 ? Math.max(4, Math.round((best / cost) * 100)) : 100;
    return `
      <li class="path" data-path="${i}" tabindex="0">
        <span class="path-rank">${i + 1}</span>
        <div class="chain">${chain}</div>
        <div class="strength" title="Total path cost ${cost.toFixed(4)} (lower is closer)">
          <div class="strength-bar"><span style="width:${score}%"></span></div>
          <div class="strength-label"><span>cost</span><span>${cost.toFixed(3)}</span></div>
        </div>
      </li>`;
  }).join('');
}

function highlightPath(container, index) {
  container.querySelectorAll('.path').forEach((el) => el.classList.toggle('active', el.dataset.path === String(index)));
  container.querySelectorAll('[data-paths]').forEach((el) => {
    const on = index !== null && el.dataset.paths.split(' ').includes(String(index));
    if (el.classList.contains('node')) el.classList.toggle('hl', on);
    const edge = el.querySelector('.edge');
    if (edge) edge.classList.toggle('hl', on);
  });
}

function renderPaths(query, paths) {
  if (!paths.length) {
    return `
      <div class="placeholder card">
        <p><strong>No connected memories found for “${escapeHtml(query)}”.</strong></p>
        <p class="small">Try different wording, or store some related text first.</p>
      </div>`;
  }
  const nodeCount = new Set(paths.flatMap((p) => (p.path || []).map((n) => n.id))).size;
  return `
    <section class="card graph-card">
      <header>
        <h2 class="card-title">${plural(paths.length, 'path')} · ${plural(nodeCount, 'node')}</h2>
        <span class="small">Highlighted nodes match your query</span>
      </header>
      <div class="graph-wrap">${renderGraph(paths)}</div>
      <ol class="paths">${renderPathList(paths)}</ol>
    </section>`;
}

function initExplore() {
  const form = $('#explore-form');
  const input = $('#explore-query');
  const results = $('#explore-results');
  const buttons = { retrieve: $('#explore-retrieve'), synthesize: $('#explore-synthesize') };

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const query = input.value.trim();
    if (!query) return;
    const mode = e.submitter?.dataset.mode || 'retrieve';
    const button = buttons[mode];
    const other = buttons[mode === 'retrieve' ? 'synthesize' : 'retrieve'];

    setBusy(button, true, mode === 'retrieve' ? 'Searching…' : 'Thinking…');
    other.disabled = true;
    results.innerHTML = skeletonCard(mode === 'retrieve' ? 5 : 3);

    try {
      const q = encodeURIComponent(query);
      if (mode === 'retrieve') {
        const data = await api(`/memory/retrieve?query=${q}`);
        results.innerHTML = renderPaths(query, data.paths || []);
      } else {
        const data = await api(`/memory/synthesize?query=${q}`);
        results.innerHTML = `
          <article class="card insight">
            <div class="insight-label">Insight</div>
            <p class="insight-text">${escapeHtml(data.insight || 'No insight returned.')}</p>
            <p class="insight-meta">Based on ${plural(data.paths_used ?? 0, 'memory path')} for “${escapeHtml(query)}”.</p>
          </article>`;
      }
    } catch (err) {
      results.innerHTML = errorCard(err);
    } finally {
      setBusy(button, false);
      other.disabled = false;
    }
  });

  // Hovering or focusing a path highlights it in the graph.
  const onEnter = (e) => {
    const row = e.target.closest?.('.path');
    if (row) highlightPath(results, row.dataset.path);
  };
  const onLeave = (e) => {
    const row = e.target.closest?.('.path');
    if (row && !row.contains(e.relatedTarget)) highlightPath(results, null);
  };
  results.addEventListener('mouseover', onEnter);
  results.addEventListener('focusin', onEnter);
  results.addEventListener('mouseout', onLeave);
  results.addEventListener('focusout', onLeave);
}

/* ---------- RLM ---------- */

function readCap(id, parse = parseInt) {
  const raw = $(id).value.trim();
  if (!raw) return undefined;
  const n = parse(raw, 10);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}

function renderRlmResult(data) {
  const s = data.stats || {};
  return `
    <article class="card insight">
      <div class="insight-label">Answer</div>
      <p class="insight-text">${escapeHtml(data.answer || 'No answer returned.')}</p>
    </article>
    ${s.capped ? '<div class="notice">A safety limit was reached before the model finished, so this answer may be incomplete. Raise the limits and try again.</div>' : ''}
    <div class="stats">
      <div class="stat"><div class="stat-value">${formatNumber(s.subcalls_made)}</div><div class="stat-label">LLM sub-calls</div></div>
      <div class="stat"><div class="stat-value">${formatNumber(s.recursion_depth_reached)}</div><div class="stat-label">Recursion depth</div></div>
      <div class="stat"><div class="stat-value">${formatNumber(s.tokens_used)}</div><div class="stat-label">Tokens (est.)</div></div>
      <div class="stat"><div class="stat-value">${Number(s.elapsed_seconds || 0).toFixed(1)}s</div><div class="stat-label">Elapsed</div></div>
    </div>`;
}

function initRlm() {
  const form = $('#rlm-form');
  const context = $('#rlm-context');
  const count = $('#rlm-count');
  const submit = $('#rlm-submit');
  const result = $('#rlm-result');

  context.addEventListener('input', () => updateCount(context, count));

  $('#rlm-file').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    context.value = await file.text();
    updateCount(context, count);
    toast(`Loaded ${file.name}`);
    e.target.value = '';
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const query = $('#rlm-query').value.trim();
    if (!query) return;
    if (!context.value.trim()) {
      toast('Add some context for the model to read.', 'error');
      context.focus();
      return;
    }

    const body = {
      context: context.value,
      query,
      max_recursion_depth: readCap('#cap-depth'),
      max_total_llm_subcalls: readCap('#cap-subcalls'),
      max_wall_clock_seconds: readCap('#cap-seconds', parseFloat),
      max_total_tokens: readCap('#cap-tokens'),
    };

    setBusy(submit, true, 'Running…');
    result.innerHTML = skeletonCard(4);
    try {
      const data = await api('/rlm/query', { method: 'POST', body });
      result.innerHTML = renderRlmResult(data);
    } catch (err) {
      result.innerHTML = errorCard(err);
    } finally {
      setBusy(submit, false);
    }
  });
}

/* ---------- Boot ---------- */

initTabs();
initSettings();
initStore();
initExplore();
initRlm();
startHealthChecks();
