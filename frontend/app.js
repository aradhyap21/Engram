/* ==========================================================================
   Engram — graph workspace
   Plain JavaScript. Talks to the FastAPI backend; draws the graph with
   Cytoscape.js (vendor/cytoscape). No build step.
   ========================================================================== */
'use strict';

/* ───────────────────────── Config & helpers ───────────────────────── */

const STORAGE_KEY = 'engram.apiBase';
const KEY_STORAGE_KEY = 'engram.apiKey';
const HEALTH_INTERVAL_MS = 15000;
const DAY_MS = 86400000;

// Served by the API itself (the default), the UI talks to its own origin.
let apiBase = (localStorage.getItem(STORAGE_KEY) ||
  (location.protocol.startsWith('http') ? location.origin : 'http://localhost:8000')
).replace(/\/+$/, '');
let apiKey = localStorage.getItem(KEY_STORAGE_KEY) || '';
const WS_STORAGE_KEY = 'engram.workspace';
let workspace = localStorage.getItem(WS_STORAGE_KEY) || '';
let accessToken = '';   // Supabase sign-in session, when the server uses it
let supa = null;        // supabase-js client
let me = null;          // GET /me: role and workspace
const ROLE_RANK = { viewer: 0, editor: 1, admin: 2, owner: 3 };
const can = (role) => me && ROLE_RANK[me.role] >= ROLE_RANK[role];

const $ = (sel) => document.querySelector(sel);

function esc(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}
const plural = (n, one, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

class ApiError extends Error {
  constructor(message, network = false, status = 0) { super(message); this.network = network; this.status = status; }
}

function authHeaders(extra = {}) {
  const h = { ...extra };
  if (accessToken) h.Authorization = `Bearer ${accessToken}`;
  else if (apiKey) h['X-API-Key'] = apiKey;
  if (workspace) h['X-Workspace'] = workspace;
  return h;
}

async function api(path, { method = 'GET', json, form } = {}) {
  let res;
  try {
    res = await fetch(apiBase + path, {
      method,
      headers: authHeaders(json ? { 'Content-Type': 'application/json' } : {}),
      body: json ? JSON.stringify(json) : form,
    });
  } catch {
    throw new ApiError(`Can't reach the API at ${apiBase}.`, true);
  }
  let data = null;
  try { data = await res.json(); } catch { /* empty or non-JSON body */ }
  if (!res.ok || data?.error) {
    let msg = data?.error || `Request failed (${res.status}).`;
    if (Array.isArray(data?.detail)) msg = data.detail.map((d) => d.msg).join('; ');
    else if (typeof data?.detail === 'string') msg = data.detail;
    if (res.status === 401) {
      if (supa) {
        msg = 'Please sign in.';
        setTimeout(openSignIn, 300);
      } else {
        msg = 'This server needs an API key. Add it in the connection settings.';
        setTimeout(() => $('#api-pill').click(), 300);
      }
    }
    throw new ApiError(msg, false, res.status);
  }
  return data;
}

function toast(message, kind = '') {
  const t = document.createElement('div');
  t.className = `toast ${kind}`;
  t.textContent = message;
  $('#toasts').append(t);
  setTimeout(() => t.remove(), 4500);
}

function busy(btn, on, label = 'Working…') {
  if (on) {
    btn.dataset.html = btn.innerHTML;
    btn.innerHTML = `<span class="spinner" aria-hidden="true"></span>${esc(label)}`;
  } else if (btn.dataset.html) {
    btn.innerHTML = btn.dataset.html;
  }
  btn.disabled = on;
}

function errorHtml(err) {
  return `<div class="error-card" role="alert"><strong>${err.network ? 'API unreachable' : 'Something went wrong'}</strong>${esc(err.message)}</div>`;
}

/* ───────────────────────── API status & settings ───────────────────────── */

let online = false;

async function checkHealth() {
  const dot = $('#api-dot');
  try {
    const res = await fetch(`${apiBase}/health`, { cache: 'no-store' });
    online = res.ok && (await res.json())?.status === 'ok';
  } catch {
    online = false;
  }
  dot.dataset.state = online ? 'online' : 'offline';
  $('#api-text').textContent = online ? 'API online' : 'API offline';
  $('#api-host').textContent = `· ${apiBase.replace(/^https?:\/\//, '')}`;
  return online;
}

function initSettings() {
  const dialog = $('#settings');
  const input = $('#api-base');
  const keyInput = $('#api-key');
  $('#api-pill').addEventListener('click', () => {
    if (dialog.open) return;
    input.value = apiBase;
    keyInput.value = apiKey;
    dialog.showModal();
  });
  $('#settings-cancel').addEventListener('click', () => dialog.close());
  $('#settings-form').addEventListener('submit', async () => {
    apiBase = input.value.trim().replace(/\/+$/, '');
    apiKey = keyInput.value.trim();
    localStorage.setItem(STORAGE_KEY, apiBase);
    if (apiKey) localStorage.setItem(KEY_STORAGE_KEY, apiKey); else localStorage.removeItem(KEY_STORAGE_KEY);
    toast(`Connecting to ${apiBase}…`);
    if (await checkHealth()) { await loadAccount(); await loadGraph(); loadReview(); }
    else showOverlay('offline');
  });
  setInterval(checkHealth, HEALTH_INTERVAL_MS);
}

/* ───────────────────────── Tool tabs ───────────────────────── */

const TOOLS = ['store', 'ask', 'deep', 'review', 'sources', 'admin'];
const visibleTools = () => TOOLS.filter((t) => !$(`#tab-${t}`).hidden);
let activeTool = 'store';

function showTool(name) {
  const prev = activeTool;
  activeTool = name;
  for (const t of TOOLS) {
    const on = t === name;
    $(`#tab-${t}`).setAttribute('aria-selected', String(on));
    $(`#tab-${t}`).tabIndex = on ? 0 : -1;
    $(`#panel-${t}`).hidden = !on;
  }
  if (prev !== name) {
    moveTabBlob(name, true);
    // The new panel slides in from the side the indicator travelled towards.
    const panel = $(`#panel-${name}`);
    panel.style.setProperty('--enter-dir', TOOLS.indexOf(name) > TOOLS.indexOf(prev) ? '1' : '-1');
    panel.classList.remove('panel-enter');
    void panel.offsetWidth; // restart the animation on quick repeat switches
    panel.classList.add('panel-enter');
  }
  if (name === 'review') loadReview();
  if (name === 'sources') loadSources();
  if (name === 'admin') loadAdmin();
  if (name !== 'ask') clearHighlight();
}

/* Morphing tab indicator: one shape behind the tabs that, on a switch,
   stretches to span the old and the new tab (with a slight squash), then
   contracts onto the new one. Longer jumps take a little longer. */

const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
let tabBlobAnim = null;

function tabBox(name) {
  const bar = $('.tool-tabs');
  const b = bar.getBoundingClientRect();
  const r = $(`#tab-${name}`).getBoundingClientRect();
  // Offsets are relative to the bar's padding box (the blob's containing block).
  return { x: r.left - b.left - bar.clientLeft, y: r.top - b.top - bar.clientTop, w: r.width, h: r.height };
}

function blobFrame({ x, y, w, h }) {
  return { transform: `translate(${x}px, ${y}px)`, width: `${w}px`, height: `${h}px` };
}

function moveTabBlob(name, animate) {
  const bar = $('.tool-tabs');
  const blob = $('#tab-blob');
  if (!blob) return;
  bar.dataset.active = name;
  const to = tabBox(name);
  if (!to.w) return; // not laid out yet (e.g. behind the loader); the ResizeObserver retries

  // Start from wherever the blob is right now, even mid-morph.
  const cs = getComputedStyle(blob);
  const m = new DOMMatrixReadOnly(cs.transform === 'none' ? undefined : cs.transform);
  const from = { x: m.m41, y: m.m42, w: parseFloat(cs.width) || 0, h: parseFloat(cs.height) || 0 };

  if (tabBlobAnim) { tabBlobAnim.cancel(); tabBlobAnim = null; }
  Object.assign(blob.style, blobFrame(to));
  if (!animate || reducedMotion.matches || !from.w || !blob.animate) return;

  const left = Math.min(from.x, to.x);
  const right = Math.max(from.x + from.w, to.x + to.w);
  const squash = 3;
  const span = { x: left, y: to.y + squash / 2, w: right - left, h: to.h - squash };
  const hops = Math.max(1, Math.round(Math.abs(to.x - from.x) / Math.max(to.w, 1)));
  tabBlobAnim = blob.animate([
    { ...blobFrame(from), offset: 0, easing: 'cubic-bezier(.45, 0, .2, 1)' },
    { ...blobFrame(span), offset: 0.45, easing: 'cubic-bezier(.2, .9, .25, 1.12)' },
    { ...blobFrame(to), offset: 1 },
  ], { duration: Math.min(260 + hops * 70, 470) });
  tabBlobAnim.onfinish = () => { tabBlobAnim = null; };
}

function initTabs() {
  const bar = $('.tool-tabs');
  const blob = document.createElement('span');
  blob.className = 'tab-blob';
  blob.id = 'tab-blob';
  blob.setAttribute('aria-hidden', 'true');
  bar.prepend(blob);
  bar.classList.add('morph');
  moveTabBlob(activeTool, false);
  // Re-seat the indicator whenever the bar's size changes (resize, layout switch, fonts).
  new ResizeObserver(() => moveTabBlob(activeTool, false)).observe(bar);

  document.querySelectorAll('.tool-tab').forEach((tab) => {
    tab.addEventListener('click', () => showTool(tab.dataset.tool));
    tab.addEventListener('keydown', (e) => {
      const tools = visibleTools();
      const i = tools.indexOf(tab.dataset.tool);
      let t = null;
      if (e.key === 'ArrowRight') t = tools[(i + 1) % tools.length];
      else if (e.key === 'ArrowLeft') t = tools[(i - 1 + tools.length) % tools.length];
      else if (e.key === 'Home') t = tools[0];
      else if (e.key === 'End') t = tools[tools.length - 1];
      if (t) {
        e.preventDefault();
        showTool(t);
        $(`#tab-${t}`).focus();
      }
    });
  });
  $('#stat-review-btn').addEventListener('click', () => showTool('review'));
}

/* ───────────────────────── Graph ───────────────────────── */

// Entity types from backend/normalize.py (plus older stored values).
const TYPE_COLORS = {
  person: '#93c5fd', organization: '#fcd34d', place: '#5eead4', event: '#22d3ee',
  concept: '#a78bfa', technology: '#f0abfc', product: '#fdba74', work: '#bef264',
  other: '#94a3b8', invention: '#f0abfc', entity: '#a78bfa',
};
const FALLBACK_COLORS = ['#5eead4', '#fda4af', '#c4b5fd', '#7dd3fc', '#fde68a', '#bef264'];
const typeColor = (type) => {
  const t = (type || 'entity').toLowerCase();
  if (TYPE_COLORS[t]) return TYPE_COLORS[t];
  let h = 0;
  for (const ch of t) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return FALLBACK_COLORS[h % FALLBACK_COLORS.length];
};

const graphState = { nodes: new Map(), edges: [], hiddenTypes: new Set(), selected: null, highlighted: false };
let cy = null;

function initCy() {
  cy = cytoscape({
    container: $('#cy'),
    minZoom: 0.1,
    maxZoom: 4,
    boxSelectionEnabled: false,
    style: [
      { selector: 'node', style: {
        'background-color': 'data(color)', 'background-opacity': 'data(alpha)',
        width: 'data(size)', height: 'data(size)',
        'underlay-color': 'data(color)', 'underlay-opacity': 'data(glow)', 'underlay-padding': 'data(glowPad)', 'underlay-shape': 'ellipse',
        label: 'data(label)', color: '#c7d2e3', 'font-family': 'Inter, sans-serif', 'font-size': 11,
        'text-valign': 'bottom', 'text-margin-y': 5, 'text-max-width': 140, 'text-wrap': 'ellipsis',
        'text-background-color': '#070b14', 'text-background-opacity': 0.75, 'text-background-padding': 2, 'text-background-shape': 'roundrectangle',
        'min-zoomed-font-size': 7,
      } },
      { selector: 'edge', style: {
        width: 1.3, 'line-color': '#a78bfa', 'line-opacity': 'data(alpha)', 'curve-style': 'bezier',
        'target-arrow-shape': 'triangle', 'target-arrow-color': '#a78bfa', 'arrow-scale': 0.7,
        label: 'data(label)', 'font-family': 'JetBrains Mono, monospace', 'font-size': 9, color: '#a9b6cc',
        'text-rotation': 'autorotate', 'text-background-color': '#070b14', 'text-background-opacity': 0.8, 'text-background-padding': 1,
        'min-zoomed-font-size': 9,
      } },
      { selector: 'edge.invalid', style: { 'line-style': 'dashed', 'line-color': '#f87171', 'target-arrow-color': '#f87171', 'line-opacity': 0.8, color: '#f87171' } },
      { selector: '.faded', style: { opacity: 0.12 } },
      { selector: 'node.path', style: { 'background-color': '#22d3ee', 'background-opacity': 1, 'underlay-color': '#22d3ee', 'underlay-opacity': 0.45, color: '#ffffff' } },
      { selector: 'edge.path', style: { 'line-color': '#22d3ee', 'target-arrow-color': '#22d3ee', width: 3, 'line-opacity': 1, color: '#67e8f9', 'z-index': 10, 'min-zoomed-font-size': 4 } },
      { selector: 'node.match', style: { 'border-width': 2, 'border-color': '#22d3ee' } },
      { selector: 'node.sel', style: { 'border-width': 3, 'border-color': '#ffffff', color: '#ffffff', 'font-weight': 600, 'z-index': 20 } },
      { selector: '.hidden', style: { display: 'none' } },
    ],
  });
  cy.on('tap', 'node', (e) => selectNode(e.target.id()));
  cy.on('tap', (e) => { if (e.target === cy) selectNode(null); });
}

const FIT_MAX_ZOOM = 1.15;

/** Fit `eles` in view without zooming in further than FIT_MAX_ZOOM. */
function fitView(eles, padding = 50, duration = 400) {
  if (!eles || !eles.length) return;
  const bb = eles.boundingBox();
  const zoom = clamp(Math.min((cy.width() - 2 * padding) / Math.max(bb.w, 1), (cy.height() - 2 * padding) / Math.max(bb.h, 1)),
    cy.minZoom(), FIT_MAX_ZOOM);
  const pan = { x: cy.width() / 2 - zoom * (bb.x1 + bb.w / 2), y: cy.height() / 2 - zoom * (bb.y1 + bb.h / 2) };
  if (duration) cy.animate({ zoom, pan, duration });
  else cy.viewport({ zoom, pan });
}

function toElements(data) {
  const strengths = data.nodes.map((n) => Number(n.strength) || 1);
  const lo = Math.min(...strengths, 1);
  const hi = Math.max(...strengths, 1);
  const els = [];
  for (const n of data.nodes) {
    const s = hi > lo ? ((Number(n.strength) || 1) - lo) / (hi - lo) : 0.6;
    const k = 0.25 + 0.75 * s;
    els.push({ group: 'nodes', data: {
      id: n.id, label: n.content || '(unnamed)', type: (n.entity_type || 'entity').toLowerCase(), color: typeColor(n.entity_type),
      size: Math.round(16 + 20 * k), alpha: +(0.45 + 0.55 * k).toFixed(2), glow: +(0.12 + 0.38 * k).toFixed(2), glowPad: Math.round(3 + 11 * k),
    } });
  }
  for (const e of data.edges) {
    if (!graphState.nodes.has(e.from_id) || !graphState.nodes.has(e.to_id)) continue;
    els.push({ group: 'edges', classes: e.invalid_at ? 'invalid' : '', data: {
      id: e.id, source: e.from_id, target: e.to_id, label: e.relationship || 'related',
      alpha: +clamp(0.2 + 0.8 * (Number(e.decayed_weight) || 0), 0.2, 1).toFixed(2),
    } });
  }
  return els;
}

function showOverlay(kind, message) {
  const o = $('#graph-overlay');
  if (!kind) { o.hidden = true; o.innerHTML = ''; return; }
  o.hidden = false;
  if (kind === 'empty') {
    o.innerHTML = `<h3>nothing remembered yet</h3><p>Store some text or a document on the left and it will appear here.</p>`;
  } else if (kind === 'offline') {
    o.innerHTML = `<h3>can't reach your memory</h3>
      <p>No API at <code>${esc(apiBase)}</code>. Start it with <code>uvicorn backend.main:app --port 8000</code> and open <code>http://localhost:8000</code>.</p>
      <div class="row"><button class="btn primary" id="ov-retry">Retry</button><button class="btn ghost" id="ov-settings">Change address</button></div>`;
    $('#ov-retry').onclick = async () => { if (await checkHealth()) { await loadGraph(); loadReview(); } else toast('Still offline.', 'error'); };
    $('#ov-settings').onclick = () => $('#api-pill').click();
  } else {
    o.innerHTML = `<h3>something went wrong</h3><p>${esc(message)}</p>`;
  }
}

function updateStats() {
  $('#stat-nodes').textContent = graphState.nodes.size.toLocaleString();
  $('#stat-edges').textContent = graphState.edges.length.toLocaleString();
}

function buildTypeChips() {
  const counts = new Map();
  for (const n of graphState.nodes.values()) {
    const t = (n.entity_type || 'entity').toLowerCase();
    counts.set(t, (counts.get(t) || 0) + 1);
  }
  const box = $('#type-chips');
  box.innerHTML = counts.size < 2 ? '' : [...counts].sort((a, b) => b[1] - a[1]).map(([t, c]) =>
    `<button type="button" class="chip" data-type="${esc(t)}" aria-pressed="${!graphState.hiddenTypes.has(t)}"><i style="background:${typeColor(t)}"></i>${esc(t)} <span class="mono">${c}</span></button>`
  ).join('');
  box.querySelectorAll('.chip').forEach((chip) => chip.addEventListener('click', () => {
    const t = chip.dataset.type;
    graphState.hiddenTypes.has(t) ? graphState.hiddenTypes.delete(t) : graphState.hiddenTypes.add(t);
    chip.setAttribute('aria-pressed', String(!graphState.hiddenTypes.has(t)));
    applyTypeFilter();
  }));
}

function applyTypeFilter() {
  cy.nodes().forEach((n) => n.toggleClass('hidden', graphState.hiddenTypes.has(n.data('type'))));
}

async function loadGraph({ focusIds = [] } = {}) {
  let data;
  try {
    data = await api('/graph');
  } catch (err) {
    if (err.network) showOverlay('offline'); else showOverlay('error', err.message);
    return false;
  }
  const previous = new Map(cy.nodes().map((n) => [n.id(), { ...n.position() }]));
  graphState.nodes = new Map(data.nodes.map((n) => [n.id, n]));
  graphState.edges = data.edges;

  cy.batch(() => {
    cy.elements().remove();
    cy.add(toElements(data));
    cy.nodes().forEach((n) => { if (previous.has(n.id())) n.position(previous.get(n.id())); });
  });
  applyTypeFilter();
  buildTypeChips();
  updateStats();
  showOverlay(data.nodes.length ? null : 'empty');

  if (data.nodes.length) {
    const fresh = previous.size === 0;
    const layout = cy.layout({
      name: 'cose', animate: false, randomize: fresh, fit: false,
      nodeRepulsion: () => 400000, idealEdgeLength: () => 110, nodeOverlap: 40, gravity: 0.3,
      componentSpacing: 120, numIter: 1500,
    });
    layout.one('layoutstop', () => {
      const focus = cy.nodes().filter((n) => focusIds.includes(n.id()));
      if (focus.length) fitView(focus.closedNeighborhood(), 80, 500);
      else if (fresh) fitView(cy.elements(':visible'), 50, 0);
    });
    layout.run();
  }
  if (graphState.selected && !graphState.nodes.has(graphState.selected)) selectNode(null);
  else if (graphState.selected) selectNode(graphState.selected, { center: false });
  return true;
}

function initGraphToolbar() {
  $('#zoom-in').onclick = () => cy.zoom({ level: cy.zoom() * 1.25, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } });
  $('#zoom-out').onclick = () => cy.zoom({ level: cy.zoom() / 1.25, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } });
  $('#zoom-fit').onclick = () => fitView(cy.elements(':visible'), 50, 300);
  $('#graph-refresh').onclick = async () => { if (await loadGraph()) toast('Graph reloaded.'); };

  const search = $('#graph-search');
  search.addEventListener('input', () => {
    const q = search.value.trim().toLowerCase();
    cy.batch(() => {
      cy.elements().removeClass('match faded');
      if (!q) return;
      const hits = cy.nodes().filter((n) => {
        const node = graphState.nodes.get(n.id());
        return [node.content, ...(node.aliases || [])].some((s) => String(s || '').toLowerCase().includes(q));
      });
      hits.addClass('match');
      cy.elements().not(hits.closedNeighborhood()).addClass('faded');
    });
  });
  search.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter') return;
    const first = cy.nodes('.match').first();
    if (first.length) selectNode(first.id());
  });
}

/* ───────────────────────── Path highlighting ───────────────────────── */

function highlightPaths(paths) {
  clearHighlight();
  const nodeIds = new Set();
  const edges = cy.collection();
  for (const p of paths) {
    const ids = (p.path || []).map((n) => n.id);
    ids.forEach((id) => nodeIds.add(id));
    (p.edges || []).forEach((e, i) => {
      const byId = e.id ? cy.getElementById(e.id) : cy.collection();
      if (byId.length) { edges.merge(byId); return; }
      // Older API responses carry no edge ids: match the hop either way round.
      const [a, b] = [ids[i], ids[i + 1]];
      edges.merge(cy.edges().filter((x) =>
        (x.data('source') === a && x.data('target') === b) || (x.data('source') === b && x.data('target') === a)));
    });
  }
  const nodes = cy.nodes().filter((n) => nodeIds.has(n.id()));
  if (!nodes.length) return;
  graphState.highlighted = true;
  cy.batch(() => {
    cy.elements().addClass('faded');
    nodes.union(edges).removeClass('faded').addClass('path');
  });
  fitView(nodes, 90, 450);
}

function clearHighlight() {
  if (!cy || !graphState.highlighted) return;
  graphState.highlighted = false;
  cy.elements().removeClass('path faded');
}

/* ───────────────────────── Node detail ───────────────────────── */

function ageDays(iso) {
  const t = Date.parse(iso || '');
  return Number.isFinite(t) ? Math.max(0, (Date.now() - t) / DAY_MS) : null;
}
const fmtAge = (d) => d == null ? 'unknown' : d < 1 ? `${Math.max(1, Math.round(d * 24))} h` : `${d.toFixed(d < 10 ? 1 : 0)} days`;

function curveSvg(S, points, label) {
  const maxT = clamp(Math.ceil(Math.max(7, ...points.map((p) => p.t * 1.2))), 7, 365);
  const X = (t) => 24 + (t / maxT) * 226;
  const Y = (r) => 92 - r * 80;
  let d = '';
  for (let i = 0; i <= 60; i++) {
    const t = (i / 60) * maxT;
    d += `${i ? 'L' : 'M'}${X(t).toFixed(1)},${Y(Math.exp(-t / S)).toFixed(1)} `;
  }
  const dots = points.map((p) =>
    `<circle cx="${X(p.t).toFixed(1)}" cy="${Y(p.r).toFixed(1)}" r="3.5" fill="${p.invalid ? '#f87171' : '#fbbf24'}"><title>${esc(p.label)}: ${Math.round(p.r * 100)}% after ${esc(fmtAge(p.t))}</title></circle>`
  ).join('');
  return `<svg class="curve" viewBox="0 0 260 108" role="img" aria-label="${esc(label)}">
    <line x1="24" y1="92" x2="252" y2="92" stroke="#1f2b42"/><line x1="24" y1="10" x2="24" y2="92" stroke="#1f2b42"/>
    <text x="4" y="15" fill="#8b9bb4" font-size="8" font-family="JetBrains Mono, monospace">1.0</text>
    <path d="${d}L250,92 L24,92 Z" fill="#22d3ee" fill-opacity=".08"/>
    <path d="${d}" fill="none" stroke="#22d3ee" stroke-width="2"/>${dots}
    <text x="24" y="104" fill="#8b9bb4" font-size="8" font-family="JetBrains Mono, monospace">0d</text>
    <text x="250" y="104" fill="#8b9bb4" font-size="8" font-family="JetBrains Mono, monospace" text-anchor="end">${maxT}d</text>
  </svg>`;
}

function selectNode(id, { center = true } = {}) {
  cy.nodes('.sel').removeClass('sel');
  graphState.selected = id;
  const body = $('#detail-body');
  if (!id || !graphState.nodes.has(id)) {
    graphState.selected = null;
    body.hidden = true;
    $('#detail-empty').hidden = false;
    return;
  }
  const node = graphState.nodes.get(id);
  const cyNode = cy.getElementById(id);
  cyNode.addClass('sel');
  if (center) cy.animate({ center: { eles: cyNode }, duration: 300 });

  const S = Math.max(0.001, Number(node.strength) || 1);
  const name = (nid) => graphState.nodes.get(nid)?.content || 'unknown';
  const out = graphState.edges.filter((e) => e.from_id === id);
  const inc = graphState.edges.filter((e) => e.to_id === id);
  const points = out.map((e) => {
    const t = ageDays(e.created_at) ?? 0;
    return { t, r: Math.exp(-t / S), invalid: !!e.invalid_at, label: `${e.relationship} → ${name(e.to_id)}` };
  });
  const active = points.filter((p) => !p.invalid);
  const retention = active.length ? `${Math.round((active.reduce((a, p) => a + p.r, 0) / active.length) * 100)}%` : '—';
  const color = typeColor(node.entity_type);

  const link = (e, dir) => {
    const other = dir === 'out' ? e.to_id : e.from_id;
    const rel = `<span class="rel${e.invalid_at ? ' invalid' : ''}">${dir === 'in' ? '← ' : ''}${esc(e.relationship || 'related')}${e.invalid_at ? ' ✕' : ''}</span>`;
    const w = e.invalid_at ? 'invalid' : (Number(e.decayed_weight) || 0).toFixed(2);
    return `<li>${rel} <button type="button" data-node="${esc(other)}">${esc(name(other))}</button><span class="w">${w}</span></li>`;
  };

  body.innerHTML = `
    <div>
      <div class="eyebrow" style="margin:0">Node${node.pending_review ? ' · <span style="color:var(--amber)">needs review</span>' : ''}</div>
      <h2 class="detail-title">${esc(node.content)}</h2>
      <span class="type-pill" style="color:${color};border-color:${color}55">${esc(node.entity_type || 'entity')}</span>
    </div>
    <div class="stat-grid three">
      <div class="stat"><b>${S.toFixed(1)}</b><span>strength</span></div>
      <div class="stat"><b>${(node.access_count || 0).toLocaleString()}</b><span>recalls</span></div>
      <div class="stat"><b>${retention}</b><span>link retention</span></div>
    </div>
    <div>
      <div class="row between small muted" style="margin-bottom:8px"><span>Forgetting curve</span><span class="mono">R = e^(−t/S)</span></div>
      ${curveSvg(S, points, `Forgetting curve for ${node.content}`)}
      <p class="small muted" style="margin-top:6px">Dots are this node's outgoing links at their current age. Each recall adds 0.1 to strength, flattening the curve.</p>
    </div>
    ${node.aliases?.length ? `<div><div class="small muted" style="margin-bottom:6px">Aliases</div><div class="aliases">${node.aliases.map((a) => `<span class="alias">${esc(a)}</span>`).join('')}</div></div>` : ''}
    <div>
      <div class="small muted" style="margin-bottom:4px">Connections · ${out.length + inc.length}</div>
      <ul class="links">${out.map((e) => link(e, 'out')).join('')}${inc.map((e) => link(e, 'in')).join('') || ''}</ul>
      ${out.length + inc.length ? '' : '<p class="small muted">No connections yet.</p>'}
    </div>
    <p class="small muted mono">stored ${esc(fmtAge(ageDays(node.created_at)))} ago</p>`;
  body.querySelectorAll('[data-node]').forEach((b) => b.addEventListener('click', () => selectNode(b.dataset.node)));
  $('#detail-empty').hidden = true;
  body.hidden = false;
}

/* ───────────────────────── Store ───────────────────────── */

function addRecent(title, meta) {
  const list = $('#recent');
  list.querySelector('.muted')?.remove();
  const li = document.createElement('li');
  li.className = 'recent-item';
  li.innerHTML = `<p title="${esc(title)}">${esc(title)}</p><div class="meta">${esc(meta)} · just now</div>`;
  list.prepend(li);
}

async function storeText(text, label) {
  const r = await api('/memory', { method: 'POST', json: { text } });
  const skipped = r.relationships_skipped ? ` · ${r.relationships_skipped} skipped` : '';
  addRecent(label || text, `+${r.nodes_stored} nodes · +${r.edges_stored} edges${skipped}`);
  toast(`Stored ${plural(r.nodes_stored, 'node')} and ${plural(r.edges_stored, 'edge')}.`);
  await loadGraph({ focusIds: r.node_ids || [] });
}

/* Uploads are queued on the server and processed by background workers;
   each file gets a row in "Recent" with a live progress bar. */
const SUPPORTED_FILES = /\.(pdf|docx|txt|md|markdown|csv|json|log)$/i;
const watching = new Map(); // job id -> list item

function jobRow(filename) {
  const list = $('#recent');
  list.querySelector('.muted')?.remove();
  const li = document.createElement('li');
  li.className = 'recent-item job';
  li.innerHTML = `<p title="${esc(filename)}">${esc(filename)}</p>
    <div class="progress" aria-hidden="true"><i style="width:0%"></i></div>
    <div class="meta">queued</div>`;
  list.prepend(li);
  return li;
}

function renderJob(li, job) {
  const pct = job.progress_total ? Math.round((100 * job.progress_done) / job.progress_total) : 0;
  li.querySelector('.progress i').style.width = `${job.status === 'succeeded' ? 100 : pct}%`;
  li.dataset.status = job.status;
  const r = job.result || {};
  let meta;
  if (job.status === 'succeeded') {
    meta = `${plural(r.chunks || 0, 'chunk')} · +${r.nodes_created ?? r.nodes_stored ?? 0} new nodes · +${r.edges_stored || 0} edges`
      + (r.chunks_failed ? ` · ${r.chunks_failed} chunks failed` : '');
  } else if (job.status === 'failed') {
    meta = `failed: ${job.error || 'unknown error'}`;
  } else if (job.status === 'running') {
    meta = job.progress_total ? `chunk ${job.progress_done} of ${job.progress_total}` : 'reading…';
  } else {
    meta = job.attempts ? `retrying (attempt ${job.attempts + 1})` : 'queued';
  }
  li.querySelector('.meta').textContent = meta;
}

let pollTimer = null;
async function pollJobs() {
  pollTimer = null;
  let finished = 0;
  await Promise.all([...watching].map(async ([id, li]) => {
    try {
      const job = await api(`/jobs/${id}`);
      renderJob(li, job);
      if (job.status === 'succeeded' || job.status === 'failed') {
        watching.delete(id);
        finished += 1;
        if (job.status === 'succeeded') toast(`${job.filename}: +${job.result?.nodes_created ?? 0} new nodes, +${job.result?.edges_stored || 0} edges.`);
        else toast(`${job.filename} failed: ${job.error}`, 'error');
      }
    } catch { /* keep polling; a transient error */ }
  }));
  if (finished) { await loadGraph(); if (activeTool === 'sources') loadSources(); }
  if (watching.size) pollTimer = setTimeout(pollJobs, 1500);
}

async function storeFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  const bad = files.filter((f) => !SUPPORTED_FILES.test(f.name));
  bad.forEach((f) => toast(`${f.name}: use PDF, Word (.docx), .txt or .md.`, 'error'));
  const ok = files.filter((f) => SUPPORTED_FILES.test(f.name));
  if (!ok.length) return;
  const btn = $('#store-submit');
  busy(btn, true, `Uploading ${plural(ok.length, 'file')}…`);
  try {
    const form = new FormData();
    ok.forEach((f) => form.append('files', f));
    const r = await api('/memory/upload', { method: 'POST', form });
    (r.rejected || []).forEach((x) => toast(`${x.filename}: ${x.error}`, 'error'));
    for (const job of r.jobs || []) watching.set(job.job_id, jobRow(job.filename));
    if (r.jobs?.length) toast(`Queued ${plural(r.jobs.length, 'file')}. They are processed in the background.`);
    if (!pollTimer && watching.size) pollTimer = setTimeout(pollJobs, 800);
  } catch (err) {
    toast(err.message, 'error');
  } finally {
    busy(btn, false);
  }
}

function initStore() {
  const form = $('#store-form');
  const text = $('#store-text');
  const zone = $('#dropzone');
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const value = text.value.trim();
    if (!value) { toast('Type something to store, or drop a file.', 'error'); text.focus(); return; }
    const btn = $('#store-submit');
    busy(btn, true, 'Storing…');
    try {
      await storeText(value);
      text.value = '';
    } catch (err) {
      toast(err.message, 'error');
    } finally {
      busy(btn, false);
    }
  });
  text.addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) form.requestSubmit(); });
  $('#store-file').addEventListener('change', (e) => { storeFiles(e.target.files || []); e.target.value = ''; });
  ['dragenter', 'dragover'].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove('drag'); }));
  zone.addEventListener('drop', (e) => storeFiles(e.dataTransfer?.files || []));
}

/* ───────────────────────── Ask ───────────────────────── */

function pathListHtml(paths) {
  return `<ol class="paths">${paths.map((p, i) => {
    const chain = (p.path || []).map((n, j) => {
      if (!j) return esc(n.content);
      const e = p.edges?.[j - 1] || {};
      const rel = esc(e.relationship || 'related');
      const label = e.direction === 'backward' ? `← ${rel}` : rel;
      const title = e.direction === 'backward' ? ' title="Followed backwards: the link points the other way"' : '';
      return ` <span class="rel"${title}>${label}</span> ${esc(n.content)}`;
    }).join('');
    const score = Number.isFinite(p.score) ? p.score : Math.exp(-(Number(p.total_cost) || 0));
    return `<li class="path-item" data-i="${i}" tabindex="0"><span class="rank">${i + 1}</span><span>${chain}</span><span class="cost" title="Path strength: how well every link in it is remembered">${Math.round(score * 100)}%</span></li>`;
  }).join('')}</ol>`;
}

function bindPathList(box, paths) {
  box.querySelectorAll('.path-item').forEach((li) => {
    const pick = () => {
      const on = !li.classList.contains('active');
      box.querySelectorAll('.path-item').forEach((x) => x.classList.remove('active'));
      if (on) { li.classList.add('active'); highlightPaths([paths[+li.dataset.i]]); }
      else highlightPaths(paths);
    };
    li.addEventListener('click', pick);
    li.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } });
  });
}

function initAsk() {
  const form = $('#ask-form');
  const out = $('#ask-result');
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const q = $('#ask-query').value.trim();
    if (!q) { $('#ask-query').focus(); return; }
    const mode = e.submitter?.dataset.mode || 'retrieve';
    const btn = mode === 'retrieve' ? $('#ask-retrieve') : $('#ask-synth');
    const other = mode === 'retrieve' ? $('#ask-synth') : $('#ask-retrieve');
    busy(btn, true, mode === 'retrieve' ? 'Searching…' : 'Thinking…');
    other.disabled = true;
    clearHighlight();
    try {
      const data = await api(`/memory/${mode === 'retrieve' ? 'retrieve' : 'synthesize'}?query=${encodeURIComponent(q)}`);
      const paths = data.paths || [];
      const insight = mode === 'synthesize'
        ? `<div class="result-card"><div class="eyebrow">Insight</div><p>${esc(data.insight || 'No insight returned.')}</p><div class="meta">from ${plural(data.paths_used ?? paths.length, 'path')}</div></div>`
        : '';
      out.innerHTML = insight + (paths.length
        ? `<div class="row between small muted"><span>${plural(paths.length, 'path')} · click one to isolate it</span><button type="button" class="btn ghost sm" id="ask-clear">Clear</button></div>${pathListHtml(paths)}`
        : (mode === 'retrieve' ? `<p class="small muted">No connected memories found for “${esc(q)}”. Try other wording, or store related text first.</p>` : ''));
      if (paths.length) {
        bindPathList(out, paths);
        highlightPaths(paths);
        $('#ask-clear').onclick = () => { clearHighlight(); out.querySelectorAll('.path-item').forEach((x) => x.classList.remove('active')); };
      }
      // Retrieval strengthens what it touched, so refresh brightness quietly.
      loadGraph().then(() => paths.length && highlightPaths(paths));
    } catch (err) {
      out.innerHTML = errorHtml(err);
    } finally {
      busy(btn, false);
      other.disabled = false;
    }
  });
}

/* ───────────────────────── Deep query (RLM) ───────────────────────── */

function initDeep() {
  const ctx = $('#deep-context');
  const count = () => { $('#deep-count').textContent = `${ctx.value.length.toLocaleString()} characters`; };
  ctx.addEventListener('input', count);
  $('#deep-file').addEventListener('change', async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    ctx.value = await f.text();
    count();
    toast(`Loaded ${f.name}`);
    e.target.value = '';
  });
  const cap = (id, parse = parseInt) => { const v = parse($(id).value, 10); return Number.isFinite(v) && v > 0 ? v : undefined; };

  $('#deep-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const query = $('#deep-query').value.trim();
    if (!ctx.value.trim()) { toast('Add some context for the model to read.', 'error'); ctx.focus(); return; }
    if (!query) { $('#deep-query').focus(); return; }
    const btn = $('#deep-submit');
    const out = $('#deep-result');
    busy(btn, true, 'Running…');
    out.innerHTML = '';
    try {
      const d = await api('/rlm/query', { method: 'POST', json: {
        context: ctx.value, query,
        max_recursion_depth: cap('#cap-depth'), max_total_llm_subcalls: cap('#cap-calls'),
        max_wall_clock_seconds: cap('#cap-secs', parseFloat), max_total_tokens: cap('#cap-tokens'),
      } });
      const s = d.stats || {};
      out.innerHTML = `
        <div class="result-card violet"><div class="eyebrow">Answer</div><p>${esc(d.answer || 'No answer returned.')}</p></div>
        ${s.capped ? '<div class="notice">A limit was reached before the model finished, so this answer may be incomplete.</div>' : ''}
        <div class="stat-grid">
          <div class="stat"><b>${(s.subcalls_made || 0).toLocaleString()}</b><span>sub-calls</span></div>
          <div class="stat"><b>${(s.recursion_depth_reached || 0).toLocaleString()}</b><span>depth</span></div>
          <div class="stat"><b>${(s.tokens_used || 0).toLocaleString()}</b><span>tokens (est.)</span></div>
          <div class="stat"><b>${(Number(s.elapsed_seconds) || 0).toFixed(1)}s</b><span>elapsed</span></div>
        </div>`;
    } catch (err) {
      out.innerHTML = errorHtml(err);
    } finally {
      busy(btn, false);
    }
  });
}

/* ───────────────────────── Review queue ───────────────────────── */

function setReviewCount(n) {
  $('#stat-review').textContent = n == null ? '–' : n.toLocaleString();
  const badge = $('#review-count');
  badge.hidden = !n;
  badge.textContent = n || '';
}

async function loadReview() {
  const list = $('#review-list');
  let items;
  try {
    items = (await api('/review')).items || [];
  } catch (err) {
    if (!$('#panel-review').hidden) list.innerHTML = errorHtml(err);
    return;
  }
  setReviewCount(items.length);
  if (!items.length) {
    list.innerHTML = '<p class="small muted">All clear. Nothing needs review.</p>';
    return;
  }
  list.innerHTML = items.map((it) => `
    <div class="review-card" data-id="${esc(it.id)}">
      <div><div class="name">“${esc(it.content)}”</div>${it.source_mention ? `<div class="src">from: ${esc(it.source_mention)}</div>` : ''}</div>
      ${it.candidates.length ? `<div class="small muted">Closest matches</div>
        ${it.candidates.map((c, i) => `<label class="cand"><input type="radio" name="t-${esc(it.id)}" value="${esc(c.id)}" ${i ? '' : 'checked'}>${esc(c.content)} <span class="muted small">${esc(c.entity_type || '')}</span><span class="sim">${c.similarity.toFixed(2)}</span></label>`).join('')}`
        : '<div class="small muted">No similar entities found.</div>'}
      <div class="row">
        ${it.candidates.length ? '<button type="button" class="btn amber" data-act="merge">Merge</button>' : ''}
        <button type="button" class="btn ghost" data-act="keep">Keep separate</button>
        <button type="button" class="btn danger" data-act="delete">Delete</button>
      </div>
    </div>`).join('');

  list.querySelectorAll('.review-card').forEach((card) => {
    card.querySelectorAll('[data-act]').forEach((btn) => btn.addEventListener('click', async () => {
      const action = btn.dataset.act;
      const id = card.dataset.id;
      const target = card.querySelector('input[type="radio"]:checked')?.value;
      if (action === 'delete' && !confirm('Delete this entity and its connections?')) return;
      busy(btn, true, '…');
      try {
        await api(`/review/${encodeURIComponent(id)}`, { method: 'POST', json: { action, target_id: action === 'merge' ? target : undefined } });
        card.remove();
        toast(action === 'merge' ? 'Merged.' : action === 'keep' ? 'Kept as a separate entity.' : 'Deleted.');
        await loadGraph();
        loadReview();
      } catch (err) {
        toast(err.message, 'error');
        busy(btn, false);
      }
    }));
  });
}

/* ───────────────────────── Sources ───────────────────────── */

const when = (iso) => (iso ? new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }) : '');
const kb = (n) => (n == null ? '' : n > 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);

async function loadSources() {
  const box = $('#sources-list');
  try {
    const rows = await api('/sources');
    if (!rows.length) { box.innerHTML = '<p class="muted small">Nothing stored yet.</p>'; return; }
    box.innerHTML = rows.map((s) => `
      <div class="source-card" data-status="${esc(s.status)}">
        <div class="row between">
          <strong title="${esc(s.filename)}">${esc(s.filename || 'text')}</strong>
          <span class="tag">${esc(s.status)}</span>
        </div>
        <div class="meta mono small">${esc(s.kind)} · ${kb(s.size_bytes)} · ${s.nodes} nodes · ${s.edges} edges</div>
        <div class="meta small muted">${esc(when(s.created_at))} · ${esc(s.created_by || '')}</div>
        ${s.error ? `<div class="small error-text">${esc(s.error)}</div>` : ''}
        ${can('admin') ? `<button type="button" class="btn ghost sm danger" data-forget="${esc(s.id)}">Forget</button>` : ''}
      </div>`).join('');
    box.querySelectorAll('[data-forget]').forEach((b) => b.addEventListener('click', async () => {
      const card = b.closest('.source-card');
      const name = card.querySelector('strong').textContent;
      if (!confirm(`Forget "${name}"? Its facts, and entities nothing else mentions, are deleted.`)) return;
      busy(b, true, 'Forgetting…');
      try {
        const r = await api(`/sources/${b.dataset.forget}`, { method: 'DELETE' });
        toast(`Forgot ${name}: −${r.edges_deleted} edges, −${r.nodes_deleted} nodes.`);
        await Promise.all([loadSources(), loadGraph()]);
      } catch (err) { toast(err.message, 'error'); busy(b, false); }
    }));
  } catch (err) {
    box.innerHTML = errorHtml(err);
  }
}

/* ───────────────────────── Admin ───────────────────────── */

async function loadAdmin() {
  if (!can('admin')) return;
  $('#retention-days').value = me.workspace.retention_days || '';
  const [members, keys, audit] = await Promise.all([
    api('/workspace/members').catch(() => []),
    api('/workspace/api-keys').catch(() => []),
    api('/audit?limit=100').catch(() => []),
  ]);
  $('#member-list').innerHTML = members.length ? members.map((m) => `
    <li><span title="${esc(m.email)}">${esc(m.email || m.user_id)}${m.invited ? ' <em class="muted">invited</em>' : ''}</span>
      <select data-member="${esc(m.user_id)}" aria-label="Role of ${esc(m.email)}">${Object.keys(ROLE_RANK).map((r) =>
        `<option${r === m.role ? ' selected' : ''}>${r}</option>`).join('')}</select>
      <button type="button" class="icon-btn" data-remove="${esc(m.user_id)}" aria-label="Remove ${esc(m.email)}">×</button></li>`).join('')
    : '<li class="muted small">No members yet. With sign-in off, anyone who can reach the server acts as owner.</li>';
  $('#key-list').innerHTML = keys.length ? keys.map((k) => `
    <li${k.revoked_at ? ' class="revoked"' : ''}><span><b>${esc(k.name)}</b> <span class="mono muted">${esc(k.prefix)}…</span></span>
      <span class="tag">${esc(k.role)}</span>
      <span class="muted small">${k.revoked_at ? 'revoked' : k.last_used_at ? `used ${esc(when(k.last_used_at))}` : 'never used'}</span>
      ${k.revoked_at ? '' : `<button type="button" class="icon-btn" data-revoke="${esc(k.id)}" aria-label="Revoke ${esc(k.name)}">×</button>`}</li>`).join('')
    : '<li class="muted small">No API keys.</li>';
  $('#audit-list').innerHTML = audit.map((a) => `
    <li><span class="mono">${esc(a.action)}</span> <span class="muted">${esc(a.details?.filename || a.details?.name || a.details?.email || '')}</span>
      <div class="meta small muted">${esc(a.actor)} · ${esc(when(a.at))}</div></li>`).join('') || '<li class="muted small">Nothing yet.</li>';

  document.querySelectorAll('[data-member]').forEach((sel) => sel.addEventListener('change', async () => {
    try { await api(`/workspace/members/${sel.dataset.member}`, { method: 'PATCH', json: { role: sel.value } }); toast('Role changed.'); }
    catch (err) { toast(err.message, 'error'); }
    loadAdmin();
  }));
  document.querySelectorAll('[data-remove]').forEach((b) => b.addEventListener('click', async () => {
    if (!confirm('Remove this member from the workspace?')) return;
    try { await api(`/workspace/members/${b.dataset.remove}`, { method: 'DELETE' }); } catch (err) { toast(err.message, 'error'); }
    loadAdmin();
  }));
  document.querySelectorAll('[data-revoke]').forEach((b) => b.addEventListener('click', async () => {
    if (!confirm('Revoke this API key? Anything using it stops working.')) return;
    try { await api(`/workspace/api-keys/${b.dataset.revoke}`, { method: 'DELETE' }); } catch (err) { toast(err.message, 'error'); }
    loadAdmin();
  }));
}

function initAdmin() {
  $('#sources-refresh').addEventListener('click', loadSources);
  $('#retention-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const ws = await api('/workspace', { method: 'PATCH', json: { retention_days: Number($('#retention-days').value) || 0 } });
      me.workspace.retention_days = ws.retention_days;
      toast(ws.retention_days ? `Sources older than ${ws.retention_days} days will be forgotten.` : 'Sources are kept forever.');
    } catch (err) { toast(err.message, 'error'); }
  });
  $('#retention-run').addEventListener('click', async () => {
    try {
      const r = await api('/retention/run', { method: 'POST' });
      toast(`Retention: forgot ${plural(r.sources_forgotten, 'source')}.`);
      await loadGraph(); loadAdmin();
    } catch (err) { toast(err.message, 'error'); }
  });
  $('#member-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      await api('/workspace/members', { method: 'POST', json: { email: $('#member-email').value.trim(), role: $('#member-role').value } });
      $('#member-email').value = '';
      toast('Invited. They get access when they sign in with that email.');
      loadAdmin();
    } catch (err) { toast(err.message, 'error'); }
  });
  $('#key-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const k = await api('/workspace/api-keys', { method: 'POST', json: { name: $('#key-name').value.trim(), role: $('#key-role').value } });
      $('#key-name').value = '';
      $('#key-created').innerHTML = `<div class="key-once"><p class="small">Copy this key now; it is not shown again.</p>
        <code class="mono">${esc(k.key)}</code></div>`;
      loadAdmin();
    } catch (err) { toast(err.message, 'error'); }
  });
}

/* ───────────────────────── Account: sign-in & workspaces ───────────────────────── */

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src; s.onload = resolve; s.onerror = () => reject(new Error(`Could not load ${src}`));
    document.head.append(s);
  });
}

async function initAuth() {
  let cfg = { mode: 'open' };
  try { cfg = await (await fetch(`${apiBase}/auth/config`, { cache: 'no-store' })).json(); } catch { return; }
  if (!cfg.supabase || apiKey) return; // open server, or this browser uses an API key
  try {
    await loadScript('https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2/dist/umd/supabase.min.js');
  } catch (err) { toast(err.message, 'error'); return; }
  supa = window.supabase.createClient(cfg.supabase.url, cfg.supabase.anon_key);
  const { data } = await supa.auth.getSession();
  accessToken = data.session?.access_token || '';
  supa.auth.onAuthStateChange((_event, session) => {
    const had = accessToken;
    accessToken = session?.access_token || '';
    if (!had && accessToken) { $('#signin').close(); loadAccount().then(() => loadGraph()); }
  });
  $('#sign-out').hidden = false;
  $('#sign-out').addEventListener('click', async () => { await supa.auth.signOut(); accessToken = ''; location.reload(); });
  if (!accessToken) openSignIn();
}

function openSignIn() {
  const d = $('#signin');
  if (!supa || d.open) return;
  d.showModal();
}

function initSignIn() {
  $('#signin-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const email = $('#signin-email').value.trim();
    const password = $('#signin-password').value;
    const btn = $('#signin-submit');
    busy(btn, true, 'Signing in…');
    try {
      if (password) {
        const { error } = await supa.auth.signInWithPassword({ email, password });
        if (error) throw error;
      } else {
        const { error } = await supa.auth.signInWithOtp({ email, options: { emailRedirectTo: location.href } });
        if (error) throw error;
        $('#signin-note').textContent = `We emailed a sign-in link to ${email}.`;
      }
    } catch (err) {
      $('#signin-note').textContent = err.message || 'Sign-in failed.';
    } finally {
      busy(btn, false);
    }
  });
}

async function loadAccount() {
  try {
    me = await api('/me');
  } catch (err) {
    me = null;
    if (err.status === 404 && workspace) { workspace = ''; localStorage.removeItem(WS_STORAGE_KEY); return loadAccount(); }
    return;
  }
  $('#role-tag').hidden = false;
  $('#role-tag').textContent = me.role;
  $('#role-tag').title = me.actor;
  $('#tab-admin').hidden = !can('admin');
  moveTabBlob(activeTool, false);
  const sel = $('#ws-select');
  const list = await api('/workspaces').catch(() => []);
  sel.innerHTML = list.map((w) => `<option value="${esc(w.slug)}"${w.id === me.workspace.id ? ' selected' : ''}>${esc(w.name)}</option>`).join('');
  sel.hidden = list.length < 2;
}

function initWorkspaces() {
  $('#ws-select').addEventListener('change', async (e) => {
    workspace = e.target.value;
    localStorage.setItem(WS_STORAGE_KEY, workspace);
    graphState.selected = null;
    await loadAccount();
    await loadGraph();
    loadReview();
    if (activeTool === 'sources') loadSources();
    if (activeTool === 'admin') { if (can('admin')) loadAdmin(); else showTool('store'); }
    toast(`Switched to ${me?.workspace?.name || workspace}.`);
  });
}

/* ───────────────────────── Boot ───────────────────────── */

async function boot() {
  const L = window.EngramLoader;
  initTabs();
  initSettings();
  initStore();
  initAsk();
  initDeep();
  initGraphToolbar();
  initAdmin();
  initSignIn();
  initWorkspaces();
  L.progress(15, 'tracing nodes');

  if (typeof cytoscape !== 'function') {
    L.finish('graph library missing');
    showOverlay('error', 'The graph library did not load (vendor/cytoscape/cytoscape.min.js).');
    return;
  }
  initCy();

  const ok = await checkHealth();
  L.progress(40, ok ? 'redrawing connections' : 'API offline');
  if (!ok) {
    showOverlay('offline');
    L.finish('API offline');
    return;
  }
  await initAuth();
  await loadAccount();
  await loadGraph();
  L.progress(80, 'applying forgetting curve');
  await loadReview();
  L.finish('waking the graph', () => cy.resize());
}

boot();
