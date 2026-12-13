/* ==========================================================================
   Engram — rotoscoped page loader
   Draws a hand-sketched memory graph. CSS makes the lines "boil" (an SVG
   turbulence filter swapped at 12 fps) and draws them on frame by frame.
   app.js reports progress with EngramLoader.progress() / .finish().
   ========================================================================== */
'use strict';

window.EngramLoader = (() => {
  const NS = 'http://www.w3.org/2000/svg';
  const MIN_VISIBLE_MS = 1600;
  const startedAt = performance.now();
  const el = document.getElementById('loader');

  // Deterministic "random" so the sketch looks the same every load.
  const rnd = (i) => { const x = Math.sin(i * 12.9898) * 43758.5453; return x - Math.floor(x); };

  const NODES = [
    { x: 70, y: 110, r: 20, c: '#22d3ee' }, { x: 190, y: 50, r: 16, c: '#f0abfc' },
    { x: 330, y: 70, r: 14, c: '#93c5fd' }, { x: 220, y: 170, r: 24, c: '#a78bfa' },
    { x: 360, y: 210, r: 15, c: '#a78bfa' }, { x: 110, y: 240, r: 17, c: '#22d3ee' },
  ];
  const EDGES = [[0, 1], [1, 2], [0, 3], [1, 3], [3, 4], [5, 3], [0, 5], [2, 4]];

  function scribble(n, k) {
    let d = '';
    const steps = 34, a0 = rnd(k) * 6.28;
    for (let i = 0; i <= steps; i++) {
      const a = a0 + (i / steps) * 1.18 * 6.283;
      const r = n.r + 6 + Math.sin(i * 1.7 + k) * 2.2 + (i / steps) * 3;
      d += `${i ? 'L' : 'M'}${(n.x + Math.cos(a) * r).toFixed(1)},${(n.y + Math.sin(a) * r * 0.92).toFixed(1)} `;
    }
    return d;
  }

  function hatch(n, k) {
    let d = '';
    for (let i = -2; i <= 2; i++) {
      const o = i * (n.r / 3.2);
      const w = Math.sqrt(Math.max(0, n.r * n.r - o * o)) * 0.8;
      d += `M${(n.x - w + rnd(k + i) * 2).toFixed(1)},${(n.y + o + w * 0.35).toFixed(1)} L${(n.x + w).toFixed(1)},${(n.y + o - w * 0.35).toFixed(1)} `;
    }
    return d;
  }

  function wobble(a, b, k, amp) {
    const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
    const dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy) || 1;
    const off = (rnd(k) - 0.5) * amp;
    return `M${(a.x + rnd(k + 1) * 3).toFixed(1)},${(a.y + rnd(k + 2) * 3).toFixed(1)} ` +
      `Q${(mx - (dy / len) * off).toFixed(1)},${(my + (dx / len) * off).toFixed(1)} ` +
      `${(b.x + rnd(k + 3) * 3).toFixed(1)},${(b.y + rnd(k + 4) * 3).toFixed(1)}`;
  }

  function svgEl(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    parent.appendChild(node);
    return node;
  }

  function drawSketch() {
    const svg = document.getElementById('loader-sketch');
    EDGES.forEach(([i, j], k) => {
      const delay = `animation-delay:${(0.35 + k * 0.12).toFixed(2)}s`;
      svgEl('path', { class: 'draw', d: wobble(NODES[i], NODES[j], k * 5 + 3, 34), pathLength: 1, fill: 'none', stroke: '#a78bfa', 'stroke-opacity': '.45', 'stroke-width': 1.2, 'stroke-linecap': 'round', style: delay }, svg);
      svgEl('path', { class: 'draw', d: wobble(NODES[i], NODES[j], k * 5 + 1, 26), pathLength: 1, fill: 'none', stroke: '#c4b5fd', 'stroke-width': 2.4, 'stroke-linecap': 'round', style: delay }, svg);
    });
    NODES.forEach((n, k) => {
      const g = svgEl('g', { class: 'pop', style: `animation-delay:${(k * 0.16).toFixed(2)}s` }, svg);
      svgEl('circle', { cx: n.x, cy: n.y, r: Math.round(n.r * 0.45), fill: n.c, 'fill-opacity': '.9' }, g);
      svgEl('path', { d: scribble(n, k + 1), fill: 'none', stroke: '#e6edf7', 'stroke-width': 2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, g);
      svgEl('path', { d: hatch(n, k + 9), fill: 'none', stroke: n.c, 'stroke-width': 1.3, 'stroke-linecap': 'round', 'stroke-opacity': '.8' }, g);
    });

    let zig = 'M8,26';
    for (let x = 8; x <= 332; x += 7) zig += ` L${x + 3.5},9 L${x + 7},27`;
    document.getElementById('loader-scribble').setAttribute('d', zig);
  }

  // ---- progress: the bar eases toward the latest target ----
  let shown = 0;
  let target = 0;
  let finished = false;
  let onDone = null;
  const pctEl = document.getElementById('loader-pct');
  const hintEl = document.getElementById('loader-hint');
  const clip = document.getElementById('loader-clip-rect');

  function tick() {
    if (shown < target) shown = Math.min(target, shown + Math.max(0.6, (target - shown) * 0.08));
    clip.setAttribute('width', (6 + (shown / 100) * 330).toFixed(1));
    pctEl.textContent = `${Math.round(shown)}%`;
    if (finished && shown >= 100) {
      const wait = Math.max(0, MIN_VISIBLE_MS - (performance.now() - startedAt));
      setTimeout(() => {
        el.classList.add('done');
        el.setAttribute('aria-hidden', 'true');
        setTimeout(() => { el.remove(); onDone?.(); }, 550);
      }, wait);
      return;
    }
    requestAnimationFrame(tick);
  }

  drawSketch();
  requestAnimationFrame(tick);

  return {
    /** Move the bar toward `pct` (0–100) and show `hint` under it. */
    progress(pct, hint) {
      target = Math.max(target, Math.min(100, pct));
      if (hint) hintEl.textContent = hint;
    },
    /** Complete the bar, then fade the loader out. */
    finish(hint = 'ready', callback) {
      onDone = callback;
      finished = true;
      this.progress(100, hint);
    },
  };
})();
