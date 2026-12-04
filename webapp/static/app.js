/* Interactive capability-coverage simulator.
 *
 * The browser owns none of the model. It sends parameters to the server, which runs
 * capcov, and draws what comes back. The one thing computed here is the Voronoi
 * overlay, because sending a partition per animation frame would cost far more than
 * recomputing it from a dozen points -- see cellFor().
 */
'use strict';

const $ = (id) => document.getElementById(id);
const api = async (path, body) => {
  const r = await fetch(path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    let detail = r.statusText;
    try {
      const j = await r.json();
      if (j.detail) detail = Array.isArray(j.detail)
        ? j.detail.map((d) => `${d.loc?.slice(-1)}: ${d.msg}`).join('; ') : j.detail;
    } catch (_) { /* keep statusText */ }
    throw new Error(detail);
  }
  return r.json();
};

// ---------------------------------------------------------------------------
// state
// ---------------------------------------------------------------------------

const S = {
  family: 1,
  center_a: [0.3335, 0.5], center_b: [0.6665, 0.5], poi: [0.5, 0.5],
  sigma_a: 0.10, sigma_b: 0.10,
  n_a: 0, n_b: 0, n_ab: 6,
  weight_a: 0.5,
  start: 'home', seed: 0, positions: null,
  grid_n: 100, law: 'centroid', kappa: 1.0, max_step: 0.01,
  max_iter: 600, sensing_radius: 0.1, compute_rho: true,
};

let cfg = { colors: { A: '#2a78d6', B: '#eb6834' }, home: { center: [0.5, 0.05], radius: 0.05 } };
let densityImg = null;       // Image of the server-rendered density layer
let run = null;              // last /api/simulate response
let frame = 0;
let playing = false;
let drag = null;             // {kind:'center'|'poi'|'robot', index}
let simToken = 0;
let startToken = 0;

const stage = $('stage');
const ctx = stage.getContext('2d');
const costCanvas = $('costs');
const cctx = costCanvas.getContext('2d');

/* The canvas is sized by CSS from the available viewport height, so its backing store
 * has to follow. Matching it to the displayed size (times the device pixel ratio) keeps
 * the drawing crisp at any window size; everything below then works in CSS pixels. */
/* Size the square canvas from the height actually left over, rather than from a
 * hand-tuned constant in the stylesheet. Measuring the chrome keeps the whole tool in
 * one viewport across font sizes, zoom levels and browsers, and stops a two-line
 * allocation sentence pushing the page into scrolling. */
function sizeStage() {
  const app = document.querySelector('.app');
  const col = document.querySelector('.stage');
  const wrap = document.querySelector('.canvas-wrap');
  const cs = getComputedStyle(app);
  let used = parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom)
           + document.querySelector('header').offsetHeight
           + parseFloat(getComputedStyle(app).gap || 0);
  for (const child of col.children) {
    if (child === wrap) continue;
    const m = getComputedStyle(child);
    used += child.offsetHeight + parseFloat(m.marginTop) + parseFloat(m.marginBottom);
  }
  /* No nudge needed any more: every panel's top line is its box top, as the canvas's
   * is, so the grid lines them up by itself. */
  const avail = window.innerHeight - used - 4;            // 4px of breathing room
  const size = Math.max(260, Math.min(560, Math.floor(avail)));
  document.documentElement.style.setProperty('--stage-w', size + 'px');
}

function fitCanvases() {
  sizeStage();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  for (const [el, g] of [[stage, ctx], [costCanvas, cctx]]) {
    const w = el.clientWidth, h = el.clientHeight;
    if (!w || !h) continue;
    el.width = Math.round(w * dpr);
    el.height = Math.round(h * dpr);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  draw();
  drawCosts();
}

// world (0..1, y up) <-> canvas CSS pixels (y down)
const SZ = () => stage.clientWidth;
const toPx = ([x, y]) => [x * SZ(), (1 - y) * SZ()];
const toWorld = (px, py) => [
  Math.min(1, Math.max(0, px / SZ())),
  Math.min(1, Math.max(0, 1 - py / SZ())),
];

// ---------------------------------------------------------------------------
// exact Voronoi cells by half-plane clipping
// ---------------------------------------------------------------------------

/* Clip the unit square successively against the perpendicular bisector between site i
 * and every other site. Sutherland-Hodgman, O(n^2) for n <= 20 sites, which is far
 * below a millisecond -- cheaper than asking the server for a partition each frame. */
function cellFor(sites, i) {
  let poly = [[0, 0], [1, 0], [1, 1], [0, 1]];
  const [px, py] = sites[i];
  for (let j = 0; j < sites.length && poly.length; j++) {
    if (j === i) continue;
    const [qx, qy] = sites[j];
    // keep the side of the bisector containing site i: nx*x + ny*y <= c
    const nx = qx - px, ny = qy - py;
    const c = (qx * qx - px * px + qy * qy - py * py) / 2;
    const inside = ([x, y]) => nx * x + ny * y <= c;
    const cut = (a, b) => {
      const da = nx * a[0] + ny * a[1] - c;
      const db = nx * b[0] + ny * b[1] - c;
      const t = da / (da - db);
      return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
    };
    const next = [];
    for (let k = 0; k < poly.length; k++) {
      const a = poly[k], b = poly[(k + 1) % poly.length];
      const ia = inside(a), ib = inside(b);
      if (ia) next.push(a);
      if (ia !== ib) next.push(cut(a, b));
    }
    poly = next;
  }
  return poly;
}

// ---------------------------------------------------------------------------
// drawing
// ---------------------------------------------------------------------------

const SIZE = { A: 7, B: 4.5, AB: 11 };

function marker(g, kind, x, y) {
  const r = SIZE[kind];
  g.beginPath();
  if (kind === 'circle' || kind === 'A') g.arc(x, y, r, 0, 2 * Math.PI);
  else if (kind === 'B') g.rect(x - r, y - r, 2 * r, 2 * r);
  else {
    for (let i = 0; i < 10; i++) {
      const rr = i % 2 ? r * 0.45 : r;
      const a = -Math.PI / 2 + i * Math.PI / 5;
      const fn = i ? 'lineTo' : 'moveTo';
      g[fn](x + rr * Math.cos(a), y + rr * Math.sin(a));
    }
    g.closePath();
  }
}

function positionsAt(f) {
  if (!run) return null;
  return run.trajectory[Math.min(f, run.trajectory.length - 1)];
}

function draw() {
  const n = SZ();
  ctx.clearRect(0, 0, n, n);
  if (densityImg) ctx.drawImage(densityImg, 0, 0, n, n);

  // home base (only visualized when deploying from home base)
  if ($('show_home').checked && S.start === 'home') {
    const [hx, hy] = toPx(cfg.home.center);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = '#8a8980';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(hx, hy, cfg.home.radius * n, 0, 2 * Math.PI); ctx.stroke();
    ctx.restore();
  }

  const pos = positionsAt(frame) || (S.positions || []);
  const types = run ? run.types : teamTypes();

  // Voronoi, one partition per capability among its carriers
  if (pos.length) {
    for (const cap of ['A', 'B']) {
      if (!$(`show_vor_${cap.toLowerCase()}`).checked) continue;
      const idx = [];
      types.forEach((t, i) => { if (t === cap || t === 'AB') idx.push(i); });
      if (idx.length < 2) continue;
      const sites = idx.map((i) => pos[i]);
      ctx.save();
      ctx.strokeStyle = cfg.colors[cap];
      ctx.globalAlpha = 0.55;
      ctx.lineWidth = 1;
      for (let i = 0; i < sites.length; i++) {
        const poly = cellFor(sites, i);
        if (poly.length < 3) continue;
        ctx.beginPath();
        poly.forEach((p, k) => { const [x, y] = toPx(p); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
        ctx.closePath();
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  // paths
  if (run && $('show_paths').checked && frame > 0) {
    ctx.save();
    ctx.strokeStyle = '#8a8980'; ctx.globalAlpha = 0.6; ctx.lineWidth = 1;
    for (let i = 0; i < run.types.length; i++) {
      ctx.beginPath();
      for (let f = 0; f <= frame; f++) {
        const [x, y] = toPx(run.trajectory[f][i]);
        f ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  // sensing discs
  if (pos.length && $('show_sensing').checked) {
    ctx.save(); ctx.globalAlpha = 0.09;
    pos.forEach((p, i) => {
      const [x, y] = toPx(p);
      ctx.fillStyle = types[i] === 'B' ? cfg.colors.B : cfg.colors.A;
      ctx.beginPath(); ctx.arc(x, y, S.sensing_radius * n, 0, 2 * Math.PI); ctx.fill();
    });
    ctx.restore();
  }

  // cell centroids at the current frame: where each robot is being pulled. A thin line
  // joins each carrier to its centroid, so an AB robot shows one line per capability.
  // With paths on, each centroid's own path up to this frame is drawn as well.
  if (run && $('show_centroids').checked) {
    const ct = run.centroid_trajectory || {};
    const f = Math.min(frame, run.trajectory.length - 1);
    for (const cap of ['A', 'B']) {
      const series = ct[cap];
      const carriers = run.carriers[cap];
      if (!series || !carriers) continue;
      const cs = series[Math.min(f, series.length - 1)];
      ctx.save();
      ctx.strokeStyle = cfg.colors[cap];
      ctx.fillStyle = cfg.colors[cap];
      if ($('show_paths').checked && f > 0) {
        ctx.globalAlpha = 0.35; ctx.lineWidth = 1; ctx.setLineDash([2, 3]);
        cs.forEach((_, j) => {
          ctx.beginPath();
          for (let t = 0; t <= f; t++) {
            const [x, y] = toPx(series[t][j]);
            t ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
          }
          ctx.stroke();
        });
        ctx.setLineDash([]);
      }
      ctx.globalAlpha = 0.7; ctx.lineWidth = 1;
      cs.forEach((c, j) => {
        const [cx, cy] = toPx(c);
        const [rx, ry] = toPx(pos[carriers[j]]);
        ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(cx, cy); ctx.stroke();
      });
      ctx.globalAlpha = 1;
      cs.forEach((c) => {
        const [x, y] = toPx(c);
        ctx.beginPath(); ctx.arc(x, y, 3, 0, 2 * Math.PI); ctx.fill();
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1; ctx.stroke();
      });
      ctx.restore();
    }
  }

  // robots, largest marker first so co-located ones stay visible
  for (const kind of ['AB', 'A', 'B']) {
    pos.forEach((p, i) => {
      if (types[i] !== kind) return;
      const [x, y] = toPx(p);
      marker(ctx, kind, x, y);
      ctx.fillStyle = '#0b0b0b';
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6;
      ctx.stroke(); ctx.fill();
    });
  }

  // density drag handles
  for (const h of handles()) {
    const [x, y] = toPx(h.p);
    ctx.save();
    ctx.strokeStyle = cfg.colors[h.cap] || '#0b0b0b';
    ctx.fillStyle = '#fff'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, 6, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x - 3, y); ctx.lineTo(x + 3, y);
    ctx.moveTo(x, y - 3); ctx.lineTo(x, y + 3); ctx.stroke();
    ctx.restore();
  }
}

function handles() {
  return S.family === 2
    ? [{ kind: 'poi', p: S.poi, cap: 'A' }]
    : [{ kind: 'center_a', p: S.center_a, cap: 'A' },
       { kind: 'center_b', p: S.center_b, cap: 'B' }];
}

function teamTypes() {
  return [...Array(S.n_a).fill('A'), ...Array(S.n_b).fill('B'), ...Array(S.n_ab).fill('AB')];
}

function drawCosts() {
  const w = costCanvas.clientWidth, h = costCanvas.clientHeight;
  if (!w || !h) return;
  cctx.clearRect(0, 0, w, h);
  if (!run) return;
  const series = [
    ['A', run.cost_history.A, cfg.colors.A],
    ['B', run.cost_history.B, cfg.colors.B],
    ['H', run.total_history, '#0b0b0b'],
  ].filter(([, v]) => v && v.length);
  if (!series.length) return;

  const all = series.flatMap(([, v]) => v).filter((v) => v > 0);
  const lo = Math.log10(Math.min(...all)), hi = Math.log10(Math.max(...all));
  const N = run.total_history.length;
  const pad = { l: 42, r: 8, t: 10, b: 18 };
  const X = (i) => pad.l + (i / Math.max(1, N - 1)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (1 - (Math.log10(Math.max(v, 1e-12)) - lo) / Math.max(1e-9, hi - lo))
                   * (h - pad.t - pad.b);

  cctx.strokeStyle = '#e4e3df'; cctx.lineWidth = 1;
  cctx.beginPath(); cctx.moveTo(pad.l, pad.t); cctx.lineTo(pad.l, h - pad.b);
  cctx.lineTo(w - pad.r, h - pad.b); cctx.stroke();

  cctx.font = '10px -apple-system, system-ui, sans-serif';
  cctx.fillStyle = '#8a8980'; cctx.textAlign = 'right';
  cctx.fillText(Math.pow(10, hi).toExponential(1), pad.l - 4, pad.t + 8);
  cctx.fillText(Math.pow(10, lo).toExponential(1), pad.l - 4, h - pad.b);

  for (const [, vals, color] of series) {
    cctx.beginPath(); cctx.strokeStyle = color; cctx.lineWidth = 1.5;
    vals.forEach((v, i) => { const x = X(i), y = Y(v); i ? cctx.lineTo(x, y) : cctx.moveTo(x, y); });
    cctx.stroke();
  }

  const fx = X(Math.min(frame, N - 1));
  cctx.save(); cctx.setLineDash([3, 3]); cctx.strokeStyle = '#52514e';
  cctx.beginPath(); cctx.moveTo(fx, pad.t); cctx.lineTo(fx, h - pad.b); cctx.stroke();
  cctx.restore();

  // Legend right-aligned: the curves start high on the left, so a left-aligned
  // legend sits on top of them.
  cctx.textAlign = 'right';
  let lx = w - pad.r - 8;
  for (const [name, , color] of [...series].reverse()) {
    cctx.fillStyle = color;
    cctx.fillText(name === 'H' ? 'H' : `H${name}`, lx, pad.t + 8);
    lx -= 24;
  }
}

// ---------------------------------------------------------------------------
// server calls
// ---------------------------------------------------------------------------

let densityTimer = null;
function refreshDensity(delay = 0) {
  clearTimeout(densityTimer);
  densityTimer = setTimeout(async () => {
    try {
      const body = await api('/api/density', {
        family: S.family, center_a: S.center_a, center_b: S.center_b,
        sigma_a: S.sigma_a, sigma_b: S.sigma_b, poi: S.poi,
        grid_n: S.grid_n, px: Math.max(160, Math.round(SZ() * 2)),
      });
      const img = new Image();
      img.onload = () => { densityImg = img; draw(); };
      img.src = 'data:image/png;base64,' + body.png;
      $('ro-bc').textContent = body.bc.toFixed(3);
      status('');
    } catch (e) { status(e.message, true); }
  }, delay);
}

async function simulate() {
  const token = ++simToken;
  startToken += 1;
  $('btn-run').disabled = true;
  status('simulating…');
  try {
    const req = { ...S, weight_b: 1 - S.weight_a };
    if (S.start !== 'manual') delete req.positions;
    const res = await api('/api/simulate', req);
    if (token !== simToken) return;
    run = res;
    frame = run.trajectory.length - 1;
    $('frame').max = run.trajectory.length - 1;
    $('frame').value = frame;
    $('frame').disabled = false;
    $('btn-play').disabled = false;
    S.positions = run.start;
    showMetrics();
    draw(); drawCosts();
    // The step count is in the banner; only the failure case needs saying.
    status(run.converged ? '' : `did not converge — hit the ${S.max_iter} iteration cap`,
           !run.converged);
    play(true);
  } catch (e) {
    if (token === simToken) status(e.message, true);
  } finally {
    if (token === simToken) $('btn-run').disabled = false;
  }
}

const RUN_READOUT_IDS = [
  'ro-h', 'ro-ha', 'ro-hb',
  'ro-rho', 'ro-rhoa', 'ro-rhob',
  'ro-cova', 'ro-covb', 'ro-steps',
];

function clearRunMetrics() {
  for (const id of RUN_READOUT_IDS) $(id).textContent = '—';
  const el = $('alloc');
  el.textContent = '—';
  el.title = '';
}

function invalidateRun() {
  simToken += 1;
  $('btn-run').disabled = false;
  if (run) {
    run = null;
    resetPlayback();
  }
  clearRunMetrics();
  status('');
}

function scatterManualPositions() {
  const n = S.n_a + S.n_b + S.n_ab;
  const margin = 0.04;
  const span = 1 - 2 * margin;
  S.positions = Array.from({ length: n }, () => [
    margin + Math.random() * span,
    margin + Math.random() * span,
  ]);
}

async function refreshStartPositions() {
  const token = ++startToken;
  const n = S.n_a + S.n_b + S.n_ab;
  if (n === 0) {
    S.positions = [];
    draw();
    return;
  }
  if (S.start === 'manual') {
    scatterManualPositions();
    draw();
    return;
  }
  S.positions = null;
  draw();
  try {
    const body = await api('/api/start', {
      n_a: S.n_a, n_b: S.n_b, n_ab: S.n_ab,
      start: S.start, seed: S.seed,
    });
    if (token !== startToken) return;
    S.positions = body.positions;
    draw();
  } catch (e) {
    if (token === startToken) status(e.message, true);
  }
}

/* The allocation used to be printed as a bare string like "ABAABB", which is the
 * per-robot record but tells a reader nothing without a key. Say it in words instead,
 * and keep the raw string on the tooltip for anyone who wants it. */
function allocationText(a) {
  const n = a.primary.length;
  if (!n) return 'No shared robots in this team, so there is nothing to allocate.';

  const plural = (k) => (k === 1 ? 'robot' : 'robots');
  const toA = a.primary.filter((c) => c === 'A').length;
  const toB = a.primary.filter((c) => c === 'B').length;
  const both = a.n_split;

  let split;
  if (both === n) {
    split = `all ${n} serve both capabilities at once`;
  } else {
    const bits = [];
    if (toA) bits.push(`${toA} committed to A`);
    if (toB) bits.push(`${toB} committed to B`);
    if (both) bits.push(`${both} serve both`);
    const verdict = a.imbalance === 0 ? ', an even split' : `, uneven by ${a.imbalance}`;
    split = bits.join(', ') + verdict;
  }

  return `${n} shared ${plural(n)}: ${split}. `
       + `Capability A ends up covered by ${a.n_eff_A} ${plural(a.n_eff_A)}, `
       + `B by ${a.n_eff_B}.`;
}

function showMetrics() {
  const f = (v, d = 4) => (v === undefined || v === null ? '—' : v.toFixed(d));
  $('ro-bc').textContent = f(run.bc, 3);
  $('ro-h').textContent = f(run.H);
  $('ro-ha').textContent = f(run.costs.A);
  $('ro-hb').textContent = f(run.costs.B);
  $('ro-cova').textContent = f(run.covered.A, 3);
  $('ro-covb').textContent = f(run.covered.B, 3);
  $('ro-steps').textContent = run.steps;
  const r = run.rho || {};
  $('ro-rho').textContent = f(r.total, 3);
  $('ro-rhoa').textContent = f(r.A, 3);
  $('ro-rhob').textContent = f(r.B, 3);

  const el = $('alloc');
  el.textContent = allocationText(run.allocation);
  el.title = run.allocation.primary.length
    ? `Per shared robot, in team order: ${run.allocation.primary.join(' ')}`
      + '   (A or B = the capability it committed to, = serves both)'
    : '';
}

// ---------------------------------------------------------------------------
// playback
// ---------------------------------------------------------------------------

function play(fromStart) {
  if (!run) return;
  if (fromStart) frame = 0;
  playing = true;
  $('btn-play').textContent = '❚❚';
  const tick = () => {
    if (!playing) return;
    frame += 1;
    if (frame >= run.trajectory.length) { frame = run.trajectory.length - 1; stop(); }
    $('frame').value = frame;
    updateFrameLabel();
    draw(); drawCosts();
    if (playing) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}
function stop() { playing = false; $('btn-play').textContent = '▶'; }

function updateFrameLabel() {
  $('frame-label').textContent = run ? `${frame} / ${run.trajectory.length - 1}` : '—';
}

// ---------------------------------------------------------------------------
// dragging
// ---------------------------------------------------------------------------

function hit(px, py) {
  for (const h of handles()) {
    const [x, y] = toPx(h.p);
    if ((x - px) ** 2 + (y - py) ** 2 < 100) return { kind: h.kind };
  }
  if (S.start === 'manual') {
    const pos = positionsAt(frame) || S.positions;
    if (pos) {
      for (let i = pos.length - 1; i >= 0; i--) {
        const [x, y] = toPx(pos[i]);
        if ((x - px) ** 2 + (y - py) ** 2 < 90) return { kind: 'robot', index: i };
      }
    }
  }
  return null;
}

stage.addEventListener('pointerdown', (e) => {
  const r = stage.getBoundingClientRect();
  const px = e.clientX - r.left, py = e.clientY - r.top;
  drag = hit(px, py);
  if (drag) { stage.setPointerCapture(e.pointerId); stop(); }
});

stage.addEventListener('pointermove', (e) => {
  const r = stage.getBoundingClientRect();
  const px = e.clientX - r.left, py = e.clientY - r.top;
  if (!drag) { stage.style.cursor = hit(px, py) ? 'grab' : 'default'; return; }
  stage.style.cursor = 'grabbing';
  const w = toWorld(px, py);

  if (drag.kind === 'robot') {
    if (S.start !== 'manual') return;
    if (!S.positions || S.positions.length !== teamTypes().length) {
      S.positions = (positionsAt(0) || []).map((p) => p.slice());
    }
    S.positions[drag.index] = w;
    invalidateRun();
    draw();
  } else {
    S[drag.kind === 'poi' ? 'poi' : drag.kind] = w;
    invalidateRun();
    refreshDensity(25);
    draw();
  }
});

const endDrag = (e) => {
  if (!drag) return;
  const wasRobot = drag.kind === 'robot';
  try { stage.releasePointerCapture(e.pointerId); } catch (_) {}
  drag = null; stage.style.cursor = 'default';
  if (!wasRobot) refreshDensity(0);
};
stage.addEventListener('pointerup', endDrag);
stage.addEventListener('pointercancel', endDrag);

// ---------------------------------------------------------------------------
// controls
// ---------------------------------------------------------------------------

function resetPlayback() {
  frame = 0; stop();
  $('frame').value = 0; $('frame').max = 0; $('frame').disabled = true;
  $('btn-play').disabled = true;
  updateFrameLabel();
  drawCosts();
}

function status(msg, isError = false) {
  const el = $('status');
  el.textContent = msg;
  el.classList.toggle('error', isError);
}

function syncFamilyUI() {
  const f2 = S.family === 2;
  // sigma_B and the BC presets describe a pair of Gaussians, so they mean nothing in
  // family 2. Greyed rather than hidden: removing them would change the column
  // heights and reflow the panel every time the family changes.
  $('row-sigma_b').classList.toggle('is-disabled', f2);
  $('sigma_b').disabled = f2;
  $('bc-presets').classList.toggle('is-disabled', f2);
  document.querySelectorAll('#bc-presets button').forEach((b) => { b.disabled = f2; });
  $('family2-note').hidden = !f2;
}

function syncStartUI() {
  const isHome = S.start === 'home';
  $('row-show_home').classList.toggle('is-disabled', !isHome);
  $('show_home').disabled = !isHome;
  $('hint').textContent = S.start === 'manual'
    ? 'drag the density centres and the robots'
    : 'drag the density centres';
}

function bindSlider(id, fmt = (v) => v.toFixed(2), after = null) {
  const el = $(id), out = $(`out-${id}`);
  const read = () => {
    S[id] = parseFloat(el.value);
    out.textContent = fmt(S[id]);
  };
  el.addEventListener('input', () => {
    read();
    if (after) after();
  });
  read();
}

function init() {
  bindSlider('sigma_a', (v) => v.toFixed(3), () => { invalidateRun(); refreshDensity(25); draw(); });
  bindSlider('sigma_b', (v) => v.toFixed(3), () => { invalidateRun(); refreshDensity(25); draw(); });
  bindSlider('weight_a', (v) => v.toFixed(2), () => {
    $('out-weight_b').textContent = (1 - S.weight_a).toFixed(2);
    invalidateRun();
    draw();
  });
  $('out-weight_b').textContent = (1 - S.weight_a).toFixed(2);
  bindSlider('kappa', (v) => v.toFixed(1), () => { invalidateRun(); draw(); });
  bindSlider('max_step', (v) => v.toFixed(3), () => { invalidateRun(); draw(); });
  bindSlider('max_iter', (v) => String(v), () => { invalidateRun(); draw(); });
  bindSlider('sensing_radius', (v) => v.toFixed(2), () => { invalidateRun(); draw(); });
  bindSlider('grid_n', (v) => String(v), () => {
    $('fn-grid').textContent = `${S.grid_n}×${S.grid_n}`;
    invalidateRun();
    refreshDensity(60);
    draw();
  });
  $('fn-grid').textContent = `${S.grid_n}×${S.grid_n}`;

  $('family').addEventListener('change', (e) => {
    S.family = parseInt(e.target.value, 10);
    invalidateRun();
    syncFamilyUI(); refreshDensity(0); draw();
  });

  for (const id of ['n_a', 'n_b', 'n_ab']) $(`out-${id}`).textContent = S[id];
  document.querySelectorAll('.row.stepper button').forEach((b) => {
    b.addEventListener('click', (e) => {
      e.preventDefault();
      const t = b.dataset.target;
      S[t] = Math.max(0, Math.min(20, S[t] + parseInt(b.dataset.step, 10)));
      $(`out-${t}`).textContent = S[t];
      invalidateRun();
      refreshStartPositions();
    });
  });

  $('start').addEventListener('change', (e) => {
    S.start = e.target.value;
    invalidateRun();
    syncStartUI();
    refreshStartPositions();
  });
  $('seed').addEventListener('change', (e) => {
    const v = parseInt(e.target.value, 10);
    S.seed = Number.isFinite(v) ? Math.max(0, Math.min(10000, v)) : 0;
    e.target.value = String(S.seed);
    if (S.start === 'manual') return;
    invalidateRun();
    refreshStartPositions();
  });

  $('law').addEventListener('change', (e) => {
    S.law = e.target.value;
    invalidateRun();
    draw();
  });
  $('compute_rho').addEventListener('change', (e) => {
    S.compute_rho = e.target.checked;
    invalidateRun();
    draw();
  });

  document.querySelectorAll('#show_vor_a,#show_vor_b,#show_paths,#show_centroids,#show_sensing,#show_home')
    .forEach((c) => c.addEventListener('change', draw));

  const info = $('btn-info'), panel = $('info-panel');
  info.addEventListener('click', (e) => {
    e.stopPropagation();
    const open = panel.hidden;
    panel.hidden = !open;
    info.setAttribute('aria-expanded', String(open));
  });
  document.addEventListener('click', (e) => {
    if (!panel.hidden && !panel.contains(e.target) && e.target !== info) {
      panel.hidden = true;
      info.setAttribute('aria-expanded', 'false');
    }
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !panel.hidden) {
      panel.hidden = true;
      info.setAttribute('aria-expanded', 'false');
    }
  });

  $('btn-run').addEventListener('click', () => simulate());
  $('btn-play').addEventListener('click', () => {
    if (playing) stop();
    else play(frame >= run.trajectory.length - 1);
  });
  $('frame').addEventListener('input', (e) => {
    stop(); frame = parseInt(e.target.value, 10);
    updateFrameLabel(); draw(); drawCosts();
  });

  // "set BC" buttons place the two centres symmetrically, using the separation the
  // server derives from the paper's inversion formula.
  document.querySelectorAll('#bc-presets button').forEach((b) => {
    b.addEventListener('click', (e) => {
      e.preventDefault();
      const d = cfg.d_for_bc[b.dataset.bc];
      if (d === undefined) return;
      S.center_a = [0.5 - d / 2, 0.5];
      S.center_b = [0.5 + d / 2, 0.5];
      invalidateRun();
      refreshDensity(0); draw();
    });
  });

  $('preset').addEventListener('change', async (e) => {
    const p = presetsById[e.target.value];
    if (!p) return;
    Object.assign(S, {
      family: p.family, n_a: p.n_a, n_b: p.n_b, n_ab: p.n_ab,
      sigma_a: p.sigma_a, sigma_b: p.sigma_b, start: p.start, positions: null,
    });
    if (p.center_a) { S.center_a = p.center_a; S.center_b = p.center_b; }
    if (p.poi) S.poi = p.poi;
    syncFromState();
    invalidateRun();
    refreshDensity(0);
    simulate();
  });
}

function syncFromState() {
  $('family').value = String(S.family);
  $('sigma_a').value = S.sigma_a; $('out-sigma_a').textContent = S.sigma_a.toFixed(3);
  $('sigma_b').value = S.sigma_b; $('out-sigma_b').textContent = S.sigma_b.toFixed(3);
  $('start').value = S.start;
  $('out-weight_b').textContent = (1 - S.weight_a).toFixed(2);
  for (const id of ['n_a', 'n_b', 'n_ab']) $(`out-${id}`).textContent = S[id];
  syncFamilyUI();
  syncStartUI();
}

let presetsById = {};

let resizeTimer = null;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { fitCanvases(); refreshDensity(0); }, 120);
});

(async function main() {
  init();
  syncFamilyUI();
  syncStartUI();
  fitCanvases();
  try {
    cfg = await api('/api/config');
    document.documentElement.style.setProperty('--cap-a', cfg.colors.A);
    document.documentElement.style.setProperty('--cap-b', cfg.colors.B);
    const list = await (await fetch('/api/presets')).json();
    presetsById = Object.fromEntries(list.map((p) => [p.id, p]));
    const sel = $('preset');
    for (const p of list) {
      const o = document.createElement('option');
      o.value = p.id; o.textContent = p.label;
      sel.appendChild(o);
    }
  } catch (e) { status(e.message, true); }
  refreshDensity(0);
  draw();
  simulate();
})();
