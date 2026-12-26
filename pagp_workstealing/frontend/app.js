/* Work-Stealing Graph Engine – browser front end.
 * The simulator below is a line-for-line port of graph_engine/simulator.py:
 * same initial block mapping, same lazy binary split, same steal-from-top rule,
 * same cost model. Results match the Python simulator's behaviour.
 */
"use strict";

const COLORS = {
  static: "#eb6834", steal: "#2a78d6", stolen: "#1baf7a", ideal: "#7d8794",
  staticD: "#d95926", stealD: "#3987e5", stolenD: "#199e70", arrow: "#f2c14e",
  scrBg: "#141b24", scrGrid: "#222c38", scrText: "#8d99a8",
};
const NAMES = { static: "Static", steal: "Work stealing", ideal: "Ideal" };
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const fmt = (x, d = 2) => (x == null || Number.isNaN(x) ? "–" : Number(x).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));
const fmtInt = (x) => Math.round(x).toLocaleString();
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ------------------------------------------------------------------ */
/* RNG                                                                 */
/* ------------------------------------------------------------------ */
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function shuffle(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

/* ------------------------------------------------------------------ */
/* Graph generation + CSR                                              */
/* ------------------------------------------------------------------ */
function genBA(n, m, rng) {
  const A = [], B = [];
  let targets = Array.from({ length: m }, (_, i) => i);
  const repeated = [];
  for (let s = m; s < n; s++) {
    for (const t of targets) { A.push(s); B.push(t); }
    for (const t of targets) repeated.push(t);
    for (let k = 0; k < m; k++) repeated.push(s);
    const set = new Set();
    while (set.size < m) set.add(repeated[Math.floor(rng() * repeated.length)]);
    targets = [...set];
  }
  return { A, B };
}
function genER(n, avgDeg, rng) {
  const A = [], B = [];
  const edges = Math.round((n * avgDeg) / 2);
  for (let k = 0; k < edges; k++) {
    const a = Math.floor(rng() * n), b = Math.floor(rng() * n);
    if (a !== b) { A.push(a); B.push(b); }
  }
  return { A, B };
}
function injectHotspot(el, n, hubs, extra, rng) {
  const start = Math.max(0, Math.min(Math.floor(n / 2), n - hubs));
  const hubIds = [];
  for (let h = start; h < start + hubs; h++) {
    hubIds.push(h);
    const set = new Set();
    const want = Math.min(extra, n - 1);
    while (set.size < want) { const t = Math.floor(rng() * n); if (t !== h) set.add(t); }
    for (const t of set) { el.A.push(h); el.B.push(t); }
  }
  return hubIds;
}
function buildCSR(n, { A, B }) {
  const deg = new Int32Array(n);
  for (let i = 0; i < A.length; i++) { deg[A[i]]++; deg[B[i]]++; }
  const off = new Float64Array(n + 1);
  for (let v = 0; v < n; v++) off[v + 1] = off[v] + deg[v];
  const pos = Float64Array.from(off.subarray(0, n));
  const adj = new Int32Array(off[n]);
  for (let i = 0; i < A.length; i++) { adj[pos[A[i]]++] = B[i]; adj[pos[B[i]]++] = A[i]; }
  return { n, off, adj, deg };
}
function makeGraph(p) {
  const rng = mulberry32(p.seed);
  const el = p.model === "ba" ? genBA(p.n, p.m, rng) : genER(p.n, 2 * p.m, rng);
  const hubIds = p.hubs && p.extra ? injectHotspot(el, p.n, p.hubs, p.extra, mulberry32(p.seed + 7)) : [];
  const g = buildCSR(p.n, el);
  g.hubIds = hubIds;
  g.levels = bfsLevels(g, 0);
  return g;
}
function bfsLevels(g, src) {
  const dist = new Int32Array(g.n).fill(-1);
  dist[src] = 0;
  const q = new Int32Array(g.n);
  let head = 0, tail = 0;
  q[tail++] = src;
  const levels = [];
  while (head < tail) {
    const u = q[head++];
    const d = dist[u];
    (levels[d] ||= []).push(u);
    for (let e = g.off[u]; e < g.off[u + 1]; e++) {
      const v = g.adj[e];
      if (dist[v] === -1) { dist[v] = d + 1; q[tail++] = v; }
    }
  }
  return levels.map((l) => Int32Array.from(l).sort());
}
function blockRanges(cumAt, items, P) {
  const r = [];
  for (let w = 0; w < P; w++) {
    const a = Math.floor((items * w) / P), b = Math.floor((items * (w + 1)) / P);
    r.push([cumAt(a), cumAt(b)]);
  }
  return r;
}

/* ------------------------------------------------------------------ */
/* Simulator (port of simulator.py)                                    */
/* ------------------------------------------------------------------ */
class MinHeap {
  constructor() { this.a = []; }
  push(t, w) { const a = this.a; a.push([t, w]); let i = a.length - 1; while (i > 0) { const p = (i - 1) >> 1; if (this.lt(a[i], a[p])) { [a[i], a[p]] = [a[p], a[i]]; i = p; } else break; } }
  pop() { const a = this.a; const top = a[0]; const last = a.pop(); if (a.length) { a[0] = last; let i = 0; for (;;) { const l = 2 * i + 1, r = l + 1; let s = i; if (l < a.length && this.lt(a[l], a[s])) s = l; if (r < a.length && this.lt(a[r], a[s])) s = r; if (s === i) break; [a[i], a[s]] = [a[s], a[i]]; i = s; } } return top; }
  lt(x, y) { return x[0] < y[0] || (x[0] === y[0] && x[1] < y[1]); }
  get size() { return this.a.length; }
}

function simulateStep(ranges, stealing, grain, cost, victim, rng, T0, log) {
  const P = ranges.length;
  const dq = ranges.map(([lo, hi], w) => (hi > lo ? [[lo, hi, w]] : []));
  const inhand = new Array(P).fill(null);
  const rem = ranges.map(([lo, hi]) => hi - lo);
  const busy = new Float64Array(P), edges = new Float64Array(P), steals = new Int32Array(P);
  const finish = new Float64Array(P);
  const heap = new MinHeap();
  for (let w = 0; w < P; w++) heap.push(0, w);
  const qlog = (t, w) => log && log.q[w].push([T0 + t, rem[w]]);

  while (heap.size) {
    const [t, w] = heap.pop();
    if (inhand[w] || dq[w].length) {
      let task;
      if (inhand[w]) { task = inhand[w]; inhand[w] = null; } else task = dq[w].pop();
      let [lo, hi, origin] = task;
      if (stealing) {
        while (hi - lo > grain) { const mid = Math.floor((lo + hi) / 2); dq[w].push([mid, hi, origin]); hi = mid; }
      } else if (hi - lo > grain) {
        dq[w].push([lo + grain, hi, origin]); hi = lo + grain;
      }
      const c = (hi - lo) * cost.c_edge + cost.c_task;
      busy[w] += c; edges[w] += hi - lo;
      rem[w] -= hi - lo; qlog(t, w);
      finish[w] = t + c;
      if (log) log.tasks[w].push([T0 + t, T0 + t + c, origin !== w ? 1 : 0, hi - lo]);
      heap.push(t + c, w);
      continue;
    }
    if (!stealing) continue;
    let others = [];
    for (let v = 0; v < P; v++) if (v !== w) others.push(v);
    if (victim === "random") shuffle(others, rng);
    else if (victim === "round_robin") others = others.map((_, k) => (w + k + 1) % P);
    else others.sort((a, b) => rem[b] - rem[a]);
    let probes = 0;
    for (const v of others) {
      if (dq[v].length) {
        const task = dq[v].shift();                       // steal from the top
        inhand[w] = task;
        const size = task[1] - task[0];
        rem[v] -= size; rem[w] += size; qlog(t, v); qlog(t, w);
        steals[w]++;
        const dt = cost.c_steal + probes * cost.c_probe;
        if (log) log.steals.push([T0 + t, v, w, size]);
        heap.push(t + dt, w);
        break;
      }
      probes++;
    }
  }
  let total = 0, nTasks = 0;
  for (const [lo, hi] of ranges) { total += hi - lo; if (hi > lo) nTasks += Math.ceil((hi - lo) / grain); }
  let makespan = 0; for (const f of finish) makespan = Math.max(makespan, f);
  let maxE = 0; for (const e of edges) maxE = Math.max(maxE, e);
  return { makespan: total ? makespan : 0, t1: total * cost.c_edge + nTasks * cost.c_task, busy, edges, steals, total, maxE };
}

function simulateRun(g, p, stealing, withLog) {
  const P = p.P, cost = { c_edge: p.c_edge, c_task: p.c_task, c_steal: p.c_steal, c_probe: p.c_probe };
  const log = withLog ? { tasks: Array.from({ length: P }, () => []), steals: [], q: Array.from({ length: P }, () => [[0, 0]]), marks: [] } : null;
  const agg = { makespan: 0, t1: 0, busy: new Float64Array(P), edges: new Float64Array(P), steals: 0, crit: 0, total: 0 };
  const steps = [];
  if (p.algo === "bfs") {
    g.levels.forEach((frontier, L) => {
      const cum = new Float64Array(frontier.length + 1);
      for (let i = 0; i < frontier.length; i++) cum[i + 1] = cum[i] + g.deg[frontier[i]];
      if (cum[frontier.length] > 0) steps.push([blockRanges((i) => cum[i], frontier.length, P), L]);
    });
  } else {
    const r = blockRanges((i) => g.off[i], g.n, P);
    for (let i = 0; i < p.iters; i++) steps.push([r, i]);
  }
  for (const [ranges, k] of steps) {
    if (log) log.marks.push(agg.makespan);
    const s = simulateStep(ranges, stealing, p.grain, cost, p.victim, mulberry32(p.seed * 31 + k), agg.makespan, log);
    agg.makespan += s.makespan; agg.t1 += s.t1; agg.total += s.total; agg.crit += s.maxE;
    for (let w = 0; w < P; w++) { agg.busy[w] += s.busy[w]; agg.edges[w] += s.edges[w]; agg.steals += s.steals[w]; }
  }
  const busySum = agg.busy.reduce((a, b) => a + b, 0);
  agg.speedup = agg.makespan ? agg.t1 / agg.makespan : 0;
  agg.efficiency = agg.speedup / P;
  agg.idle = agg.makespan ? 1 - busySum / (P * agg.makespan) : 0;
  agg.critRatio = agg.total ? agg.crit / (agg.total / P) : 1;
  agg.log = log;
  agg.P = P;
  return agg;
}

/* ------------------------------------------------------------------ */
/* Tooltip                                                             */
/* ------------------------------------------------------------------ */
const tip = $("#tooltip");
function showTip(html, x, y) {
  tip.innerHTML = html; tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let left = x + 14, top = y + 14;
  if (left + r.width > innerWidth - 8) left = x - r.width - 14;
  if (top + r.height > innerHeight - 8) top = y - r.height - 14;
  tip.style.left = left + "px"; tip.style.top = top + "px";
}
const hideTip = () => { tip.hidden = true; };

/* ------------------------------------------------------------------ */
/* SVG chart helpers                                                   */
/* ------------------------------------------------------------------ */
const SVGNS = "http://www.w3.org/2000/svg";
function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function niceTicks(min, max, count = 5) {
  if (max === min) max = min + 1;
  const span = max - min, step0 = span / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) || 10 * mag;
  const ticks = [];
  const end = Math.ceil(max / step - 1e-9) * step;
  for (let v = Math.ceil(min / step) * step; v <= end + 1e-9; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}
function shortNum(v) {
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 0 : 1) + "M";
  if (a >= 1e3) return (v / 1e3).toFixed(a >= 1e4 ? 0 : 1) + "k";
  return String(+v.toFixed(2));
}
function frame(container, { xLabel, yLabel, yMin = 0, yMax, logX = false, logY = false }) {
  container.innerHTML = "";
  const W = container.clientWidth || 500, H = container.clientHeight || 260;
  const m = { l: 52, r: 16, t: 10, b: xLabel ? 42 : 26 };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, container);
  return { svg, W, H, m, iw: W - m.l - m.r, ih: H - m.t - m.b };
}
function axes(f, xs, ys, xLabel, yLabel, xFmt = shortNum, yFmt = shortNum) {
  const { svg, m, iw, ih } = f;
  const gGrid = el("g", { class: "grid" }, svg);
  const gAx = el("g", { class: "axis" }, svg);
  for (const t of ys.ticks) {
    const y = m.t + ys.map(t);
    el("line", { x1: m.l, x2: m.l + iw, y1: y, y2: y }, gGrid);
    el("text", { x: m.l - 8, y: y + 4, "text-anchor": "end" }, gAx).textContent = yFmt(t);
  }
  for (const t of xs.ticks) {
    const x = m.l + xs.map(t);
    el("text", { x, y: m.t + ih + 16, "text-anchor": "middle" }, gAx).textContent = xFmt(t);
  }
  el("line", { x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih }, gAx);
  if (xLabel) el("text", { x: m.l + iw / 2, y: m.t + ih + 34, "text-anchor": "middle" }, gAx).textContent = xLabel;
  if (yLabel) { const t = el("text", { x: 0, y: 0, "text-anchor": "middle", transform: `translate(12 ${m.t + ih / 2}) rotate(-90)` }, gAx); t.textContent = yLabel; }
}
function linScale(d0, d1, r0, r1) { const k = (r1 - r0) / ((d1 - d0) || 1); return (v) => r0 + (v - d0) * k; }

function lineChart(container, { series, xLabel, yLabel, ideal = false, yFmt, xTicksFromData = true, tipFmt }) {
  const all = series.flatMap((s) => s.points);
  if (!all.length) { container.innerHTML = ""; return; }
  const f = frame(container, { xLabel, yLabel });
  const xMin = Math.min(...all.map((p) => p[0])), xMax = Math.max(...all.map((p) => p[0]));
  let yMax = Math.max(...all.map((p) => p[1]));
  if (ideal) yMax = Math.max(yMax, xMax);
  const yt = niceTicks(0, yMax * 1.05);
  const ys = { ticks: yt, map: linScale(0, yt[yt.length - 1], f.ih, 0) };
  const uniqX = [...new Set(all.map((p) => p[0]))].sort((a, b) => a - b);
  const xs = { ticks: xTicksFromData && uniqX.length <= 9 ? uniqX : niceTicks(xMin, xMax), map: linScale(xMin, xMax, 0, f.iw) };
  axes(f, xs, ys, xLabel, yLabel, shortNum, yFmt || shortNum);
  const g = el("g", { transform: `translate(${f.m.l} ${f.m.t})` }, f.svg);
  if (ideal) el("line", { x1: xs.map(xMin), y1: ys.map(xMin), x2: xs.map(xMax), y2: ys.map(xMax), stroke: COLORS.ideal, "stroke-width": 1.5, "stroke-dasharray": "5 4" }, g);
  for (const s of series) {
    const pts = [...s.points].sort((a, b) => a[0] - b[0]);
    el("polyline", { points: pts.map((p) => `${xs.map(p[0])},${ys.map(p[1])}`).join(" "), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round" }, g);
    for (const p of pts) {
      const cx = xs.map(p[0]), cy = ys.map(p[1]);
      el("circle", { cx, cy, r: 4.5, fill: s.color, stroke: "#fff", "stroke-width": 2 }, g);
      const hit = el("circle", { cx, cy, r: 12, class: "hit" }, g);
      hit.addEventListener("mousemove", (e) => showTip(`<b>${s.name}</b><br>${xLabel}: ${shortNum(p[0])}<br>${yLabel}: ${tipFmt ? tipFmt(p[1]) : fmt(p[1])}`, e.clientX, e.clientY));
      hit.addEventListener("mouseleave", hideTip);
    }
  }
}

function barChart(container, { labels, series, yLabel, idealValue, xLabel }) {
  const f = frame(container, { xLabel, yLabel });
  const yMax = Math.max(idealValue || 0, ...series.flatMap((s) => [...s.values]));
  const yt = niceTicks(0, yMax * 1.08);
  const ys = { ticks: yt, map: linScale(0, yt[yt.length - 1], f.ih, 0) };
  axes(f, { ticks: [], map: () => 0 }, ys, xLabel, yLabel);
  const g = el("g", { transform: `translate(${f.m.l} ${f.m.t})` }, f.svg);
  const band = f.iw / labels.length, gap = 2;
  const bw = Math.max(2, (band * 0.78 - gap * (series.length - 1)) / series.length);
  labels.forEach((lab, i) => {
    const x0 = i * band + (band - (bw * series.length + gap * (series.length - 1))) / 2;
    if (labels.length <= 32) el("text", { x: i * band + band / 2, y: f.ih + 16, "text-anchor": "middle" }, g).textContent = lab;
    series.forEach((s, k) => {
      const v = s.values[i], x = x0 + k * (bw + gap), y = ys.map(v), h = f.ih - y;
      const r = Math.min(4, bw / 2, h);
      el("path", { d: `M${x},${f.ih}V${y + r}a${r},${r} 0 0 1 ${r},${-r}h${bw - 2 * r}a${r},${r} 0 0 1 ${r},${r}V${f.ih}Z`, fill: s.color }, g);
      const hit = el("rect", { x: x - 1, y: Math.min(y, f.ih - 14), width: bw + 2, height: Math.max(h, 14), class: "hit" }, g);
      hit.addEventListener("mousemove", (e) => showTip(`<b>${lab}</b> · ${s.name}<br>${fmtInt(v)}${idealValue ? `<br>${fmt(v / idealValue)}× ideal` : ""}`, e.clientX, e.clientY));
      hit.addEventListener("mouseleave", hideTip);
    });
  });
  if (idealValue) {
    const y = ys.map(idealValue);
    el("line", { x1: 0, x2: f.iw, y1: y, y2: y, stroke: COLORS.ideal, "stroke-width": 1.5, "stroke-dasharray": "5 4" }, g);
  }
}

function degreeChart(container, deg) {
  const counts = new Map();
  for (const d of deg) if (d > 0) counts.set(d, (counts.get(d) || 0) + 1);
  const pts = [...counts].map(([d, c]) => [Math.log10(d), Math.log10(c)]);
  const f = frame(container, { xLabel: "degree (log)", yLabel: "vertices (log)" });
  f.m.l = 40;
  const xMax = Math.max(...pts.map((p) => p[0])), yMax = Math.max(...pts.map((p) => p[1]));
  const xt = Array.from({ length: Math.floor(xMax) + 1 }, (_, i) => i);
  const yt = Array.from({ length: Math.floor(yMax) + 1 }, (_, i) => i);
  const xs = { ticks: xt, map: linScale(0, Math.max(1, xMax), 0, f.iw) };
  const ys = { ticks: yt, map: linScale(0, Math.max(1, yMax), f.ih, 0) };
  axes(f, xs, ys, "degree", "vertices", (v) => "10" + sup(v), (v) => "10" + sup(v));
  const g = el("g", { transform: `translate(${f.m.l} ${f.m.t})` }, f.svg);
  for (const [x, y] of pts) el("circle", { cx: xs.map(x), cy: ys.map(y), r: 2.2, fill: COLORS.steal, opacity: 0.75 }, g);
}
const sup = (v) => String(v).split("").map((c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c] ?? c).join("");

/* legends from data-legend attributes */
for (const l of $$("[data-legend]")) {
  l.innerHTML = l.dataset.legend.split(",").map((k) =>
    k === "ideal" ? `<span><i class="dash"></i>${NAMES[k]}</span>` : `<span><i style="--c:${COLORS[k]}"></i>${NAMES[k]}</span>`).join("");
}

/* ------------------------------------------------------------------ */
/* Trace (logic-analyzer) renderer                                     */
/* ------------------------------------------------------------------ */
const traces = {
  static: { canvas: $("#traceStatic"), run: null },
  steal: { canvas: $("#traceSteal"), run: null },
};
const view = { tMax: 1, now: 1 };

function laneHeight(P) { return P <= 8 ? 20 : P <= 16 ? 13 : 8; }

function drawTrace(key) {
  const tr = traces[key], run = tr.run, c = tr.canvas;
  if (!run) return;
  const P = run.P, lh = laneHeight(P), padL = 34, padT = 4, padB = 16;
  const cssW = c.clientWidth, cssH = P * lh + padT + padB;
  const dpr = devicePixelRatio || 1;
  if (c.width !== Math.round(cssW * dpr) || c.height !== Math.round(cssH * dpr)) {
    c.width = Math.round(cssW * dpr); c.height = Math.round(cssH * dpr); c.style.height = cssH + "px";
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = COLORS.scrBg; ctx.fillRect(0, 0, cssW, cssH);
  const iw = cssW - padL - 8, x = (t) => padL + (t / view.tMax) * iw;
  tr.geom = { padL, padT, lh, iw, P };

  // grid + lane labels
  ctx.font = "10px Instrument Sans, system-ui, sans-serif";
  ctx.textBaseline = "middle";
  for (let w = 0; w < P; w++) {
    const y = padT + w * lh;
    ctx.fillStyle = w % 2 ? "#18202a" : COLORS.scrBg; ctx.fillRect(padL, y, iw, lh);
    if (lh >= 12 || w % 2 === 0) { ctx.fillStyle = COLORS.scrText; ctx.fillText("W" + w, 4, y + lh / 2); }
  }
  // superstep boundaries
  ctx.strokeStyle = COLORS.scrGrid; ctx.lineWidth = 1;
  for (const mk of run.log.marks) { const xx = Math.round(x(mk)) + 0.5; ctx.beginPath(); ctx.moveTo(xx, padT); ctx.lineTo(xx, padT + P * lh); ctx.stroke(); }
  // makespan end marker
  const endX = x(run.makespan);
  ctx.fillStyle = COLORS.scrText; ctx.textAlign = "center";
  ctx.fillText("end", Math.min(endX, cssW - 14), padT + P * lh + 9);
  ctx.textAlign = "left";

  // tasks up to playhead
  const now = view.now, baseCol = key === "static" ? COLORS.staticD : COLORS.stealD;
  for (let w = 0; w < P; w++) {
    const y = padT + w * lh + 2, h = lh - 4;
    for (const [t0, t1, stolen] of run.log.tasks[w]) {
      if (t0 >= now) break;
      const xa = x(t0), xb = x(Math.min(t1, now));
      ctx.fillStyle = stolen ? COLORS.stolenD : baseCol;
      ctx.fillRect(xa, y, Math.max(0.8, xb - xa - 0.6), h);
    }
  }
  // steal arrows (recent ones bright, older faint)
  const window = view.tMax * 0.04;
  ctx.lineWidth = 1.4;
  for (const [t, v, w] of run.log.steals) {
    if (t > now) break;
    const age = now - t;
    const alpha = age < window ? 1 : 0.18;
    const xx = x(t), y1 = padT + v * lh + lh / 2, y2 = padT + w * lh + lh / 2;
    ctx.strokeStyle = `rgba(242,193,78,${alpha})`; ctx.fillStyle = ctx.strokeStyle;
    ctx.beginPath(); ctx.moveTo(xx, y1); ctx.lineTo(xx, y2); ctx.stroke();
    const dir = y2 > y1 ? 1 : -1;
    ctx.beginPath(); ctx.moveTo(xx, y2); ctx.lineTo(xx - 3, y2 - 5 * dir); ctx.lineTo(xx + 3, y2 - 5 * dir); ctx.fill();
  }
  // playhead
  if (now < view.tMax) {
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1;
    const px = Math.round(x(now)) + 0.5;
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + P * lh); ctx.stroke();
  }
}

function hookTraceHover(key) {
  const tr = traces[key];
  tr.canvas.addEventListener("mousemove", (e) => {
    const run = tr.run, gm = tr.geom;
    if (!run || !gm) return;
    const r = tr.canvas.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const w = Math.floor((my - gm.padT) / gm.lh);
    if (w < 0 || w >= gm.P || mx < gm.padL) return hideTip();
    const t = ((mx - gm.padL) / gm.iw) * view.tMax;
    const tasks = run.log.tasks[w];
    let lo = 0, hi = tasks.length - 1, hit = null;
    while (lo <= hi) { const mid = (lo + hi) >> 1; if (tasks[mid][1] < t) lo = mid + 1; else if (tasks[mid][0] > t) hi = mid - 1; else { hit = tasks[mid]; break; } }
    if (!hit || hit[0] > view.now) {
      showTip(`<b>W${w}</b> idle<br>t = ${fmtInt(t)}`, e.clientX, e.clientY); return;
    }
    showTip(`<b>W${w}</b> · ${hit[2] ? "stolen task" : "own task"}<br>${fmtInt(hit[3])} edges<br>t = ${fmtInt(hit[0])} → ${fmtInt(hit[1])}`, e.clientX, e.clientY);
  });
  tr.canvas.addEventListener("mouseleave", hideTip);
}
hookTraceHover("static"); hookTraceHover("steal");

/* deque backlog at playhead */
function dequeAt(run, t) {
  return run.log.q.map((arr) => {
    let lo = 0, hi = arr.length - 1, ans = 0;
    while (lo <= hi) { const mid = (lo + hi) >> 1; if (arr[mid][0] <= t) { ans = arr[mid][1]; lo = mid + 1; } else hi = mid - 1; }
    return Math.max(0, ans);
  });
}
let dequeScaleMax = 1;
function drawDeque() {
  const s = traces.static.run, w = traces.steal.run;
  if (!s || !w) return;
  const qs = dequeAt(s, view.now), qw = dequeAt(w, view.now);
  const labels = qs.map((_, i) => "W" + i);
  const box = $("#dequeChart");
  const f = frame(box, { yLabel: "edges waiting" });
  const yt = niceTicks(0, dequeScaleMax);
  const ys = { ticks: yt, map: linScale(0, yt[yt.length - 1], f.ih, 0) };
  axes(f, { ticks: [], map: () => 0 }, ys, "", "edges waiting");
  const g = el("g", { transform: `translate(${f.m.l} ${f.m.t})` }, f.svg);
  const band = f.iw / labels.length, bw = Math.max(2, band * 0.36);
  labels.forEach((lab, i) => {
    [[qs[i], COLORS.static], [qw[i], COLORS.steal]].forEach(([v, col], k) => {
      const x = i * band + band / 2 - bw - 1 + k * (bw + 2), y = ys.map(Math.min(v, yt[yt.length - 1]));
      el("rect", { x, y, width: bw, height: f.ih - y, fill: col, rx: 2 }, g);
    });
    if (labels.length <= 16) el("text", { x: i * band + band / 2, y: f.ih + 16, "text-anchor": "middle" }, g).textContent = lab;
  });
}

function renderFrame() {
  drawTrace("static"); drawTrace("steal"); drawDeque();
  const pct = view.tMax ? Math.min(1, view.now / view.tMax) : 1;
  $("#scrub").value = Math.round(pct * 1000);
  $("#clock").textContent = `t = ${fmtInt(Math.min(view.now, view.tMax))} / ${fmtInt(view.tMax)}`;
}

/* playback */
let playing = false, lastTs = 0;
function setPlaying(on) {
  playing = on;
  $("#playBtn").textContent = on ? "❚❚" : "▶";
  $("#playBtn").setAttribute("aria-label", on ? "Pause" : "Play");
  if (on) { if (view.now >= view.tMax) view.now = 0; lastTs = performance.now(); requestAnimationFrame(tick); }
}
function tick(ts) {
  if (!playing) return;
  const dt = (ts - lastTs) / 1000; lastTs = ts;
  view.now += (view.tMax / 7) * dt * +$("#speed").value;          // ~7 s per full run at 1×
  if (view.now >= view.tMax) { view.now = view.tMax; renderFrame(); setPlaying(false); return; }
  renderFrame();
  requestAnimationFrame(tick);
}
$("#playBtn").addEventListener("click", () => setPlaying(!playing));
$("#scrub").addEventListener("input", (e) => { setPlaying(false); view.now = (e.target.value / 1000) * view.tMax; renderFrame(); });

/* ------------------------------------------------------------------ */
/* Parameters / UI wiring                                              */
/* ------------------------------------------------------------------ */
const form = $("#params");
function readParams() {
  const fd = new FormData(form), p = {};
  for (const [k, v] of fd) p[k] = ["model", "algo", "victim"].includes(k) ? v : Number(v);
  return p;
}
function syncOutputs() {
  for (const o of $$("output[data-for]")) o.textContent = Number(form.elements[o.dataset.for].value).toLocaleString();
  $$(".pr-only").forEach((e) => (e.style.display = form.elements.algo.value === "pagerank" ? "" : "none"));
}
form.addEventListener("input", syncOutputs);

let graphCache = { key: "", g: null };
function getGraph(p) {
  const key = [p.model, p.n, p.m, p.hubs, p.extra, p.seed].join("|");
  if (graphCache.key !== key) graphCache = { key, g: makeGraph(p) };
  return graphCache.g;
}

function renderGraphStats(g) {
  let maxD = 0, total = 0;
  for (const d of g.deg) { if (d > maxD) maxD = d; total += d; }
  const sorted = Float64Array.from(g.deg).sort().reverse();
  const top = Math.max(1, Math.floor(g.n / 100));
  let topSum = 0; for (let i = 0; i < top; i++) topSum += sorted[i];
  $("#graphStats").innerHTML = `
    <dt>Vertices</dt><dd>${fmtInt(g.n)}</dd>
    <dt>Edge slots</dt><dd>${fmtInt(total)}</dd>
    <dt>Max degree</dt><dd>${fmtInt(maxD)}</dd>
    <dt>Mean degree</dt><dd>${fmt(total / g.n)}</dd>
    <dt>Top 1% edge share</dt><dd>${fmt((100 * topSum) / total, 1)}%</dd>
    <dt>BFS levels</dt><dd>${g.levels.length}</dd>`;
  degreeChart($("#degreeChart"), g.deg);
}

function renderKPIs(s, w) {
  const rows = [
    ["Makespan (cost units)", s.makespan, w.makespan, 0, "low"],
    ["Speedup", s.speedup, w.speedup, 2, "high"],
    ["Efficiency", s.efficiency * 100, w.efficiency * 100, 1, "high", "%"],
    ["Busiest worker ÷ ideal", s.critRatio, w.critRatio, 2, "low"],
    ["Idle time", s.idle * 100, w.idle * 100, 1, "low", "%"],
    ["Steals", s.steals, w.steals, 0, null],
  ];
  $("#kpiTable").innerHTML = `<thead><tr><th></th><th>Static</th><th>Stealing</th></tr></thead><tbody>${rows.map(([n, a, b, d, better, unit = ""]) => {
    const wins = better === "low" ? b < a : better === "high" ? b > a : false;
    return `<tr><td>${n}</td><td>${fmt(a, d)}${unit}</td><td class="${wins ? "better" : ""}">${fmt(b, d)}${unit}</td></tr>`;
  }).join("")}</tbody>`;
}

function runSimulation() {
  setPlaying(false);
  const btn = $("#runBtn");
  btn.disabled = true; btn.textContent = "Running…";
  setTimeout(() => {
    const p = readParams();
    const g = getGraph(p);
    renderGraphStats(g);
    const s = simulateRun(g, p, false, true);
    const w = simulateRun(g, p, true, true);
    traces.static.run = s; traces.steal.run = w;
    view.tMax = Math.max(s.makespan, w.makespan) || 1;
    dequeScaleMax = Math.max(1, ...s.log.q.flat().map((x) => x[1]), ...w.log.q.flat().map((x) => x[1]));
    $("#metaStatic").textContent = `makespan ${fmtInt(s.makespan)} · speedup ${fmt(s.speedup)}×`;
    $("#metaSteal").textContent = `makespan ${fmtInt(w.makespan)} · speedup ${fmt(w.speedup)}× · ${fmtInt(w.steals)} steals`;
    renderKPIs(s, w);
    barChart($("#loadChart"), {
      labels: Array.from({ length: p.P }, (_, i) => "W" + i),
      series: [{ name: "Static", color: COLORS.static, values: s.edges }, { name: "Work stealing", color: COLORS.steal, values: w.edges }],
      yLabel: "edges", idealValue: s.total / p.P,
    });
    btn.disabled = false; btn.textContent = "Run simulation";
    if (reduceMotion) { view.now = view.tMax; renderFrame(); } else { view.now = 0; renderFrame(); setPlaying(true); }
  }, 20);
}
form.addEventListener("submit", (e) => { e.preventDefault(); runSimulation(); });
addEventListener("resize", () => { renderFrame(); if (traces.static.run) runCharts(); });
function runCharts() {
  const s = traces.static.run, w = traces.steal.run;
  barChart($("#loadChart"), {
    labels: Array.from({ length: s.P }, (_, i) => "W" + i),
    series: [{ name: "Static", color: COLORS.static, values: s.edges }, { name: "Work stealing", color: COLORS.steal, values: w.edges }],
    yLabel: "edges", idealValue: s.total / s.P,
  });
  if (graphCache.g) degreeChart($("#degreeChart"), graphCache.g.deg);
  if (sweepState.hot.length) drawHot();
  if (sweepState.p.length) drawP();
}

/* ------------------------------------------------------------------ */
/* Sweeps                                                              */
/* ------------------------------------------------------------------ */
const sweepState = { hot: [], p: [] };
function sweepTable() {
  const rows = [
    ...sweepState.hot.map((r) => ["hotspot", r.x, r.P, r.mode, r.speedup, r.eff, r.idle, r.steals]),
    ...sweepState.p.map((r) => ["workers", r.x, r.P, r.mode, r.speedup, r.eff, r.idle, r.steals]),
  ];
  $("#sweepTable").innerHTML = `<thead><tr><th>Sweep</th><th>Value</th><th>P</th><th>Mode</th><th>Speedup</th><th>Efficiency</th><th>Idle</th><th>Steals</th></tr></thead><tbody>${rows.map((r) =>
    `<tr><td>${r[0]}</td><td>${fmtInt(r[1])}</td><td>${r[2]}</td><td>${r[3]}</td><td>${fmt(r[4])}</td><td>${fmt(r[5] * 100, 1)}%</td><td>${fmt(r[6] * 100, 1)}%</td><td>${fmtInt(r[7])}</td></tr>`).join("")}</tbody>`;
}
const series2 = (rows, key) => ["static", "steal"].map((m) => ({ name: NAMES[m], color: COLORS[m], points: rows.filter((r) => r.mode === (m === "static" ? "static" : "stealing")).map((r) => [r.x, r[key]]) }));
function drawHot() {
  lineChart($("#hotChart"), { series: series2(sweepState.hot, "speedup"), xLabel: "extra edges per hub", yLabel: "speedup", tipFmt: (v) => fmt(v) + "×" });
  lineChart($("#idleChart"), { series: series2(sweepState.hot.map((r) => ({ ...r, idle: r.idle * 100 })), "idle"), xLabel: "extra edges per hub", yLabel: "idle %", tipFmt: (v) => fmt(v, 1) + "%" });
}
function drawP() {
  lineChart($("#pChart"), { series: series2(sweepState.p, "speedup"), xLabel: "workers", yLabel: "speedup", ideal: true, tipFmt: (v) => fmt(v) + "×" });
  lineChart($("#effChart"), { series: series2(sweepState.p.map((r) => ({ ...r, eff: r.eff * 100 })), "eff"), xLabel: "workers", yLabel: "efficiency %", tipFmt: (v) => fmt(v, 1) + "%" });
}
function runAsync(btn, label, fn) {
  btn.disabled = true; const old = btn.textContent; btn.textContent = label;
  setTimeout(() => { try { fn(); } finally { btn.disabled = false; btn.textContent = old; } }, 20);
}
$("#hotSweepBtn").addEventListener("click", (e) => runAsync(e.target, "Running…", () => {
  const p = readParams();
  sweepState.hot = [];
  for (const extra of [0, 1000, 2000, 4000, 8000, 12000]) {
    const g = makeGraph({ ...p, extra, hubs: extra ? p.hubs || 8 : 0 });
    for (const st of [false, true]) {
      const r = simulateRun(g, p, st, false);
      sweepState.hot.push({ x: extra, P: p.P, mode: st ? "stealing" : "static", speedup: r.speedup, eff: r.efficiency, idle: r.idle, steals: r.steals });
    }
  }
  drawHot(); sweepTable();
  $("#sweepInfo").textContent = `${p.algo.toUpperCase()} · ${fmtInt(p.n)} nodes · P = ${p.P} · ${p.hubs || 8} hubs`;
}));
$("#pSweepBtn").addEventListener("click", (e) => runAsync(e.target, "Running…", () => {
  const p = readParams();
  const g = getGraph(p);
  sweepState.p = [];
  for (const P of [1, 2, 4, 8, 16, 32]) for (const st of [false, true]) {
    const r = simulateRun(g, { ...p, P }, st, false);
    sweepState.p.push({ x: P, P, mode: st ? "stealing" : "static", speedup: r.speedup, eff: r.efficiency, idle: r.idle, steals: r.steals });
  }
  drawP(); sweepTable();
  $("#sweepInfo").textContent = `${p.algo.toUpperCase()} · ${fmtInt(p.n)} nodes · ${p.hubs} hubs × ${fmtInt(p.extra)} edges`;
}));

/* ------------------------------------------------------------------ */
/* Python results viewer                                               */
/* ------------------------------------------------------------------ */
function parseCSV(text) {
  const lines = text.trim().split(/\r?\n/);
  const head = lines.shift().split(",");
  return lines.map((l) => {
    const cells = l.split(","), o = {};
    head.forEach((h, i) => { const v = cells[i]; o[h] = v === "True" ? true : v === "False" ? false : v !== "" && !isNaN(v) ? Number(v) : v; });
    return o;
  });
}
const loaded = {};
function classify(name, rows) {
  const cols = Object.keys(rows[0] || {});
  if (cols.includes("extra_edges")) return "hotspot";
  if (cols.includes("crit_ratio") && cols.includes("wall")) return "realcpu";
  if (cols.includes("workers") && cols.includes("sim_speedup")) return "workers";
  return name;
}
function modeSeries(rows, xKey, yKey) {
  return [["static", "static"], ["steal", "stealing"]].map(([c, m]) => ({ name: NAMES[c], color: COLORS[c], points: rows.filter((r) => r.mode === m && r[yKey] != null && !Number.isNaN(r[yKey])).map((r) => [r[xKey], r[yKey]]) }));
}
function addChart(title, legend, opts) {
  const b = document.createElement("div"); b.className = "block";
  b.innerHTML = `<h3>${title}</h3><div class="legend">${legend.map((k) => k === "ideal" ? `<span><i class="dash"></i>${NAMES[k]}</span>` : `<span><i style="--c:${COLORS[k]}"></i>${NAMES[k]}</span>`).join("")}</div><div class="chart"></div>`;
  return [b, () => lineChart(b.querySelector(".chart"), opts)];
}
function addTable(title, rows, extra = "") {
  const b = document.createElement("div"); b.className = "block";
  const cols = Object.keys(rows[0]);
  b.innerHTML = `<h3>${title}${extra}</h3><div class="tablewrap"><table class="data"><thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${cols.map((c) => `<td>${typeof r[c] === "number" ? (Number.isInteger(r[c]) ? fmtInt(r[c]) : fmt(r[c], 3)) : r[c]}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  return b;
}
function renderResults() {
  const body = $("#resultsBody"); body.innerHTML = "";
  const kinds = Object.keys(loaded);
  $("#resultsEmpty").hidden = kinds.length > 0;
  const draws = [];
  const pairRow = (items) => { const r = document.createElement("div"); r.className = "row"; items.forEach(([b, d]) => { r.appendChild(b); draws.push(d); }); body.appendChild(r); };
  if (loaded.hotspot) {
    const rows = loaded.hotspot;
    for (const algo of [...new Set(rows.map((r) => r.algo))]) {
      const d = rows.filter((r) => r.algo === algo), A = algo.toUpperCase();
      const charts = [
        addChart(`${A} · simulated speedup vs hotspot`, ["static", "steal"], { series: modeSeries(d, "extra_edges", "sim_speedup"), xLabel: "extra edges per hub", yLabel: "speedup", tipFmt: (v) => fmt(v) + "×" }),
        addChart(`${A} · busiest worker ÷ ideal`, ["static", "steal"], { series: modeSeries(d, "extra_edges", "critical_path_ratio"), xLabel: "extra edges per hub", yLabel: "ratio" }),
      ];
      pairRow(charts);
      if (d.some((r) => typeof r.real_speedup === "number")) pairRow([addChart(`${A} · measured speedup, real threads`, ["static", "steal"], { series: modeSeries(d, "extra_edges", "real_speedup"), xLabel: "extra edges per hub", yLabel: "speedup", tipFmt: (v) => fmt(v) + "×" })]);
    }
    const ok = rows.every((r) => r.correct !== false);
    body.appendChild(addTable("hotspot_sweep.csv", rows, `<span class="badge ${ok ? "" : "bad"}">${ok ? "all results match sequential" : "mismatch found"}</span>`));
  }
  if (loaded.workers) {
    const rows = loaded.workers;
    pairRow([...new Set(rows.map((r) => r.algo))].map((algo) =>
      addChart(`${algo.toUpperCase()} · simulated speedup vs workers`, ["static", "steal", "ideal"], { series: modeSeries(rows.filter((r) => r.algo === algo), "workers", "sim_speedup"), xLabel: "workers", yLabel: "speedup", ideal: true, tipFmt: (v) => fmt(v) + "×" })));
    body.appendChild(addTable("worker_sweep.csv", rows));
  }
  if (loaded.realcpu) {
    const rows = loaded.realcpu;
    pairRow([addChart(`Real CPU speedup · ${rows[0].gil}`, ["static", "steal", "ideal"], { series: modeSeries(rows, "P", "speedup"), xLabel: "workers", yLabel: "speedup", ideal: true, tipFmt: (v) => fmt(v) + "×" })]);
    body.appendChild(addTable("real_cpu_bench.csv", rows));
  }
  requestAnimationFrame(() => draws.forEach((d) => d()));
  $("#resultsInfo").textContent = kinds.length ? `Loaded: ${kinds.join(", ")}` : "";
}
$("#fetchBtn").addEventListener("click", async () => {
  const names = ["hotspot_sweep.csv", "worker_sweep.csv", "real_cpu_bench.csv"];
  let n = 0;
  for (const f of names) {
    try {
      const res = await fetch(`../results/${f}`, { cache: "no-store" });
      if (!res.ok) continue;
      const rows = parseCSV(await res.text());
      if (rows.length) { loaded[classify(f, rows)] = rows; n++; }
    } catch (_) { /* file:// or missing */ }
  }
  if (!n) $("#resultsInfo").textContent = location.protocol === "file:"
    ? "Browsers block reading results/ from a file:// page. Start python -m http.server 8000 in the project folder and open localhost:8000/frontend/, or open the CSV files."
    : "No CSV files found in results/. Run the benchmark scripts first.";
  else renderResults();
});
$("#fileInput").addEventListener("change", async (e) => {
  for (const file of e.target.files) {
    const rows = parseCSV(await file.text());
    if (rows.length) loaded[classify(file.name, rows)] = rows;
  }
  renderResults();
});

/* ------------------------------------------------------------------ */
/* Tabs                                                                */
/* ------------------------------------------------------------------ */
for (const t of $$(".tab")) {
  t.addEventListener("click", () => {
    $$(".tab").forEach((b) => b.setAttribute("aria-selected", String(b === t)));
    $$(".tabpanel").forEach((p) => (p.hidden = p.id !== "tab-" + t.dataset.tab));
    hideTip();
    if (t.dataset.tab === "sim") renderFrame();
    if (t.dataset.tab === "sweeps") { if (!sweepState.hot.length) { $("#hotSweepBtn").click(); setTimeout(() => $("#pSweepBtn").click(), 60); } else { drawHot(); if (sweepState.p.length) drawP(); } }
    if (t.dataset.tab === "results" && Object.keys(loaded).length) renderResults();
  });
}

syncOutputs();
runSimulation();
