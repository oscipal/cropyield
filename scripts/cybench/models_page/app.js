const EU = new Set(["AT","BE","BG","CZ","DE","DK","EE","EL","ES","FI","FR","HR","HU","IE","IT","LT","LV","NL","PL","PT","RO","SE","SK"]);
const NS = "http://www.w3.org/2000/svg";
const REF6 = "lstm_conv_reg_full_attn_uslope_ndvi250s_c_loc_6m";
const VIEWS = [["eu","Europa (27)"],["all","Alle (50)"],["ours","AR / BR / DE (6)"]];
const state = { ladder: "eu", runs: "eu", groups: "eu", metric: 0 };
const tip = document.getElementById("tip");

function el(tag, attrs = {}, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
function showTip(ev, html) { tip.innerHTML = html; tip.hidden = false; const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8); tip.style.left = x + "px"; tip.style.top = (ev.clientY + 14) + "px"; }
function hideTip() { tip.hidden = true; }
function seg(id, opts, key, draw, st = state) {
  const s = document.getElementById(id);
  opts.forEach(([v, lab]) => { const b = document.createElement("button"); b.type = "button"; b.textContent = lab; b.setAttribute("aria-pressed", String(st[key] === v));
    b.onclick = () => { st[key] = v; [...s.children].forEach(c => c.setAttribute("aria-pressed", String(c === b))); draw(); }; s.appendChild(b); });
}
const row = (view, run) => D.tables[view].find(r => r.run === run);
const f3 = x => (x == null || isNaN(x)) ? "–" : x.toFixed(3);

/* ---------- ladder ---------- */
const STEPS = [
  ["trend_none", "Nur Trend", "Achsenabschnitt pro Region, Steigung pro Gruppe"],
  ["ridge_c_loc", "Lineares Modell (Ridge)", "pro Gruppe, 30-Tage-Mittel der gleichen Indizes"],
  ["lstm_conv_reg_full_c_loc", "LSTM-Basis", "Faltung + LSTM + Regularisierung + Gruppengewichte"],
  ["lstm_conv_reg_full_attn_c_loc", "+ Attention-Pooling", "gewichtetes Mittel über die Saison"],
  ["lstm_conv_reg_full_attn_uslope_c_loc", "+ Region-Steigungen", "Trendsteigung pro Region, gepoolt"],
  ["lstm_conv_reg_full_attn_uslope_c_loc_6m", "dasselbe, 6 Mitglieder", "zwei Seed-Sätze gemittelt"],
  ["lstm_conv_reg_full_attn_uslope_ndvi250s_c_loc_6m", "+ 250-m-NDVI = Referenz (6 M.)", "MODIS 250 m, statische Maske"],
];
function drawLadder() {
  const svg = document.getElementById("ladder"); svg.innerHTML = "";
  const W = 900, L = 300, R = 60, rowH = 46, top = 22, H = top + STEPS.length * rowH + 26;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("width", W);
  const x = v => L + Math.max(0, v) / 0.8 * (W - L - R);
  for (let t = 0; t <= 0.8001; t += 0.1) { el("line", { x1: x(t), x2: x(t), y1: top - 6, y2: H - 22, class: "grid" }, svg);
    const tx = el("text", { x: x(t), y: H - 6, "text-anchor": "middle" }, svg); tx.textContent = t.toFixed(1); }
  STEPS.forEach(([run, lab, sub], i) => {
    const r = row(state.ladder, run); if (!r) return;
    const y0 = top + i * rowH;
    const g = el("g", {}, svg);
    el("rect", { x: 0, y: y0 - 4, width: W, height: rowH - 2, class: "hit" }, g);
    const t1 = el("text", { x: 0, y: y0 + 13, class: "lab" }, g); t1.textContent = lab;
    const t2 = el("text", { x: 0, y: y0 + 29 }, g); t2.textContent = sub.length > 40 ? sub.slice(0, 39) + "…" : sub;
    [["group", "var(--s1)", 0], ["cell", "var(--s3)", 1]].forEach(([k, c, j]) => {
      const v = r[k], yy = y0 + 4 + j * 17;
      el("path", { d: barPath(x(0), yy, x(v) - x(0), 13), fill: c }, g);
      const tv = el("text", { x: x(v) + 6, y: yy + 11, class: "val" }, g); tv.textContent = f3(v);
    });
    g.addEventListener("mousemove", ev => showTip(ev, `<b>${lab}</b><br>Gruppen-R² ${f3(r.group)} · Zellen-R² ${f3(r.cell)}<br>rRMSE ${r.rrmse} % · Skill ${r.skill} · Jahres-r ${r.yr}`));
    g.addEventListener("mouseleave", hideTip);
  });
}
function barPath(x0, y, w, h) { const rr = Math.min(4, w / 2, h / 2); if (w <= 0) return ""; // square at the baseline, rounded at the data end
  return `M${x0},${y} H${x0 + w - rr} Q${x0 + w},${y} ${x0 + w},${y + rr} V${y + h - rr} Q${x0 + w},${y + h} ${x0 + w - rr},${y + h} H${x0} Z`; }

/* ---------- runs ledger ---------- */
function drawRuns() {
  const t = document.getElementById("runs"); const v = state.runs;
  const n = v === "eu" ? 27 : v === "all" ? 50 : 6;
  let h = `<thead><tr><th class="l">Lauf</th><th class="l">Was anders ist</th><th>Gruppen-R²</th><th>Zellen-R²</th><th>Skill</th><th>Jahres-r</th><th>Gruppen-R² zur Referenz (besser / ${n})</th><th class="l">Ergebnis</th></tr></thead><tbody>`;
  let fam = null;
  D.runs.forEach(m => {
    const r = row(v, m.run); if (!r) return;
    if (m.fam !== fam) { fam = m.fam; h += `<tr class="fam"><td colspan="8">${fam}</td></tr>`; }
    const d = r.dref; const cls = d == null ? "" : d > 0.0005 ? "pos" : d < -0.0005 ? "neg" : "";
    const ds = d == null ? "–" : `<span class="${cls}">${d > 0 ? "+" : ""}${d.toFixed(3)}</span> <span class="muted">(${r.better})</span>`;
    h += `<tr class="${m.chip === "ref" ? "isref" : ""}"><td class="l run">${m.label}<code>${m.run}</code></td><td class="l what">${m.what}</td>` +
      `<td class="n">${f3(r.group)}</td><td class="n">${f3(r.cell)}</td><td class="n">${r.skill}</td><td class="n">${r.yr}</td><td class="n">${ds}</td>` +
      `<td class="l"><span class="chip ${m.chip}">${m.verdict}</span></td></tr>`;
  });
  t.innerHTML = h + "</tbody>";
}

/* ---------- per group ---------- */
const GCOLS = [["trend_none", "var(--s3)", "nur Trend"], ["ridge_c_loc", "var(--s2)", "Ridge"], [REF6, "var(--s1)", "Referenz 6M"]];
function drawGroups() {
  const svg = document.getElementById("groups"); svg.innerHTML = "";
  const rows = D.groups.filter(g => state.groups === "all" || (state.groups === "eu" ? EU.has(g.cc) : ["AR", "BR", "DE"].includes(g.cc)));
  const W = 900, L = 180, R = 20, rowH = 22, top = 26, H = top + rows.length * rowH + 10;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("width", W);
  const lo = -0.2, hi = 1.0, x = v => L + (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * (W - L - R);
  for (let t = lo; t <= hi + 1e-9; t += 0.2) { const tt = Math.round(t * 10) / 10;
    el("line", { x1: x(tt), x2: x(tt), y1: top - 8, y2: H - 6, class: tt === 0 ? "axis" : "grid" }, svg);
    const tx = el("text", { x: x(tt), y: 12, "text-anchor": "middle" }, svg); tx.textContent = tt.toFixed(1); }
  rows.forEach((g, i) => {
    const y = top + i * rowH + rowH / 2; const gg = el("g", {}, svg);
    el("rect", { x: 0, y: y - rowH / 2, width: W, height: rowH, class: "hit" }, gg);
    const lab = el("text", { x: 0, y: y + 4, class: "lab" }, gg); lab.textContent = `${g.crop === "maize" ? "Mais" : "Weizen"} ${g.cc}`;
    const sz = el("text", { x: L - 10, y: y + 4, "text-anchor": "end" }, gg); sz.textContent = g.n.toLocaleString("de-CH");
    const vals = GCOLS.map(([k]) => g[k] ? g[k][state.metric] : null);
    const ok = vals.filter(v => v != null);
    if (ok.length) el("line", { x1: x(Math.min(...ok)), x2: x(Math.max(...ok)), y1: y, y2: y, class: "link" }, gg);
    GCOLS.forEach(([k, c], j) => { const v = vals[j]; if (v == null) return;
      el("circle", { cx: x(v), cy: y, r: j === 2 ? 5.5 : 4.5, fill: c, stroke: "var(--surface)", "stroke-width": 2 }, gg); });
    const m = state.metric ? "Zellen-R²" : "Gruppen-R²";
    gg.addEventListener("mousemove", ev => showTip(ev, `<b>${g.crop === "maize" ? "Mais" : "Weizen"} ${g.cc}</b> · ${g.n.toLocaleString("de-CH")} Region-Jahre<br>${m}: Trend ${f3(vals[0])} · Ridge ${f3(vals[1])} · Referenz ${f3(vals[2])}`));
    gg.addEventListener("mouseleave", hideTip);
  });
}

seg("segLadder", VIEWS, "ladder", drawLadder);
seg("segRuns", VIEWS, "runs", drawRuns);
seg("segGroups", [["eu", "Europa"], ["ours", "AR / BR / DE"], ["all", "Alle"]], "groups", drawGroups);
seg("segMetric", [[0, "Gruppen-R²"], [1, "Zellen-R²"]], "metric", drawGroups);
drawLadder(); drawRuns(); drawGroups();

/* ---------- world map ---------- */
const MS = { model: REF6, crop: "maize", measure: "r2", view: "eu" };
const MEASURES = { r2: ["R² der Region", 1], skill: ["Skill über Trend", 0.6], delta: ["Δ R² zur Referenz 6M", 0.3] };
const VIEWSETS = { world: null, eu: [...EU], am: ["US", "MX", "BR", "AR"], af: ["AO", "BF", "ET", "LS", "MG", "ML", "MW", "MZ", "NE", "SN", "TD", "ZA", "ZM"], as: ["IN", "CN", "AU"] };
let MG = null, MV = null, ENTRIES = { maize: [], wheat: [] }, LAND = [], BOX = {}, XF = null, CAM = null, frame = 0;
const cv = document.getElementById("map"), ov = document.getElementById("mapOver");
function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }
function hex(c) { c = c.replace("#", ""); return [0, 2, 4].map(i => parseInt(c.slice(i, i + 2), 16)); }
function mix(a, b, t) { return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * t)).join(",")})`; }
function colorFor(v, lim) {
  const neg = hex(css("--div-neg")), mid = hex(css("--div-mid")), pos = hex(css("--div-pos"));
  const t = Math.max(-1, Math.min(1, v / lim));
  return t < 0 ? mix(mid, neg, -t) : mix(mid, pos, t);
}
function decode(b) { return Int8Array.from(atob(b), c => c.charCodeAt(0)); }
function pathOf(rings) { const p = new Path2D(); let b = [Infinity, Infinity, -Infinity, -Infinity];
  for (const r of rings) { for (let k = 0; k < r.length; k += 2) { const x = r[k], y = r[k + 1];
      if (k === 0) p.moveTo(x, y); else p.lineTo(x, y);
      if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (x > b[2]) b[2] = x; if (y > b[3]) b[3] = y; } p.closePath(); }
  return [p, b]; }
function initMap(g, v) {
  MG = g; MV = v;
  LAND = g.land.map(r => pathOf([r])[0]);
  const cache = {};
  v.adm.forEach((a, i) => { const rr = g.units[a]; if (!rr) return;
    const [p, b] = cache[a] || (cache[a] = pathOf(rr));
    ENTRIES[v.crop[i]].push({ i, a, cc: v.country[i], p, b }); });
  const all = [...ENTRIES.maize, ...ENTRIES.wheat];
  for (const k in VIEWSETS) { const set = VIEWSETS[k] ? new Set(VIEWSETS[k]) : null; let b = [Infinity, Infinity, -Infinity, -Infinity];
    all.forEach(e => { if (set && !set.has(e.cc)) return; b = [Math.min(b[0], e.b[0]), Math.min(b[1], e.b[1]), Math.max(b[2], e.b[2]), Math.max(b[3], e.b[3])]; });
    BOX[k] = b; }
  const sel = document.getElementById("mModel"); let fam = null, og = null;
  const META = D.runs;
  META.filter(m => MV.runs[m.run]).forEach(m => { if (m.fam !== fam) { fam = m.fam; og = document.createElement("optgroup"); og.label = fam; sel.appendChild(og); }
    const o = document.createElement("option"); o.value = m.run; o.textContent = m.label; og.appendChild(o); });
  sel.value = MS.model; sel.onchange = () => { MS.model = sel.value; drawMap(); };
  for (const r in MV.runs) { MV.runs[r].r2a = decode(MV.runs[r].r2); MV.runs[r].ska = decode(MV.runs[r].skill); }
  document.getElementById("mStatus").hidden = true;
  drawMap();
}
function valueOf(i) {
  const R = MV.runs[MS.model]; const raw = MS.measure === "skill" ? R.ska[i] : R.r2a[i];
  if (raw === -128) return null;
  if (MS.measure !== "delta") return raw / 100;
  const ref = MV.runs[REF6].r2a[i]; return ref === -128 ? null : (raw - ref) / 100;
}
function fitCam() {   // camera in CSS px: screen x = wx * s + tx, y = -wy * s + ty
  const W = cv.parentElement.clientWidth, H = Math.max(320, Math.round(W * (MS.view === "world" ? 0.5 : 0.62)));
  const b = BOX[MS.view], pad = 0.04, bw = b[2] - b[0], bh = b[3] - b[1];
  const s = Math.min(W / (bw * (1 + 2 * pad)), H / (bh * (1 + 2 * pad)));
  CAM = { s, s0: s, tx: W / 2 - (b[0] + bw / 2) * s, ty: H / 2 + (b[1] + bh / 2) * s, W, H };
}
function drawMap(refit = false) {
  if (!MV) return;
  if (!CAM || refit === true) fitCam();
  const W = CAM.W, H = CAM.H, dpr = window.devicePixelRatio || 1;
  for (const c of [cv, ov]) if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) {
    c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); c.style.height = H + "px"; }
  const s = CAM.s;
  XF = [s * dpr, -s * dpr, CAM.tx * dpr, CAM.ty * dpr];
  const x = cv.getContext("2d"); x.setTransform(1, 0, 0, 1, 0, 0); x.clearRect(0, 0, cv.width, cv.height);
  x.setTransform(XF[0], 0, 0, XF[1], XF[2], XF[3]);
  x.fillStyle = css("--land"); LAND.forEach(p => x.fill(p));
  const lim = MEASURES[MS.measure][1], nod = css("--nodata"), vs = [];
  for (const e of ENTRIES[MS.crop]) { const v = valueOf(e.i); x.fillStyle = v == null ? nod : colorFor(v, lim); x.fill(e.p);
    if (v != null) vs.push([v, EU.has(e.cc)]); }
  x.strokeStyle = css("--border"); x.lineWidth = 0.8 / s; LAND.forEach(p => x.stroke(p));
  ov.getContext("2d").clearRect(0, 0, ov.width, ov.height);
  drawLegend(lim); drawStats(vs);
}
function drawLegend(lim) {
  const n = MEASURES[MS.measure][0];
  document.getElementById("mLegend").innerHTML = `<span class="cap">${n}</span><div class="bar" style="background:linear-gradient(90deg, ${css("--div-neg")}, ${css("--div-mid")}, ${css("--div-pos")})"></div>` +
    `<div class="ticks"><span>≤ −${lim}</span><span>0</span><span>≥ +${lim}</span></div>`;
}
function med(a) { if (!a.length) return null; const s = [...a].sort((p, q) => p - q), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; }
function drawStats(vs) {
  const eu = vs.filter(v => v[1]).map(v => v[0]), all = vs.map(v => v[0]), sg = MS.measure === "delta" ? (x => (x > 0 ? "+" : "") + x.toFixed(2)) : (x => x.toFixed(2));
  const fmt = a => a.length ? sg(med(a)) : "–";
  document.getElementById("mStats").innerHTML = `<span>Median Europa <b>${fmt(eu)}</b> <span class="muted">(${eu.length} Regionen)</span></span>` +
    `<span>Median alle <b>${fmt(all)}</b> <span class="muted">(${all.length})</span></span>` +
    (MS.measure === "delta" ? `<span>besser als Referenz <b>${all.filter(v => v > 0).length}</b> / ${all.length}</span>` : "");
}
function pick(ev) {
  if (!XF) return null; const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  const px = (ev.clientX - r.left) * dpr, py = (ev.clientY - r.top) * dpr;
  const kx = (px - XF[2]) / XF[0], ky = (py - XF[3]) / XF[1];
  const x = cv.getContext("2d");
  for (const e of ENTRIES[MS.crop]) { const b = e.b; if (kx < b[0] || kx > b[2] || ky < b[1] || ky > b[3]) continue;
    if (x.isPointInPath(e.p, px, py)) return e; }
  return null;
}
let hovered = null;
cv.addEventListener("mousemove", ev => {
  if (ptrs.size) return;
  const e = pick(ev); const o = ov.getContext("2d");
  if (e !== hovered) { o.setTransform(1, 0, 0, 1, 0, 0); o.clearRect(0, 0, ov.width, ov.height);
    if (e) { o.setTransform(XF[0], 0, 0, XF[1], XF[2], XF[3]); o.strokeStyle = css("--fg"); o.lineWidth = 2 / Math.abs(XF[0]); o.stroke(e.p); }
    hovered = e; }
  if (!e) return hideTip();
  const v = valueOf(e.i), gk = `${MS.crop} ${e.cc}`, gr = MV.group[MS.model] ? MV.group[MS.model][gk] : null;
  showTip(ev, `<b>${e.a}</b> · ${MS.crop === "maize" ? "Mais" : "Weizen"} ${e.cc}<br>${MEASURES[MS.measure][0]}: ${v == null ? "zu wenige Testjahre" : (MS.measure === "delta" && v > 0 ? "+" : "") + v.toFixed(2)}` +
    (gr != null ? `<br>Gruppen-R² ${e.cc}: ${gr.toFixed(3)}` : ""));
});
cv.addEventListener("mouseleave", () => { hideTip(); ov.getContext("2d").setTransform(1, 0, 0, 1, 0, 0); ov.getContext("2d").clearRect(0, 0, ov.width, ov.height); hovered = null; });
seg("segCrop", [["maize", "Mais"], ["wheat", "Weizen"]], "crop", drawMap, MS);
seg("segMeasure", [["r2", "R² der Region"], ["skill", "Skill"], ["delta", "Δ zur Referenz"]], "measure", drawMap, MS);
seg("segView", [["eu", "Europa"], ["world", "Welt"], ["am", "Amerika"], ["af", "Afrika"], ["as", "Asien / Australien"]], "view", () => drawMap(true), MS);
let rt; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => drawMap(true), 150); });
/* zoom and pan */
function redraw() { if (!frame) frame = requestAnimationFrame(() => { frame = 0; drawMap(); }); }
function zoomAt(cx, cy, f) {
  if (!CAM) return; const k = Math.max(CAM.s0 * 0.5, Math.min(CAM.s0 * 80, CAM.s * f)), r = k / CAM.s;
  CAM.tx = cx - (cx - CAM.tx) * r; CAM.ty = cy - (cy - CAM.ty) * r; CAM.s = k; redraw();
}
const local = ev => { const r = cv.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top]; };
cv.addEventListener("wheel", ev => { ev.preventDefault(); hideTip(); const [x, y] = local(ev); zoomAt(x, y, Math.exp(-ev.deltaY * (ev.deltaMode ? 0.05 : 0.0015))); }, { passive: false });
cv.addEventListener("dblclick", ev => { const [x, y] = local(ev); zoomAt(x, y, 2); });
const ptrs = new Map(); let dragged = false;
cv.addEventListener("pointerdown", ev => { cv.setPointerCapture(ev.pointerId); ptrs.set(ev.pointerId, local(ev)); dragged = false; cv.classList.add("dragging"); });
cv.addEventListener("pointermove", ev => {
  if (!ptrs.has(ev.pointerId) || !CAM) return;
  const now = local(ev), prev = ptrs.get(ev.pointerId);
  if (ptrs.size === 1) { CAM.tx += now[0] - prev[0]; CAM.ty += now[1] - prev[1]; }
  else if (ptrs.size === 2) {
    const other = [...ptrs.entries()].find(([id]) => id !== ev.pointerId)[1];
    const d0 = Math.hypot(prev[0] - other[0], prev[1] - other[1]), d1 = Math.hypot(now[0] - other[0], now[1] - other[1]);
    CAM.tx += (now[0] - prev[0]) / 2; CAM.ty += (now[1] - prev[1]) / 2;
    if (d0 > 0) { const mx = (now[0] + other[0]) / 2, my = (now[1] + other[1]) / 2; ptrs.set(ev.pointerId, now); zoomAt(mx, my, d1 / d0); }
  }
  if (Math.abs(now[0] - prev[0]) + Math.abs(now[1] - prev[1]) > 0) { dragged = true; hideTip(); }
  ptrs.set(ev.pointerId, now); redraw();
});
const endPtr = ev => { ptrs.delete(ev.pointerId); if (!ptrs.size) cv.classList.remove("dragging"); };
cv.addEventListener("pointerup", endPtr); cv.addEventListener("pointercancel", endPtr);
const centre = () => [CAM.W / 2, CAM.H / 2];
document.getElementById("zIn").onclick = () => CAM && zoomAt(...centre(), 1.6);
document.getElementById("zOut").onclick = () => CAM && zoomAt(...centre(), 1 / 1.6);
document.getElementById("zReset").onclick = () => drawMap(true);
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => drawMap());
new MutationObserver(() => drawMap()).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
Promise.all([fetch("map_geo.json").then(r => r.json()), fetch("map_vals.json").then(r => r.json())])
  .then(([g, v]) => initMap(g, v))
  .catch(() => { document.getElementById("mStatus").textContent = "Die Kartendaten konnten nicht geladen werden. Seite neu laden."; });
