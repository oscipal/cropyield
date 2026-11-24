(function () {
const C = JSON.parse(document.getElementById('atlas-cov').textContent);
const CN = {AO:'Angola',AR:'Argentinien',AT:'Österreich',AU:'Australien',BE:'Belgien',BF:'Burkina Faso',BG:'Bulgarien',BR:'Brasilien',CN:'China',CZ:'Tschechien',DE:'Deutschland',DK:'Dänemark',EE:'Estland',EL:'Griechenland',ES:'Spanien',ET:'Äthiopien',FI:'Finnland',FR:'Frankreich',HR:'Kroatien',HU:'Ungarn',IE:'Irland',IN:'Indien',IT:'Italien',LS:'Lesotho',LT:'Litauen',LV:'Lettland',MG:'Madagaskar',ML:'Mali',MW:'Malawi',MX:'Mexiko',MZ:'Mosambik',NE:'Niger',NL:'Niederlande',PL:'Polen',PT:'Portugal',RO:'Rumänien',SE:'Schweden',SK:'Slowakei',SN:'Senegal',TD:'Tschad',US:'USA',ZA:'Südafrika',ZM:'Sambia'};
const EU = new Set(['AT','BE','BG','CZ','DE','DK','EE','EL','ES','FI','FR','HR','HU','IE','IT','LT','LV','NL','PL','PT','RO','SE','SK']);
const fmtN = (v, d = 0) => v == null ? '–' : v.toLocaleString('de-CH', {minimumFractionDigits: d, maximumFractionDigits: d});
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const hex = h => { h = h.replace('#', ''); return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)); };
const mix = (a, b, t) => { const x = hex(a), y = hex(b); return `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * t)).join(',')})`; };
function ramp(stops, t) { t = Math.max(0, Math.min(1, t)); const p = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(p)); return mix(stops[i], stops[i + 1], p - i); }

// ---- regions, decoded
const REG = C.reg.map(r => ({crop: r[0] === 'm' ? 'maize' : 'wheat', cc: r[1], id: r[2], name: r[3], n: r[4], y: r[5], t: r[6], rep: r[7],
  share: r[8], inp: !!r[9], jump: !!r[10], copy: !!r[11], mask0: !!r[12], lat: r[13], lon: r[14]}));
const GEO = {};
for (const [id, rings] of Object.entries(C.geo)) {
  GEO[id] = rings.map(d => { const out = new Float32Array(d.length); let x = 0, y = 0;
    for (let i = 0; i < d.length; i += 2) { x += d[i]; y += d[i + 1]; out[i] = x / 100; out[i + 1] = y / 100; } return out; });
}
const VIEWS = {welt: [-125, 155, -45, 62], europa: [-11, 32, 34.5, 66], suedamerika: [-76, -33, -56, 6], nordamerika: [-125, -66, 24, 50],
               afrika: [-18, 52, -36, 22], asien: [66, 155, -44, 50]};
const METRIC = {
  years: {t: 'Jahre mit Ertrag', v: r => r.n, lo: 0, hi: 22, fmt: v => fmtN(v) + ' J.', kind: 'seq'},
  yield: {t: 'Mittlerer Ertrag', v: r => r.y, lo: 0, hi: null, fmt: v => fmtN(v, 1) + ' t/ha', kind: 'seq'},
  trend: {t: 'Trend pro Jahr', v: r => r.t, lo: -3, hi: 3, fmt: v => (v > 0 ? '+' : '') + fmtN(v, 1) + ' %', kind: 'div'},
  share: {t: 'Anbauanteil der Region', v: r => r.share, lo: 0, hi: 30, fmt: v => fmtN(v, 1) + ' %', kind: 'seq'},
  issues: {t: 'Datenprobleme', kind: 'cat'}
};
const ISSUES = [['jump', 'Niveausprung', '--c-red'], ['copy', 'kopierte Werte', '--c-violet'], ['rep', '≥ 20 % Werte wie im Vorjahr', '--c-yellow'],
                ['mask0', 'Anbaumaske leer', '--c-magenta'], ['noinp', 'keine Eingangsdaten', '--faint'], ['ok', 'nichts davon', '--ok-fill']];
function issue(r) { return r.jump ? 'jump' : r.copy ? 'copy' : r.rep >= 0.2 ? 'rep' : r.mask0 ? 'mask0' : !r.inp ? 'noinp' : 'ok'; }

const st = {crop: 'maize', metric: 'years', view: 'welt'};
const cv = document.getElementById('map'), ctx = cv.getContext('2d');
let proj = null, drawn = [];
function project() {
  const [x0, x1, y0, y1] = VIEWS[st.view];
  const W = cv.clientWidth, k = Math.cos((y0 + y1) / 2 * Math.PI / 180);
  const sx = W / ((x1 - x0) * k), H = Math.min(700, Math.max(300, (y1 - y0) * sx));
  const s = Math.min(sx, H / (y1 - y0));
  const ox = (W - (x1 - x0) * k * s) / 2, oy = (H - (y1 - y0) * s) / 2;
  proj = {W, H, f: (lon, lat) => [ox + (lon - x0) * k * s, oy + (y1 - lat) * s], inv: (px, py) => [x0 + (px - ox) / (k * s), y1 - (py - oy) / s]};
}
function colorFor(r, m, hi) {
  if (m.kind === 'cat') return css(ISSUES.find(i => i[0] === issue(r))[2]);
  const v = m.v(r);
  if (v == null) return css('--line');
  if (m.kind === 'div') { const t = (v - m.lo) / (m.hi - m.lo); return t < 0.5 ? mix(css('--div-neg'), css('--div-mid'), t * 2) : mix(css('--div-mid'), css('--div-pos'), (t - 0.5) * 2); }
  return ramp([1, 2, 3, 4, 5, 6, 7].map(i => css('--ramp' + i)), (v - m.lo) / (hi - m.lo));
}
function draw() {
  project();
  const dpr = window.devicePixelRatio || 1;
  cv.width = proj.W * dpr; cv.height = proj.H * dpr; cv.style.height = proj.H + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = css('--sea'); ctx.fillRect(0, 0, proj.W, proj.H);
  ctx.strokeStyle = css('--line'); ctx.lineWidth = 0.6;
  for (let lon = -180; lon <= 180; lon += 10) { const [a] = proj.f(lon, 0); if (a < 0 || a > proj.W) continue; ctx.beginPath(); ctx.moveTo(a, 0); ctx.lineTo(a, proj.H); ctx.stroke(); }
  for (let lat = -80; lat <= 80; lat += 10) { const [, b] = proj.f(0, lat); if (b < 0 || b > proj.H) continue; ctx.beginPath(); ctx.moveTo(0, b); ctx.lineTo(proj.W, b); ctx.stroke(); }
  const m = METRIC[st.metric], rs = REG.filter(r => r.crop === st.crop);
  let hi = m.hi;
  if (hi == null && m.kind !== 'cat') { const v = rs.map(m.v).filter(x => x != null).sort((a, b) => a - b); hi = v[Math.floor(v.length * 0.98)] || 1; }
  drawn = [];
  const stroke = css('--bg');
  for (const r of rs) {
    const rings = GEO[r.id];
    const col = colorFor(r, m, hi);
    if (rings) {
      const p = new Path2D(); let bx0 = 1e9, bx1 = -1e9, by0 = 1e9, by1 = -1e9;
      for (const ring of rings) {
        for (let i = 0; i < ring.length; i += 2) {
          const [x, y] = proj.f(ring[i], ring[i + 1]);
          if (i === 0) p.moveTo(x, y); else p.lineTo(x, y);
          if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y;
        }
        p.closePath();
      }
      if (bx1 < 0 || bx0 > proj.W || by1 < 0 || by0 > proj.H) continue;
      ctx.fillStyle = col; ctx.fill(p);
      if (bx1 - bx0 > 3) { ctx.strokeStyle = stroke; ctx.lineWidth = 0.35; ctx.stroke(p); }
      drawn.push({r, p, b: [bx0, bx1, by0, by1]});
    } else if (r.lat != null) {
      const [x, y] = proj.f(r.lon, r.lat);
      if (x < 0 || x > proj.W || y < 0 || y > proj.H) continue;
      const p = new Path2D(); p.arc(x, y, 3, 0, 2 * Math.PI);
      ctx.fillStyle = col; ctx.fill(p); ctx.strokeStyle = css('--fg'); ctx.lineWidth = 0.6; ctx.stroke(p);
      drawn.push({r, p, b: [x - 4, x + 4, y - 4, y + 4]});
    }
  }
  legend(m, hi, rs);
}
function legend(m, hi, rs) {
  const el = document.getElementById('map-legend');
  if (m.kind === 'cat') {
    const n = {}; rs.forEach(r => { const k = issue(r); n[k] = (n[k] || 0) + 1; });
    el.innerHTML = ISSUES.map(([k, t, c]) => `<span><i style="background:var(${c})"></i>${t} <span class="num muted">${fmtN(n[k] || 0)}</span></span>`).join('');
    return;
  }
  const stops = m.kind === 'div' ? `var(--div-neg), var(--div-mid), var(--div-pos)` : [1, 2, 3, 4, 5, 6, 7].map(i => `var(--ramp${i})`).join(',');
  el.innerHTML = `<span class="ramp-wrap"><span class="ramp-label">${m.t}</span><span class="ramp" style="background:linear-gradient(90deg, ${stops})"></span>
    <span class="ramp-ticks"><span>${m.fmt(m.lo)}</span><span>${m.fmt((m.lo + hi) / 2)}</span><span>${m.fmt(hi)}${m.kind === 'seq' && m.hi != null ? '' : ''}</span></span></span>
    <span><i style="background:var(--line)"></i>keine Angabe</span>`;
}
// hover
const tip = document.getElementById('tip');
let raf = 0;
cv.addEventListener('mousemove', e => {
  if (raf) return;
  raf = requestAnimationFrame(() => {
    raf = 0;
    const b = cv.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
    let hit = null;
    for (let i = drawn.length - 1; i >= 0; i--) { const d = drawn[i]; if (x < d.b[0] || x > d.b[1] || y < d.b[2] || y > d.b[3]) continue; if (ctx.isPointInPath(d.p, x * (window.devicePixelRatio || 1), y * (window.devicePixelRatio || 1))) { hit = d.r; break; } }
    if (!hit) { tip.hidden = true; return; }
    const r = hit;
    const flags = [r.jump && 'Niveausprung', r.copy && 'kopierte Werte', r.rep >= 0.2 && `${Math.round(100 * r.rep)} % wie im Vorjahr`, r.mask0 && 'Anbaumaske leer', !r.inp && 'keine Eingangsdaten'].filter(Boolean);
    tip.textContent = `${r.name || r.id} (${r.id}, ${CN[r.cc] || r.cc}) · ${r.n} Jahre mit Ertrag · Ø ${fmtN(r.y, 2)} t/ha · Trend ${r.t == null ? '–' : (r.t > 0 ? '+' : '') + fmtN(r.t, 1) + ' %/Jahr'} · Anbauanteil ${r.share == null ? '–' : fmtN(r.share, 1) + ' %'}${flags.length ? ' · ' + flags.join(', ') : ''}`;
    tip.hidden = false;
    const tr = tip.getBoundingClientRect();
    let tx = e.clientX + 14, ty = e.clientY + 14;
    if (tx + tr.width > innerWidth - 8) tx = e.clientX - tr.width - 10;
    if (ty + tr.height > innerHeight - 8) ty = e.clientY - tr.height - 10;
    tip.style.left = tx + 'px'; tip.style.top = ty + 'px';
  });
});
cv.addEventListener('mouseleave', () => { tip.hidden = true; });
[['m-crop', 'crop'], ['m-metric', 'metric'], ['m-view', 'view']].forEach(([id, k]) => {
  const el = document.getElementById(id);
  el.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    el.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    st[k] = b.dataset.v; draw();
  });
});
let rt = 0;
window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(draw, 150); });
if (window.matchMedia) matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { draw(); heat(); });
new MutationObserver(() => { draw(); heat(); }).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});

// ---- heatmap group x year
const REGION_ORDER = k => EU.has(k) ? 0 : (k === 'AR' || k === 'BR') ? 1 : k === 'US' ? 2 : 3;
const groups = Object.keys(C.heat).sort((a, b) => {
  const [ca, ka] = a.split(' '), [cb, kb] = b.split(' ');
  return REGION_ORDER(ka) - REGION_ORDER(kb) || (CN[ka] || ka).localeCompare(CN[kb] || kb, 'de') || ca.localeCompare(cb);
});
function heat() {
  const Y0 = 1960, Y1 = 2024, cw = 11, ch = 13, L = 150, T = 34, R = 56;
  const W = L + (Y1 - Y0 + 1) * cw + R, H = T + groups.length * ch + 26;
  const x = y => L + (y - Y0) * cw;
  const ramp7 = [1, 2, 3, 4, 5, 6, 7].map(i => css('--ramp' + i));
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" role="img" aria-label="Meldende Regionen pro Gruppe und Jahr">`;
  s += `<rect x="${x(2002)}" y="${T - 22}" width="${(2023 - 2002 + 1) * cw}" height="${groups.length * ch + 22}" fill="var(--band)"/>`;
  s += `<text x="${x(2002) + 4}" y="${T - 10}" style="fill:var(--fg)">2002–2023: mit Eingangsdaten</text>`;
  for (let y = Y0; y <= Y1; y += 10) s += `<text x="${x(y) + cw / 2}" y="${H - 8}" text-anchor="middle">${y}</text>`;
  let prevReg = null;
  groups.forEach((g, i) => {
    const [crop, k] = g.split(' '), yy = T + i * ch, row = C.heat[g];
    const reg = REGION_ORDER(k);
    if (prevReg !== null && reg !== prevReg) s += `<line x1="0" x2="${W}" y1="${yy - 0.5}" y2="${yy - 0.5}" stroke="var(--fg)" stroke-opacity=".25"/>`;
    prevReg = reg;
    const mx = Math.max(...Object.values(row));
    s += `<text x="${L - 6}" y="${yy + ch - 3}" text-anchor="end" style="fill:var(--fg)">${crop === 'maize' ? 'Mais' : 'Weizen'} ${CN[k] || k}</text>`;
    for (const [y, n] of Object.entries(row)) {
      if (+y < Y0 || +y > Y1) continue;
      s += `<rect x="${x(+y) + 0.5}" y="${yy + 0.5}" width="${cw - 1}" height="${ch - 1}" rx="1.5" fill="${ramp(ramp7, 0.15 + 0.85 * n / mx)}" data-tip="${crop === 'maize' ? 'Mais' : 'Weizen'} ${CN[k] || k}, ${y}: ${fmtN(n)} Regionen melden (Maximum ${fmtN(mx)})"/>`;
    }
    const used = Object.entries(row).filter(([y]) => +y >= 2002 && +y <= 2023).length;
    s += `<text x="${x(Y1) + cw + 6}" y="${yy + ch - 3}">${used}/22</text>`;
  });
  s += `<text x="${x(Y1) + cw + 6}" y="${T - 10}">Jahre</text></svg>`;
  document.getElementById('heat').innerHTML = s;
}
draw(); heat();
})();
