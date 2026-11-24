(function () {
const D = JSON.parse(document.getElementById('atlas-data').textContent);
const G = D.groups;
const CN = {AO:'Angola',AR:'Argentinien',AT:'Österreich',AU:'Australien',BE:'Belgien',BF:'Burkina Faso',BG:'Bulgarien',BR:'Brasilien',CN:'China',CZ:'Tschechien',DE:'Deutschland',DK:'Dänemark',EE:'Estland',EL:'Griechenland',ES:'Spanien',ET:'Äthiopien',FI:'Finnland',FR:'Frankreich',HR:'Kroatien',HU:'Ungarn',IE:'Irland',IN:'Indien',IT:'Italien',LS:'Lesotho',LT:'Litauen',LV:'Lettland',MG:'Madagaskar',ML:'Mali',MW:'Malawi',MX:'Mexiko',MZ:'Mosambik',NE:'Niger',NL:'Niederlande',PL:'Polen',PT:'Portugal',RO:'Rumänien',SE:'Schweden',SK:'Slowakei',SN:'Senegal',TD:'Tschad',US:'USA',ZA:'Südafrika',ZM:'Sambia'};
const CROP = {maize: 'Mais', wheat: 'Weizen'};
const ST = {'shifted': ['shifted', 'verschoben'], 'unclear': ['unclear', 'unklar'], 'likely aligned': ['likely', 'wahrscheinlich richtig'],
            'aligned': ['aligned', 'richtig'], 'too few': ['few', 'zu wenig Daten']};
const ORDER = ['shifted', 'unclear', 'likely aligned', 'aligned', 'too few'];
const OV = {'likely data error': ['shifted', 'wahrscheinlich Datenfehler'], 'conflict': ['unclear', 'Widerspruch'],
            'open': ['few', 'offen'], 'real': ['aligned', 'echt']};
const SEASON = {'explained': 'erklärt', 'partly': 'teilweise', 'not explained': 'nicht erklärt', 'no season data': 'keine Daten'};
const CAUSE = {
  'maize BR': ['Einlesefehler', 'IBGE-Tabelle 1612 gibt mit „Ano“ das Erntejahr an. CY-Bench liest es als Aussaatjahr (Oktober) und setzt die Ernte in den Juni des Folgejahres. In der Datei ist bei allen 230 602 Zeilen planting_year = harvest_year − 1. Weizen aus derselben Tabelle ist richtig eingelesen.'],
  'wheat AR': ['Einlesefehler', 'Aus der Kampagne „2023/24“ wird harvest_year 2024, bei allen 13 028 Zeilen, genau wie bei Mais. Für Mais stimmt das (Ernte März–Juli des zweiten Jahres), für Weizen nicht: Er wird im November und Dezember des ersten Jahres geerntet, so steht es auch im README der Quelle.'],
  'wheat AU': ['Wahrscheinlich Jahresbezeichnung der Quelle', 'ABARES „Year“ wird ohne Versatz als harvest_year übernommen; ABARES-Saisons laufen über zwei Jahre. Außerdem ist der Ertrag Produktion ÷ Aussaatfläche statt ÷ Erntefläche, und die Produktion steht in Kilotonnen.'],
  'wheat IN': ['Wahrscheinlich Jahresbezeichnung der Quelle', 'ICRISAT „Year“ wird als Erntejahr angenommen; der CY-Bench-Code vermerkt, dass das in der Dokumentation nicht angegeben ist. Indien zählt nach Agrarjahr Juli–Juni, Rabi-Weizen wird im März–Mai des zweiten Jahres geerntet. FAOSTAT führt ihn unter dem Erntejahr.'],
  'maize IN': ['Kein Shift', 'Satellit und Wetter deuteten schwach auf −1, FAOSTAT zeigt eindeutig 0: Indischer Mais ist überwiegend Kharif, im Herbst desselben Jahres geerntet. Das Agrarjahr betrifft also nur den Weizen.'],
  'maize PT': ['Bisheriger Shift falsch', 'CY-Bench stimmt beim Versatz 0 in allen Jahren exakt mit FAOSTAT überein. Der bisher angewandte Shift +1 stammte aus einem schwachen NDVI-Signal bei nur 90 Region-Jahren und verschiebt die Erträge um ein Jahr.'],
  'maize LS': ['Ursache unbekannt', 'FEWS-NET-Datei, der Harmonisierungscode ist nicht veröffentlicht; Südafrika aus derselben Datei ist richtig. Satellit und Wetter waren uneinig, FAOSTAT bestätigt den bisherigen Shift −1.'],
};
const key = g => g.crop + ' ' + g.cc;
const name = g => CROP[g.crop] + ' ' + (CN[g.cc] || g.cc);
const fmtN = (v, d = 0) => v == null ? '–' : v.toLocaleString('de-CH', {minimumFractionDigits: d, maximumFractionDigits: d});
const sgn = v => (v > 0 ? '+' : v < 0 ? '−' : '±') + Math.abs(v);
const pct = (v, d = 1) => v == null ? '–' : fmtN(100 * v, d) + ' %';
const spct = (v, d = 0) => v == null ? '–' : (v > 0.0005 ? '+' : v < -0.0005 ? '−' : '') + fmtN(Math.abs(100 * v), d) + ' %';
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const chip = s => `<span class="chip ${ST[s][0]}">${ST[s][1]}</span>`;
const ochip = v => `<span class="chip ${OV[v][0]}">${OV[v][1]}</span>`;
const shiftWord = s => s > 0 ? 'CY-Bench ein Jahr zu spät' : s < 0 ? 'CY-Bench ein Jahr zu früh' : 'Jahr stimmt';
const hintDe = h => h.split('; ').filter(Boolean).map(t => t
  .replace(/^only (\d+)% of the usual units report$/, 'nur $1 % der üblichen Regionen melden')
  .replace(/^(\d+)% of the usual units report$/, '$1 % der üblichen Regionen melden')
  .replace(/^only (\d+)% of the units move the same way$/, 'nur $1 % der Regionen bewegen sich gleich')
  .replace(/^(\d+)% of the values repeat the year before$/, '$1 % der Werte wie im Vorjahr')).join('; ');

// final result per group: FAOSTAT where its lag is clear, else satellite + weather (09)
G.forEach(g => {
  g.final = g.fao ? g.fao.final : (g.status === 'shifted' ? g.shift : 0);
  g.fstatus = g.final !== 0 ? 'shifted' : (g.fao && g.fao.clear ? 'aligned' : (g.status === 'shifted' ? 'unclear' : g.status));
  g.nerr = g.odd.filter(o => o.verdict === 'likely data error').length;
});

// ---------------------------------------------------------------- facts and distribution
const cnt = s => G.filter(g => g.fstatus === s).length;
const ry = G.reduce((a, g) => a + (g.ry || 0), 0);
const allOdd = G.flatMap(g => g.odd.map(o => Object.assign({g}, o)));
document.getElementById('facts').innerHTML = [
  [G.length, 'Kultur-×-Land-Gruppen mit Erträgen > 0'],
  [fmtN(ry), 'Region-Jahre mit Ertrag, 2002–2023'],
  [cnt('shifted'), 'Gruppen mit verschobenem Erntejahr, durch FAOSTAT bestätigt'],
  [G.filter(g => g.final !== g.in_use).length, 'bisherige Shifts falsch oder fehlend (Portugal Mais, Indien Weizen)'],
  [allOdd.length, 'auffällige Jahre, davon ' + allOdd.filter(o => o.verdict === 'likely data error').length + ' wahrscheinlich Datenfehler']
].map(([b, s]) => `<div class="fact"><b>${b}</b><span>${s}</span></div>`).join('');

const DCOL = {'shifted': ['--st-shift-bg', '--st-shift'], 'unclear': ['--st-unclear-bg', '--st-unclear'], 'likely aligned': ['--st-likely-bg', '--st-likely'],
              'aligned': ['--st-ok-bg', '--st-ok'], 'too few': ['--st-few-bg', '--st-few']};
document.getElementById('dist').innerHTML =
  `<div class="dist-bar" role="img" aria-label="Verteilung der Ergebnisse">` + ORDER.filter(s => cnt(s)).map(s =>
    `<div style="flex:${cnt(s)} 1 0;background:var(${DCOL[s][0]});color:var(${DCOL[s][1]})" data-tip="${ST[s][1]}: ${cnt(s)} Gruppen">${cnt(s)}</div>`).join('') +
  `</div><div class="dist-legend">` + ORDER.filter(s => cnt(s)).map(s => `${chip(s)}<span class="small muted" style="margin-left:-8px">${cnt(s)}</span>`).join('') + `</div>`;

// ---------------------------------------------------------------- charts
const SER = [['all', 'alle Indikatoren', '--s1'], ['ndvi', 'nur NDVI', '--s3'], ['wx', 'nur Wetter', '--s2']];
const LAGNAME = {'-2': '−2', '-1': '−1 Vorjahr', '0': '0 gleiches Jahr', '1': '+1 Folgejahr', '2': '+2'};
function niceMax(v) { const s = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1]; return s.find(x => x >= v) || 1; }
function barPath(x, y0, w, h, r) {
  r = Math.min(r, w / 2, h); const y = y0 - h;
  return `M${x},${y0}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y0}Z`;
}
function lagChart(g, lags) {
  const W = 320, H = 150, L = 34, R = 6, T = 10, B = 30;
  const vals = lags.flatMap(l => SER.map(s => (g.lags[l] || {})[s[0]] || 0));
  const ymax = niceMax(Math.max(...vals, 0.01));
  const cw = (W - L - R) / lags.length, bw = Math.min(16, (cw - 14) / 3);
  const y = v => T + (H - T - B) * (1 - v / ymax);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" role="img" aria-label="R² nach Versatz">`;
  [0, ymax / 2, ymax].forEach(t => { s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 5}" y="${y(t) + 3}" text-anchor="end">${t.toFixed(2)}</text>`; });
  lags.forEach((l, i) => {
    const x0 = L + i * cw + (cw - 3 * bw - 4) / 2;
    SER.forEach((se, j) => {
      const v = (g.lags[l] || {})[se[0]];
      if (v == null) return;
      const h = Math.max(0.5, (H - T - B) * v / ymax);
      s += `<path d="${barPath(x0 + j * (bw + 2), y(0), bw, h, 3)}" fill="var(${se[2]})" data-tip="Versatz ${LAGNAME[l]} · ${se[1]}: R² ${v.toFixed(3)}"/>`;
    });
    const hl = Number(l) === -g.final;
    s += `<text x="${L + i * cw + cw / 2}" y="${H - B + 14}" text-anchor="middle" style="${hl ? 'fill:var(--fg);font-weight:500' : ''}">${LAGNAME[l].split(' ')[0]}</text>`;
    if (lags.length <= 3) s += `<text x="${L + i * cw + cw / 2}" y="${H - B + 25}" text-anchor="middle">${(LAGNAME[l].split(' ').slice(1).join(' ')) || ''}</text>`;
  });
  s += `<line class="axis" x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}"/></svg>`;
  return s + `<div class="legend">${SER.map(se => `<span><i style="background:var(${se[2]})"></i>${se[1]}</span>`).join('')}</div>`;
}
function seriesChart(g) {
  const pts = g.series.filter(p => p.y >= 2002 && p.y <= 2023);
  if (!pts.length) return '<p class="muted">Keine Jahre mit Erträgen.</p>';
  const fao = g.fao_series || [];
  const W = 420, H = 190, L = 36, R = 10, T = 12, B = 22, HB = 44;
  const x0 = 2002, x1 = 2023;
  const all = pts.flatMap(p => [p.i, p.w]).concat(fao.map(p => p.v)).filter(v => v != null);
  let lo = Math.min(...all), hi = Math.max(...all);
  const pad = (hi - lo) * 0.12 || 0.5; lo = Math.max(0, lo - pad); hi = hi + pad;
  const step = [0.25, 0.5, 1, 2, 5].find(st => (hi - lo) / st <= 5) || 5;
  const t0 = Math.ceil(lo / step) * step;
  const x = v => L + (W - L - R) * (v - x0) / (x1 - x0);
  const y = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  let s = `<svg viewBox="0 0 ${W} ${H + HB}" width="${W}" role="img" aria-label="Ertragsreihe in t/ha">`;
  for (let t = t0; t <= hi + 1e-9; t += step) s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 5}" y="${y(t) + 3}" text-anchor="end">${fmtN(t, step < 1 ? 2 : 0)}</text>`;
  [2002, 2007, 2012, 2017, 2022].forEach(t => { s += `<text x="${x(t)}" y="${H - B + 14}" text-anchor="middle">${t}</text>`; });
  const line = (arr, k, col, w, dash) => {
    let d = '', pen = false, prev = null;
    arr.forEach(p => { if (p[k] == null || (prev != null && p.y !== prev + 1)) pen = false; if (p[k] == null) { prev = p.y; return; }
      d += (pen ? 'L' : 'M') + x(p.y).toFixed(1) + ',' + y(p[k]).toFixed(1); pen = true; prev = p.y; });
    return `<path d="${d}" fill="none" stroke="var(${col})" stroke-width="${w}" ${dash ? `stroke-dasharray="${dash}"` : ''} stroke-linejoin="round"/>`;
  };
  s += line(fao, 'v', '--s3', 2, '1 3') + line(pts, 'w', '--s2', 1.5, '4 3') + line(pts, 'i', '--s1', 2, '');
  g.odd.forEach(o => {
    const p = pts.find(q => q.y === o.y);
    if (!p || p.i == null) return;
    const c = {'likely data error': '--st-shift', 'conflict': '--st-unclear', 'open': '--st-few', 'real': '--st-ok'}[o.verdict];
    s += `<circle cx="${x(o.y)}" cy="${y(p.i)}" r="6" fill="none" stroke="var(${c})" stroke-width="2.5" data-tip="${o.y}: ${spct(o.pct)} gegenüber Trend · ${OV[o.verdict][1]}"/>`;
  });
  const nmax = Math.max(...pts.map(p => p.n));
  const yb = H + HB - 4, bh = HB - 14, bw = (W - L - R) / (x1 - x0 + 1) - 2;
  s += `<text x="${L - 5}" y="${yb - bh + 6}" text-anchor="end">${fmtN(nmax)}</text><text x="${L - 5}" y="${yb}" text-anchor="end">0</text>`;
  pts.forEach(p => { const h = Math.max(1, bh * p.n / nmax); s += `<path d="${barPath(x(p.y) - bw / 2, yb, bw, h, 2)}" fill="var(--faint)" opacity="0.55"/>`; });
  const fv = Object.fromEntries(fao.map(p => [p.y, p]));
  for (let yr = x0; yr <= x1; yr++) {
    const p = pts.find(q => q.y === yr), f = fv[yr];
    if (!p && !f) continue;
    s += `<rect x="${x(yr) - (W - L - R) / (x1 - x0) / 2}" y="${T}" width="${(W - L - R) / (x1 - x0)}" height="${H + HB - T}" fill="transparent" data-tip="${yr}: Index ${p && p.i != null ? fmtN(p.i, 2) + ' t/ha' : '–'} · Landesmittel ${p && p.w != null ? fmtN(p.w, 2) + ' t/ha' : '–'} · FAOSTAT ${f ? fmtN(f.v, 2) + ' t/ha' + (f.flag && f.flag !== 'A' ? ' (Flag ' + f.flag + ')' : '') : '–'} · ${p ? fmtN(p.n) : 0} Regionen melden"/>`;
  }
  s += `</svg><div class="legend"><span><i style="background:var(--s1)"></i>Index, abdeckungsbereinigt</span><span><i style="background:var(--s2)"></i>Landesmittel CY-Bench</span><span><i style="background:var(--s3)"></i>FAOSTAT</span><span><i style="background:var(--faint);opacity:.55"></i>meldende Regionen</span></div>`;
  return s;
}
function yearStrip(g) {
  if (!g.years || !g.years.length) return '';
  const W = 420, rowH = 16, L = 64, T = 4, H = T + 3 * rowH + 18;
  const ys = g.years.map(q => q.H), x0 = Math.min(...ys), x1 = Math.max(...ys);
  const x = v => L + (W - L - 10) * (x1 === x0 ? 0.5 : (v - x0) / (x1 - x0));
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" role="img" aria-label="Bester Versatz pro Jahr">`;
  ['−1 Vorjahr', '0 gleich', '+1 Folgej.'].forEach((t, i) => { s += `<text x="${L - 8}" y="${T + i * rowH + rowH / 2 + 3}" text-anchor="end">${t}</text><line class="grid" x1="${L}" x2="${W - 10}" y1="${T + i * rowH + rowH / 2}" y2="${T + i * rowH + rowH / 2}"/>`; });
  g.years.forEach(q => {
    const r = q.r.map(v => v == null ? -9 : v), bi = r.indexOf(Math.max(...r));
    s += `<circle cx="${x(q.H)}" cy="${T + bi * rowH + rowH / 2}" r="4.5" fill="var(--s1)" data-tip="CY-Bench-Jahr ${q.H}: r über die Regionen ${q.r.map((v, i) => ['−1', '0', '+1'][i] + ' ' + (v == null ? '–' : v.toFixed(2))).join(' · ')}"/>`;
  });
  [x0, x1].forEach(t => { s += `<text x="${x(t)}" y="${H - 3}" text-anchor="middle">${t}</text>`; });
  return s + '</svg>';
}

// ---------------------------------------------------------------- evidence blocks
function faoLine(g) {
  const f = g.fao;
  if (!f) return 'kein Vergleich';
  if (f.how === 'exact') return `gleiche Zahl bei Versatz ${sgn(-f.shift)} in ${fmtN(100 * f.same[String(-f.shift)])} % der Jahre`;
  return `Jahresänderungen passen bei Versatz ${sgn(-f.shift)} (r ${fmtN(f.r[String(-f.shift)], 2)})${f.clear ? '' : ', nicht eindeutig'}`;
}
function evidence(g) {
  let s = `<dl class="ev"><dt>FAOSTAT</dt><dd>${faoLine(g)}</dd>`;
  if (g.status !== 'too few') s += `
    <dt>Satellit + Wetter</dt><dd>bester Versatz ${sgn(g.lag_all)}</dd>
    <dt>nur NDVI</dt><dd>${sgn(g.lag_sat)}</dd>
    <dt>nur Wetter</dt><dd>${sgn(g.lag_wx)}</dd>
    <dt>Jahre dafür</dt><dd>${g.yrs[1] ? g.yrs[0] + ' von ' + g.yrs[1] : '–'}</dd>
    ${g.adm[1] >= 2 ? `<dt>Teilregionen dafür</dt><dd>${g.adm[0]} von ${g.adm[1]}</dd>` : ''}
    <dt>Region-Jahre</dt><dd>${fmtN(g.n)}</dd>`;
  else s += `<dt>Satellit + Wetter</dt><dd>zu wenig Region-Jahre</dd>`;
  return s + '</dl>';
}
const causeHtml = g => { const c = CAUSE[key(g)]; return c ? `<p class="cause"><b>${c[0]}.</b> ${c[1]}</p>` : ''; };
const shiftLine = g => `<div class="shiftline">Shift ${sgn(g.final)} · ${shiftWord(g.final)} · bisher ${sgn(g.in_use)}</div>`;
function card(g) {
  return `<article class="card"><div class="card-head"><h3>${name(g)}</h3>${chip(g.fstatus)}</div>${shiftLine(g)}
    ${g.lags ? lagChart(g, ['-1', '0', '1']) : ''}${evidence(g)}${causeHtml(g)}</article>`;
}
const FIRST = ['maize BR', 'wheat AR', 'wheat AU', 'wheat IN', 'maize LS'];
const shifted = G.filter(g => g.final !== 0).sort((a, b) => FIRST.indexOf(key(a)) - FIRST.indexOf(key(b)));
const wrong = G.filter(g => g.final === 0 && g.in_use !== 0);
const disagree = G.filter(g => g.final === 0 && g.in_use === 0 && (g.status === 'shifted' || g.status === 'unclear'));
document.getElementById('cards').outerHTML =
  `<h3>Verschoben</h3><div class="cards">${shifted.map(card).join('')}</div>` +
  `<h3>Bisheriger Shift falsch</h3><div class="cards">${wrong.map(card).join('')}</div>` +
  `<h3>Satellit und Wetter deuteten auf einen Shift, FAOSTAT nicht</h3>
   <p class="small muted">Bei diesen Gruppen war das Satelliten- und Wettersignal schwach oder klein. FAOSTAT zeigt bei allen das gleiche Jahr; sie bleiben unverschoben.</p>
   <div class="ledger"><table class="mini"><thead><tr><th class="l">Gruppe</th><th class="l">Satellit + Wetter</th><th class="l">FAOSTAT</th><th>Region-Jahre im Test</th></tr></thead><tbody>` +
  disagree.map(g => `<tr><td class="l name">${name(g)}</td><td class="l">${chip(g.status)} bester Versatz ${sgn(g.lag_all)}</td><td class="l">${faoLine(g)}</td><td class="n">${fmtN(g.n)}</td></tr>`).join('') +
  `</tbody></table></div>`;

// ---------------------------------------------------------------- odd years
const oddRow = o => `<tr><td class="l name">${name(o.g)}</td><td class="n">${o.y}</td><td class="n">${spct(o.pct)}</td><td class="l">${SEASON[o.check]}</td>
  <td class="n">${spct(o.fa)}</td><td class="n">${spct(o.diff)}</td><td class="l">${ochip(o.verdict)}</td><td class="l small">${esc(hintDe(o.hints)) || '–'}</td></tr>`;
const oddHead = `<thead><tr><th class="l">Gruppe</th><th>Jahr</th><th>CY-Bench gegen Trend</th><th class="l">NDVI + Wetter</th><th>FAOSTAT gegen Trend</th><th>CY-Bench − FAOSTAT</th><th class="l">Ergebnis</th><th class="l">Hinweise</th></tr></thead>`;
const vo = {'likely data error': 0, 'conflict': 1, 'open': 2, 'real': 3};
const sus = allOdd.filter(o => o.verdict !== 'real').sort((a, b) => vo[a.verdict] - vo[b.verdict] || a.y - b.y);
const real = allOdd.filter(o => o.verdict === 'real').sort((a, b) => a.pct - b.pct);
document.getElementById('odd').innerHTML =
  `<div class="ledger"><table class="mini">${oddHead}<tbody>${sus.map(oddRow).join('')}</tbody></table></div>
   <details><summary>${real.length} echte Ernteausfälle und Rekordjahre anzeigen</summary>
   <div class="ledger" style="margin-top:10px"><table class="mini">${oddHead}<tbody>${real.map(oddRow).join('')}</tbody></table></div></details>`;

// ---------------------------------------------------------------- table
const share = (n, g) => n == null || !g.ry ? null : n / g.ry;
const HEAT = [
  ['grid', '0.1-Raster', g => g.f.grid, 1.0, 'pct'], ['rep', 'Wieder­holt', g => g.f.rep, 0.15, 'pct'],
  ['copy', 'Kopiert', g => g.f.copy, 0.1, 'pct'], ['jump', 'Sprung', g => g.f.jump, 0.15, 'pct'],
  ['short', '< 5 Jahre', g => g.f.short, 0.05, 'pct'], ['mask', 'Maske leer', g => g.f.mask, 0.2, 'pct'],
  ['removed', 'Entfernt', g => share(g.f.removed, g), 0.03, 'n', g => g.f.removed], ['zeros', 'Nullen', g => share(g.f.zeros, g), 0.05, 'n', g => g.f.zeros]
];
const COLS = [
  {k: 'name', t: 'Gruppe', l: 1, sticky: 1, v: g => name(g), r: g => `<td class="l sticky name">${name(g)}<small>${g.crop} ${g.cc} · ${g.region}</small></td>`},
  {k: 'status', t: 'Erntejahr', l: 1, v: g => ORDER.indexOf(g.fstatus), r: g => `<td class="l">${chip(g.fstatus)}</td>`},
  {k: 'shift', t: 'Shift richtig / bisher', v: g => g.final * 10 + g.in_use, r: g => `<td class="n${g.final !== g.in_use ? ' neg' : ''}">${sgn(g.final)} / ${sgn(g.in_use)}</td>`},
  {k: 'regions', t: 'Regionen', v: g => g.regions, r: g => `<td class="n">${fmtN(g.regions)}</td>`},
  {k: 'years', t: 'Jahre', v: g => g.first, r: g => `<td class="n">${g.first ? g.first + '–' + String(g.last).slice(2) : '–'}</td>`},
  {k: 'ry', t: 'Region-Jahre', v: g => g.ry, r: g => `<td class="n">${fmtN(g.ry)}</td>`},
  {k: 'yield', t: 'Ertrag t/ha', v: g => g.yield, r: g => `<td class="n">${fmtN(g.yield, 2)}</td>`},
  {k: 'trend', t: 'Trend %/Jahr', v: g => g.trend, r: g => `<td class="n">${g.trend == null ? '–' : (g.trend >= 0.05 ? '+' : g.trend <= -0.05 ? '−' : '') + fmtN(Math.abs(g.trend), 1)}</td>`},
  {k: 'cv', t: 'Schwan­kung %', v: g => g.cv, r: g => `<td class="n">${fmtN(g.cv, 1)}</td>`},
  {k: 'worst', t: 'Schlechtestes Jahr', v: g => g.worst_pct, r: g => `<td class="n">${g.worst ? g.worst + ' <span class="neg">−' + Math.abs(g.worst_pct) + ' %</span>' : '–'}</td>`},
  {k: 'cov', t: 'Anteil an FAOSTAT-Produktion', v: g => g.fao ? g.fao.coverage : null, r: g => `<td class="n">${g.fao && g.fao.coverage != null ? fmtN(100 * g.fao.coverage) + ' %' : '–'}</td>`},
  {k: 'lvl', t: 'Ertrag vs FAOSTAT', v: g => g.fao ? g.fao.level : null, r: g => `<td class="n${g.fao && Math.abs(g.fao.level) > 0.15 ? ' neg' : ''}">${g.fao ? spct(g.fao.level) : '–'}</td>`},
  {k: 'odd', t: 'Auffällige Jahre (Fehler)', v: g => g.odd.length + 10 * g.nerr, r: g => `<td class="n">${g.odd.length ? g.odd.length + (g.nerr ? ` <span class="neg">(${g.nerr})</span>` : '') : '–'}</td>`},
  ...HEAT.map(([k, t, f, cap, kind, raw]) => ({k, t, heat: 1, v: g => f(g) ?? -1, r: g => {
    const v = f(g); const p = v == null ? 0 : Math.round(85 * Math.min(1, v / cap));
    const txt = kind === 'pct' ? (v == null ? '–' : v === 0 ? '0' : pct(v)) : (raw(g) == null ? '–' : fmtN(raw(g)));
    const style = p > 0 ? `background:color-mix(in oklab, var(--heat) ${p}%, var(--surface));${p > 48 ? 'color:var(--on-heat)' : ''}` : '';
    return `<td class="heat${!v ? ' zero' : ''}" style="${style}" data-tip="${t.replace('­', '')}: ${kind === 'pct' ? pct(v) + ' der Region-Jahre' : fmtN(raw(g)) + ' Werte (' + pct(v) + ' der Region-Jahre im Modell)'}">${txt}</td>`;
  }}))
];
const state = {crop: 'all', region: 'all', status: 'all', sort: 'ry', dir: -1, open: new Set()};
const thead = document.querySelector('#tbl thead'), tbody = document.querySelector('#tbl tbody');
function head() {
  const nh = COLS.findIndex(c => c.heat);
  thead.innerHTML = `<tr><th class="grp sticky"></th><th class="grp" colspan="${nh - 1}"></th><th class="grp" colspan="${COLS.length - nh}">Datenfehler: Anteil der Region-Jahre bzw. Anzahl</th></tr><tr>` +
    COLS.map(c => `<th class="${c.l ? 'l' : ''}${c.sticky ? ' sticky' : ''}" ${state.sort === c.k ? `aria-sort="${state.dir > 0 ? 'ascending' : 'descending'}"` : ''}><button data-k="${c.k}">${c.t}</button></th>`).join('') + '</tr>';
}
function detail(g) {
  const lags = g.lags ? ['-2', '-1', '0', '1', '2'].filter(l => g.lags[l]) : [];
  const odd = g.odd.length ? `<p class="small"><b>Auffällige Jahre:</b> ${g.odd.map(o => `${o.y} (${spct(o.pct)}, ${OV[o.verdict][1]})`).join(', ')}.</p>` : '';
  return `<tr class="detail"><td colspan="${COLS.length}"><div class="sheet">
    <div class="panel"><h4>Ertragsreihe</h4>${seriesChart(g)}
      <p class="muted">CY-Bench auf der bisher verwendeten Jahresachse, FAOSTAT auf seinem Erntejahr: Liegen die Linien um ein Jahr versetzt, ist der bisherige Shift falsch. Ringe: auffällige Jahre. ${g.prod == null ? 'Produktion und Fläche sind in der Datei nicht angegeben.' : `Mittlere Produktion ${fmtN(g.prod)} ${g.fao && g.fao.kt ? 'Mt' : 'kt'}, Fläche ${fmtN(g.area)} ${g.fao && g.fao.kt ? 'Mha' : 'kha'} (${g.area_basis}).`} Median der Anbaufläche pro Region ${fmtN(g.crop_km2)} km².</p>${odd}</div>
    <div class="panel"><h4>Satellit und Wetter nach Versatz</h4>${g.status === 'too few' ? '<p class="muted">Zu wenig Region-Jahre für den Test.</p>' : lagChart(g, lags) + '<p class="muted">−1 = Saison des Vorjahres, 0 = gleiches Jahr, +1 = Folgejahr. Bester Versatz pro CY-Bench-Jahr (Korrelation über die Regionen):</p>' + yearStrip(g)}</div>
    <div class="panel"><h4>Ergebnis</h4><div>${chip(g.fstatus)}</div>${shiftLine(g)}
      ${evidence(g)}
      <p class="small"><b>Jahresspalten der Datei:</b> ${g.planting ? 'Aussaatjahr z. B. „' + esc(g.planting) + '“, Erntejahr − Aussaatjahr = ' + esc(g.offset.split(':')[0]) + ' bei allen ' + esc(g.offset.split(':')[1].trim()) + ' Zeilen.' : 'nur Erntejahr, kein Aussaatjahr.'}</p>
      ${causeHtml(g)}</div>
  </div></td></tr>`;
}
function render() {
  head();
  let rows = G.filter(g => (state.crop === 'all' || g.crop === state.crop) && (state.region === 'all' || g.region === state.region)
    && (state.status === 'all' || g.fstatus === 'shifted' || g.fstatus === 'unclear' || g.final !== g.in_use || g.nerr > 0));
  const c = COLS.find(c => c.k === state.sort);
  rows.sort((a, b) => { const va = c.v(a), vb = c.v(b); return (typeof va === 'string' ? va.localeCompare(vb, 'de') : (va ?? -1e9) - (vb ?? -1e9)) * state.dir; });
  tbody.innerHTML = rows.map(g => {
    const k = key(g), o = state.open.has(k);
    return `<tr class="row" tabindex="0" data-k="${k}" aria-expanded="${o}">${COLS.map(c => c.r(g)).join('')}</tr>` + (o ? detail(g) : '');
  }).join('');
  document.getElementById('count').textContent = `${rows.length} von ${G.length} Gruppen. Klick auf eine Zeile für Details, auf einen Spaltenkopf zum Sortieren.`;
}
thead.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  const k = b.dataset.k;
  if (state.sort === k) state.dir = -state.dir; else { state.sort = k; state.dir = (k === 'name' || k === 'status' || k === 'years') ? 1 : -1; }
  render();
});
const toggle = tr => { const k = tr.dataset.k; state.open.has(k) ? state.open.delete(k) : state.open.add(k); render(); const n = tbody.querySelector(`tr.row[data-k="${k}"]`); if (n) n.focus({preventScroll: true}); };
tbody.addEventListener('click', e => { const tr = e.target.closest('tr.row'); if (tr) toggle(tr); });
tbody.addEventListener('keydown', e => { const tr = e.target.closest('tr.row'); if (tr && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); toggle(tr); } });
[['f-crop', 'crop'], ['f-region', 'region'], ['f-status', 'status']].forEach(([id, k]) => {
  const el = document.getElementById(id);
  el.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    el.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    state[k] = b.dataset.v; render();
  });
});
render();

// ---------------------------------------------------------------- tooltip
const tip = document.getElementById('tip');
document.addEventListener('mousemove', e => {
  if (e.target.id === 'map') return;
  const t = e.target.closest && e.target.closest('[data-tip]');
  if (!t) { tip.hidden = true; return; }
  tip.textContent = t.getAttribute('data-tip'); tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + r.width > innerWidth - 8) x = e.clientX - r.width - 10;
  if (y + r.height > innerHeight - 8) y = e.clientY - r.height - 10;
  tip.style.left = x + 'px'; tip.style.top = y + 'px';
});
})();
