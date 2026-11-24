(function () {
const Y = JSON.parse(document.getElementById('atlas-yield').textContent);
const D = JSON.parse(document.getElementById('atlas-data').textContent);
const CN = {AO:'Angola',AR:'Argentinien',AT:'Österreich',AU:'Australien',BE:'Belgien',BF:'Burkina Faso',BG:'Bulgarien',BR:'Brasilien',CN:'China',CZ:'Tschechien',DE:'Deutschland',DK:'Dänemark',EE:'Estland',EL:'Griechenland',ES:'Spanien',ET:'Äthiopien',FI:'Finnland',FR:'Frankreich',HR:'Kroatien',HU:'Ungarn',IE:'Irland',IN:'Indien',IT:'Italien',LS:'Lesotho',LT:'Litauen',LV:'Lettland',MG:'Madagaskar',ML:'Mali',MW:'Malawi',MX:'Mexiko',MZ:'Mosambik',NE:'Niger',NL:'Niederlande',PL:'Polen',PT:'Portugal',RO:'Rumänien',SE:'Schweden',SK:'Slowakei',SN:'Senegal',TD:'Tschad',US:'USA',ZA:'Südafrika',ZM:'Sambia'};
const EU = new Set(['AT','BE','BG','CZ','DE','DK','EE','EL','ES','FI','FR','HR','HU','IE','IT','LT','LV','NL','PL','PT','RO','SE','SK']);
const REG = k => EU.has(k) ? 'Europa' : (k === 'AR' || k === 'BR') ? 'Südamerika' : k === 'US' ? 'USA' : 'Übrige';
const RCOL = {'Europa': '--s1', 'Südamerika': '--s2', 'USA': '--s3', 'Übrige': '--faint'};
const fmtN = (v, d = 0) => v == null ? '–' : v.toLocaleString('de-CH', {minimumFractionDigits: d, maximumFractionDigits: d});
const name = (c, k) => (c === 'maize' ? 'Mais' : 'Weizen') + ' ' + (CN[k] || k);
const legendReg = () => `<div class="legend">${Object.entries(RCOL).map(([r, c]) => `<span><i style="background:var(${c})"></i>${r}</span>`).join('')}</div>`;

// ---------------------------------------------------------------- distributions
function distChart(crop) {
  const rows = Object.entries(Y.dist).filter(([g]) => g.startsWith(crop)).map(([g, v]) => ({g, k: g.split(' ')[1], ...v}))
    .sort((a, b) => b.q[2] - a.q[2]);
  const xmax = crop === 'maize' ? 14 : 10;
  const W = 470, L = 118, R = 54, rh = 15, T = 8, B = 24, H = T + rows.length * rh + B;
  const x = v => L + (W - L - R) * Math.min(v, xmax) / xmax;
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" role="img" aria-label="Ertragsverteilung ${crop === 'maize' ? 'Mais' : 'Weizen'}">`;
  for (let t = 0; t <= xmax; t += 2) s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - B}"/><text x="${x(t)}" y="${H - B + 13}" text-anchor="middle">${t}</text>`;
  s += `<text x="${W - R}" y="${H - 2}" text-anchor="end">t/ha</text>`;
  rows.forEach((r, i) => {
    const y = T + i * rh + rh / 2, col = `var(${RCOL[REG(r.k)]})`;
    s += `<text x="${L - 6}" y="${y + 3}" text-anchor="end" style="fill:var(--fg)">${CN[r.k] || r.k}</text>`;
    s += `<line x1="${x(r.q[0])}" x2="${x(r.q[4])}" y1="${y}" y2="${y}" stroke="${col}" stroke-width="1.5" stroke-linecap="round"/>`;
    s += `<rect x="${x(r.q[1])}" y="${y - 4.5}" width="${Math.max(2, x(r.q[3]) - x(r.q[1]))}" height="9" rx="2" fill="${col}" opacity="0.85"/>`;
    s += `<line x1="${x(r.q[2])}" x2="${x(r.q[2])}" y1="${y - 6}" y2="${y + 6}" stroke="var(--fg)" stroke-width="2"/>`;
    s += `<text x="${W - R + 6}" y="${y + 3}">${fmtN(r.q[2], 1)}</text>`;
    s += `<rect x="0" y="${y - rh / 2}" width="${W}" height="${rh}" fill="transparent" data-tip="${name(crop, r.k)}: Median ${fmtN(r.q[2], 2)} t/ha, mittlere Hälfte ${fmtN(r.q[1], 1)}–${fmtN(r.q[3], 1)}, 90 % zwischen ${fmtN(r.q[0], 1)} und ${fmtN(r.q[4], 1)} t/ha · ${fmtN(r.n)} Region-Jahre"/>`;
  });
  return s + '</svg>';
}
document.getElementById('dist-maize').innerHTML = distChart('maize');
document.getElementById('dist-wheat').innerHTML = distChart('wheat');
document.getElementById('dist-legend').innerHTML = legendReg() +
  `<div class="legend"><span><i style="background:var(--muted);height:2px;vertical-align:3px"></i>Linie: 5.–95. Perzentil</span><span><i style="background:var(--muted)"></i>Balken: mittlere Hälfte</span><span><i style="background:var(--fg);width:2px"></i>Strich: Median</span></div>`;

// ---------------------------------------------------------------- trend vs variation
(function scatter() {
  const G = D.groups.filter(g => g.trend != null && g.cv != null);
  const W = 720, H = 420, L = 48, R = 16, T = 14, B = 40;
  const x0 = -3, x1 = 6, y0 = 0, y1 = 40;
  const x = v => L + (W - L - R) * (Math.max(x0, Math.min(x1, v)) - x0) / (x1 - x0);
  const y = v => T + (H - T - B) * (1 - (Math.min(y1, v) - y0) / (y1 - y0));
  const rmax = Math.max(...G.map(g => g.ry));
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" role="img" aria-label="Trend gegen Schwankung">`;
  for (let t = x0; t <= x1; t += 1) s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - B}"/><text x="${x(t)}" y="${H - B + 14}" text-anchor="middle">${t > 0 ? '+' : ''}${t}</text>`;
  for (let t = 0; t <= y1; t += 5) s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 6}" y="${y(t) + 3}" text-anchor="end">${t}</text>`;
  s += `<line class="axis" x1="${x(0)}" x2="${x(0)}" y1="${T}" y2="${H - B}"/>`;
  s += `<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle" style="fill:var(--fg)">Trend, % pro Jahr</text>`;
  s += `<text x="12" y="${(T + H - B) / 2}" transform="rotate(-90 12 ${(T + H - B) / 2})" text-anchor="middle" style="fill:var(--fg)">Schwankung um den Trend, %</text>`;
  const label = new Set(['maize BR', 'maize US', 'wheat US', 'wheat DE', 'maize DE', 'maize FR', 'wheat FR', 'maize AR', 'wheat AR', 'wheat AU', 'maize RO', 'maize LT', 'maize BF', 'wheat ES', 'maize ZM', 'maize MZ', 'maize IN', 'wheat IN', 'maize CN', 'wheat IT']);
  G.sort((a, b) => b.ry - a.ry).forEach(g => {
    const r = 3 + 13 * Math.sqrt(g.ry / rmax), cx = x(g.trend), cy = y(g.cv), col = `var(${RCOL[REG(g.cc)]})`;
    s += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${col}" fill-opacity="0.75" stroke="var(--surface)" stroke-width="1.5" data-tip="${name(g.crop, g.cc)}: Trend ${g.trend > 0 ? '+' : ''}${fmtN(g.trend, 1)} %/Jahr, Schwankung ${fmtN(g.cv, 1)} %, ${fmtN(g.ry)} Region-Jahre, Ø ${fmtN(g.yield, 1)} t/ha"/>`;
    if (label.has(g.crop + ' ' + g.cc)) s += `<text x="${cx + r + 3}" y="${cy + 3}" style="fill:var(--fg);pointer-events:none">${g.crop === 'maize' ? 'Mais' : 'Weizen'} ${g.cc}</text>`;
  });
  document.getElementById('scatter').innerHTML = s + '</svg>' + legendReg() + `<p class="small muted">Kreisfläche ∝ Region-Jahre. Trend und Schwankung aus dem abdeckungsbereinigten Landesindex 2002–2023.</p>`;
})();

// ---------------------------------------------------------------- error gallery
const FCOL = {rep: '--c-yellow', removed: '--c-red', zero: '--faint'};
function mini(series, opt = {}) {
  const W = 340, H = 150, L = 34, R = 8, T = 10, B = 22, x0 = 1995, x1 = 2024;
  const all = series.flatMap(s => s.pts.map(p => p.v));
  const vmax = Math.max(...all, 0.1);
  const step = [0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5].find(st => vmax / st <= 4.5) || 5, ymax = Math.ceil(vmax / step) * step;
  const x = v => L + (W - L - R) * (v - x0) / (x1 - x0), y = v => T + (H - T - B) * (1 - v / ymax);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" role="img" aria-label="Beispielreihe">`;
  s += `<rect x="${x(2001.5)}" y="${T}" width="${x(2023.5) - x(2001.5)}" height="${H - T - B}" fill="var(--band)"/>`;
  for (let t = 0; t <= ymax + 1e-9; t += step) s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 5}" y="${y(t) + 3}" text-anchor="end">${fmtN(t, Number.isInteger(step) ? 0 : (Number.isInteger(step * 10) ? 1 : 2))}</text>`;
  [2000, 2010, 2020].forEach(t => { s += `<text x="${x(t)}" y="${H - B + 14}" text-anchor="middle">${t}</text>`; });
  series.forEach((ser, si) => {
    const col = si === 0 ? '--s1' : '--s2';
    let d = '', prev = null;
    ser.pts.forEach(p => { if (p.y < x0) return; const c = (prev !== null && p.y === prev + 1) ? 'L' : 'M'; d += c + x(p.y).toFixed(1) + ',' + y(p.v).toFixed(1); prev = p.y; });
    s += `<path d="${d}" fill="none" stroke="var(${col})" stroke-width="${si ? 1.5 : 2}" ${si ? 'stroke-dasharray="4 3"' : ''} stroke-linejoin="round"/>`;
    ser.pts.forEach(p => {
      if (p.y < x0) return;
      const f = p.f.find(z => FCOL[z]);
      const fill = f ? `var(${FCOL[f]})` : `var(${col})`;
      const tipF = {rep: 'wie im Vorjahr', removed: 'entfernt (Ausreißer)', zero: 'Null'}[f] || '';
      s += f === 'removed'
        ? `<path d="M${x(p.y) - 4},${y(p.v) - 4}L${x(p.y) + 4},${y(p.v) + 4}M${x(p.y) - 4},${y(p.v) + 4}L${x(p.y) + 4},${y(p.v) - 4}" stroke="${fill}" stroke-width="2.5"/>`
        : `<circle cx="${x(p.y)}" cy="${y(p.v)}" r="${f ? 3.6 : 2.6}" fill="${fill}" stroke="var(--surface)" stroke-width="1"/>`;
      s += `<circle cx="${x(p.y)}" cy="${y(p.v)}" r="7" fill="transparent" data-tip="${ser.name || ser.id} ${p.y}: ${fmtN(p.v, p.v < 1 ? 3 : 2)} t/ha${tipF ? ' · ' + tipF : ''}"/>`;
    });
  });
  return s + '</svg>';
}
const tot = key => Math.round(D.groups.reduce((a, g) => a + (g.f[key] || 0) * (g.ry || 0), 0));
const sumN = key => D.groups.reduce((a, g) => a + (g.f[key] || 0), 0);
const ex = Y.ex;
const nm = e => `${e.name ? e.name + ', ' : ''}${e.id}`;
const CARDS = [
  {t: 'Werte wie im Vorjahr', sev: 'bad', n: `${fmtN(tot('rep'))} Region-Jahre (Brasilien Mais 20 %, Italien rund 10 %)`, ex: [[ex.rep[0]], [ex.rep[1]]],
   cap: [`${nm(ex.rep[0])}, Brasilien Mais: 0,6 t/ha in 19 Jahren in Folge.`, `${nm(ex.rep[1])}, Italien Mais.`],
   p: 'Der Wert des Vorjahres wird übernommen, wahrscheinlich weil nicht neu erhoben wurde. Für diese Jahre trägt das Label keine Information über die Saison.',
   did: 'Behalten: Sie aus dem Training zu nehmen, machte das Modell nicht besser.'},
  {t: 'Niveausprung', sev: 'bad', n: `${fmtN(tot('jump'))} Region-Jahre in Regionen mit Sprung`, ex: [[ex.jump[0]], [ex.jump[1]]],
   cap: [`${nm(ex.jump[0])}, Brasilien Mais: von 0,9 auf 0,01–0,04 t/ha.`, `${nm(ex.jump[1])}, Griechenland Weizen.`],
   p: 'Das Niveau ändert sich plötzlich um das 1,5-Fache oder mehr und bleibt dort. Ursache sind meist neue Gemeindegrenzen, eine andere Erhebung oder eine andere Fläche als Bezug.',
   did: 'Behalten. Seit dem Referenzmodell hat jede Region ihre eigene Trendsteigung, das fängt einen Teil davon ab.'},
  {t: 'Ausreißer, entfernt', sev: 'ok', n: `${fmtN(sumN('removed'))} Werte entfernt (über 20 bzw. 15 t/ha oder über dem 3-Fachen des Regionsmedians)`, ex: [[ex.removed[0]], [ex.removed[1]]],
   cap: [`${nm(ex.removed[0])}, Brasilien Mais: 0,3–0,6 t/ha, dann 11,75 t/ha.`, `${nm(ex.removed[1])}, Brasilien Weizen.`],
   p: 'Einzelne Werte, die um ein Vielfaches über dem Üblichen liegen, oft Tippfehler oder falsche Einheiten. Werte weit unter dem Üblichen bleiben, denn das sind meist echte Ausfälle.',
   did: 'Entfernt (×). CY-Bench selbst würde stattdessen echte Spitzenerträge über 9 bzw. 14 t/ha streichen.'},
  {t: 'Ein ganzes Jahr falsch', sev: 'bad', n: 'Spanien Mais 2002: 23 von 40 Regionen unter 30 % ihres üblichen Werts, meist bei etwa einem Zehntel; drei weitere Fälle außerhalb Europas', ex: [[ex.year_error[0]], [ex.year_error[1]]],
   cap: [`${nm(ex.year_error[0])}, Spanien Mais: 2002 nur 0,35 t/ha.`, `${nm(ex.year_error[1])}, Spanien Mais.`],
   p: 'In einem Jahr liegt ein großer Teil der Regionen eines Landes um ein Vielfaches zu tief, obwohl die Saison unauffällig war und FAOSTAT einen normalen Landesertrag meldet (9,5 t/ha). Das Verhältnis von etwa 1 : 10 spricht für einen Komma- oder Einheitenfehler.',
   did: 'Noch im Training. Das Modell folgt dem Label dort nicht (sagt etwa 0 % voraus). Vorschlag: entfernen.'},
  {t: 'Kopierte Werte', sev: 'warn', n: `${fmtN(tot('copy'))} Region-Jahre in Regionen, die eine andere kopieren`, ex: [[ex.copy[0][0], ex.copy[0][1]], [ex.copy[1][0], ex.copy[1][1]]],
   cap: [`Frankreich Mais: ${ex.copy[0][0].id} (durchgezogen) und ${ex.copy[0][1].id} (gestrichelt).`, `Dänemark Weizen: ${ex.copy[1][0].id} und ${ex.copy[1][1].id}.`],
   p: 'Zwei Regionen haben in den meisten Jahren genau dieselben Werte. Wahrscheinlich wurde ein Wert der übergeordneten Region an beide verteilt.',
   did: 'Behalten. Sie sind selten und betreffen vor allem kleine Gruppen.'},
  {t: 'Grobe Rundung', sev: 'warn', n: 'Argentinien Mais: 84 % auf 0,1 t/ha, 23 % auf ganze t/ha', ex: [[ex.round[0]], [ex.round[1]]],
   cap: [`${nm(ex.round[0])}, Argentinien Mais: fast nur ganze und halbe t/ha.`, `${nm(ex.round[1])}, Südafrika Mais.`],
   p: 'Viele Ämter runden, manche auf 0,5 oder 1 t/ha. Das ist Rauschen von bis zu ±0,25 t/ha und fällt dort ins Gewicht, wo die Erträge von Jahr zu Jahr wenig schwanken.',
   did: 'Behalten; lässt sich nicht rückgängig machen.'},
  {t: 'Nullen', sev: 'warn', n: `${fmtN(sumN('zeros'))} Nullwerte (Mais in Estland, Finnland, Irland und Lettland besteht nur aus Nullen)`, ex: [[ex.zeros[0]], [ex.zeros[1]]],
   cap: [`${nm(ex.zeros[0])}, Brasilien Mais: Nullen zwischen positiven Jahren.`, `${nm(ex.zeros[1])}, USA Mais.`],
   p: 'Ertrag 0 steht oft für „nicht erhoben“ statt für einen Totalausfall. Man kann die beiden nicht unterscheiden.',
   did: 'Nullen werden nicht verwendet (nur Ertrag > 0).'},
  {t: 'Kurze Reihen', sev: 'warn', n: `${fmtN(tot('short'))} Region-Jahre in Regionen mit weniger als 5 Jahren`, ex: [[ex.short[0]]],
   cap: [`${nm(ex.short[0])}, Deutschland Mais: nur wenige Jahre ab 2017.`],
   p: 'Mit wenigen Jahren lässt sich kein Trend schätzen; jede Abweichung ist unsicher. Das Modell ist dort am schlechtesten.',
   did: 'Behalten, der Trend wird zur Gruppe hin geschätzt (gepoolte Steigung).'},
];
const SEVC = {bad: ['shifted', 'betrifft das Modell'], warn: ['unclear', 'begrenzt das Signal'], ok: ['aligned', 'behoben']};
document.getElementById('gallery').innerHTML = CARDS.map(c => `<article class="card gcard">
  <div class="card-head"><h3>${c.t}</h3><span class="chip ${SEVC[c.sev][0]}">${SEVC[c.sev][1]}</span></div>
  <p class="small">${c.p}</p><p class="shiftline">${c.n}</p>
  <div class="gex">${c.ex.map((e, i) => `<figure>${mini(e)}<figcaption class="small muted">${c.cap[i]}</figcaption></figure>`).join('')}</div>
  <p class="cause"><b>Was wir tun:</b> ${c.did}</p></article>`).join('');
document.getElementById('gallery-legend').innerHTML = `<div class="legend"><span><i style="background:var(--s1)"></i>Ertrag</span><span><i style="background:var(--c-yellow)"></i>gleicher Wert wie im Vorjahr</span><span><i style="background:var(--c-red)"></i>× entfernt</span><span><i style="background:var(--faint)"></i>Null</span><span><i style="background:var(--band);border:1px solid var(--line)"></i>2002–2023, verwendete Jahre</span></div>`;
})();
