// Any river on Earth, from GloFAS, the Copernicus global flood model. Not our model, and labelled so.
import { html, hydrograph, legend, dayLabel, dayName } from './charts.js';
import { addDays, isoDay } from './model.js';
import { flowText, flowUnit, share } from './app.js';

const FLOOD = 'https://flood-api.open-meteo.com/v1/flood', PLACES = 'https://geocoding-api.open-meteo.com/v1/search';
const CFS = 35.3146667;
const EXAMPLES = [['Krishna at Vijayawada', 16.507, 80.647], ['Godavari at Rajahmundry', 17.005, 81.778], ['Ganges at Varanasi', 25.317, 83.013], ['Brahmaputra at Guwahati', 26.184, 91.746],
  ['Rhine at Cologne', 50.938, 6.96], ['Nile at Aswan', 24.09, 32.9], ['Amazon at Óbidos', -1.92, -55.52], ['Yangtze at Wuhan', 30.584, 114.298]];
const get = async (url, params) => {
  const reply = await fetch(`${url}?${new URLSearchParams(params)}`);
  const body = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(body.reason ?? `the service answered ${reply.status}`);
  return body;
};

// The grid is about 5 km, so the cell under a town often misses its river. Look around for the biggest flow.
async function biggestNearby(lat, lon) {
  const at = [];
  for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) at.push([lat + i * 0.05, lon + j * 0.05]);
  const found = await get(FLOOD, { latitude: at.map(p => p[0].toFixed(3)), longitude: at.map(p => p[1].toFixed(3)), daily: 'river_discharge', past_days: 3, forecast_days: 7 });
  const flow = p => p.daily.river_discharge.filter(v => v != null).reduce((a, b) => a + b, 0);
  const best = found.map((p, i) => ({ total: flow(p), lat: at[i][0], lon: at[i][1] })).sort((a, b) => b.total - a.total)[0];
  if (!(best.total > 0)) throw new Error('there is no river in the global model within about 10 km of here');
  return best;
}

export async function worldPage(main) {
  const list = html('ul', { hidden: true, 'aria-label': 'Matching places' }), result = html('div');
  const input = html('input', { id: 'place', type: 'search', placeholder: 'Type a town on a river, in any country', autocomplete: 'off', 'aria-label': 'Town' });
  let timer, turn = 0;
  const search = async () => {
    const text = input.value.trim(), mine = ++turn;
    if (text.length < 3) { list.hidden = true; return []; }
    try {
      const { results = [] } = await get(PLACES, { name: text, count: 7, language: 'en' });
      if (mine !== turn) return [];
      list.replaceChildren(...results.map(p => html('li', {}, html('a', { href: '#/world', onclick: e => { e.preventDefault(); choose(p.name, p.latitude, p.longitude, [p.admin1, p.country].filter(Boolean).join(', ')); } },
        html('strong', {}, p.name), ` ${[p.admin1, p.country].filter(Boolean).join(', ')}`))), ...(results.length ? [] : [html('li', { style: 'padding:9px 12px' }, 'No town found with that name')]));
      list.hidden = false;
      return results;
    } catch { list.replaceChildren(html('li', { style: 'padding:9px 12px' }, 'The place search is not reachable')); list.hidden = false; return []; }
  };
  input.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(search, 250); });
  input.addEventListener('keydown', async e => {
    if (e.key === 'Escape') list.hidden = true;
    if (e.key === 'Enter') { clearTimeout(timer); await search(); list.querySelector('a')?.click(); }
  });
  const choose = async (name, lat, lon, where = '') => {
    list.hidden = true;
    input.value = '';
    const mine = ++turn;
    result.style.opacity = 0.45;
    if (!result.childElementCount) result.replaceChildren(html('p', { class: 'loading' }, 'Looking for the river…'));
    try {
      const panel = await placePanel(name, where, lat, lon);
      if (mine === turn) result.replaceChildren(panel);
    } catch (error) {
      if (mine === turn) result.replaceChildren(html('p', { class: 'note' }, `No forecast for ${name}: ${error.message}.`));
    }
    result.style.opacity = 1;
  };
  main.replaceChildren(
    html('section', { class: 'hero', style: 'padding-bottom:34px' }, html('div', {}, html('div', { class: 'head' },
      html('div', {}, html('h1', {}, 'Any river, anywhere'), html('p', {}, 'Type a town and see the river near it for the next 30 days, set against its own past.')), html('div', { class: 'find' }, input, list)),
    html('div', { class: 'row', style: 'margin-top:20px' }, EXAMPLES.map(([name, lat, lon]) => html('button', { class: 'btn', type: 'button', onclick: () => choose(name, lat, lon) }, name))))),
    html('div', { class: 'wrap stack' }, result,
      html('p', { class: 'note' }, 'These numbers come from GloFAS, the global flood model of the Copernicus Emergency Management Service, not from our own model. It is a simulation on a 5 km grid and does not use local gauges, so trust the pattern (rising, high for the season) more than the exact flow. Dams are only roughly represented.')));
  await choose(...EXAMPLES[0]);
}

async function placePanel(name, where, lat, lon) {
  const cell = await biggestNearby(lat, lon), at = { latitude: cell.lat.toFixed(3), longitude: cell.lon.toFixed(3) };
  const thisYear = new Date().getUTCFullYear();
  const [soon, past] = await Promise.all([
    get(FLOOD, { ...at, daily: 'river_discharge,river_discharge_median,river_discharge_p25,river_discharge_p75,river_discharge_max', past_days: 30, forecast_days: 30 }),
    get(FLOOD, { ...at, daily: 'river_discharge', start_date: '1997-01-01', end_date: `${thisYear - 1}-12-31` })]);
  const day = soon.daily, today = isoDay(Date.now()), split = Math.max(1, day.time.indexOf(today)), cfs = k => day[k].map(v => v == null ? null : v * CFS);
  const flow = cfs('river_discharge'), middle = cfs('river_discharge_median').map((v, i) => v ?? flow[i]);
  // Every past value within ten days of the same date, for "normal for the season".
  const bySeason = new Map(), yearMax = new Map();
  past.daily.time.forEach((t, i) => {
    const v = past.daily.river_discharge[i];
    if (v == null) return;
    const key = Math.floor((Date.parse(t) - Date.UTC(+t.slice(0, 4), 0, 1)) / 864e5);
    (bySeason.get(key) ?? bySeason.set(key, []).get(key)).push(v * CFS);
    yearMax.set(t.slice(0, 4), Math.max(yearMax.get(t.slice(0, 4)) ?? 0, v * CFS));
  });
  const near = t => {
    const key = Math.floor((Date.parse(t) - Date.UTC(+t.slice(0, 4), 0, 1)) / 864e5), all = [];
    for (let k = -10; k <= 10; k++) all.push(...bySeason.get((key + k + 366) % 366) ?? []);
    return all.sort((a, b) => a - b);
  };
  const cut = (sorted, p) => sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))] ?? null;
  const usual = day.time.map(t => { const s = near(t); return { low: cut(s, 0.25) ?? 0, high: cut(s, 0.75) ?? 0 }; });
  const peaks = [...yearMax.values()].sort((a, b) => a - b), high = cut(peaks, 0.5);
  const ahead = middle.slice(split), now = flow[split - 1] ?? middle[split], season = near(day.time[split]), rank = season.filter(v => v < now).length / Math.max(1, season.length);
  const top = Math.max(...ahead.filter(v => v != null)), when = day.time[split + ahead.indexOf(top)];
  const change = top > now * 1.2 ? `It is set to rise to about ${flowText(top)} by ${dayLabel(when)}.` : ahead.at(-1) < now * 0.85 ? `It is set to fall to about ${flowText(ahead.at(-1))} by ${dayLabel(day.time.at(-1))}.` : `It is set to stay near ${flowText(middle[split + 7] ?? now)}.`;
  const box = html('div', { class: 'chart' }), from = split, slice = k => cfs(k).slice(split).map((v, i) => v ?? ahead[i]);
  queueMicrotask(() => hydrograph(box, { first: day.time[0], days: day.time.length, flow: flow.slice(0, split), rain: [], at: split - 1, usual, unit: flowUnit(), format: flowText, rainText: String,
    levels: [{ name: 'High water (about every second year)', flow: high }], label: `River flow near ${name}`,
    lines: [{ name: 'Predicted', values: ahead, from, anchor: flow[split - 1], colour: 'var(--blue)', width: 2.8 }],
    bands: [{ name: 'Likely range', low: slice('river_discharge_p25'), high: slice('river_discharge_p75'), from, anchor: flow[split - 1], colour: 'var(--blue)', opacity: 0.22 }] }));
  const stat = (value, label) => html('div', {}, html('b', { class: 'num' }, value), html('span', { class: 'soft small' }, label));
  return html('section', { class: 'panel' }, html('h2', {}, name), where ? html('p', { class: 'soft' }, where) : null, html('p', { class: 'verdict', style: 'margin-top:14px' }, change),
    html('div', { class: 'facts' }, stat(flowText(now), 'Now, simulated'), stat(flowText(top), `Highest in 30 days, ${dayName(when)} ${dayLabel(when)}`), stat(share(rank), 'of past years were lower at this time'), stat(flowText(high), 'High water, about every second year')),
    box, legend([['Simulated so far', 'var(--flow)'], ['Predicted', 'var(--blue)'], ['Likely range', 'color-mix(in srgb,var(--blue) 40%,transparent)', true], ['Usual for the season', 'var(--usual)', true]]),
    html('p', { class: 'soft small', style: 'margin-top:12px' }, `Model cell at ${cell.lat.toFixed(2)}, ${cell.lon.toFixed(2)}: the largest river within about 10 km of the town. Usual range from 1997 to ${thisYear - 1}.`));
}
