import { Forecaster, River, addDays, isoDay, weatherFeatures, LOOKBACK, HORIZON, MIDDLE } from './model.js';
import { html, svg, hydrograph, spark, legend, showTip, hideTip, dayName, dayLabel } from './charts.js';
import { worldPage } from './world.js';
import { accuracyPage } from './accuracy.js';

const main = document.getElementById('main');
const cache = new Map();
export const load = path => {
  if (!cache.has(path)) {
    cache.set(path, fetch(path).then(r => { if (!r.ok) throw new Error(`${path}: ${r.status}`); return r.json(); })
      .catch(error => { cache.delete(path); throw error; }));
  }
  return cache.get(path);
};

// ---- settings kept in this browser ---------------------------------------------------------

const memory = {
  get(key, fallback) { try { return JSON.parse(localStorage[key]) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage[key] = JSON.stringify(value); } catch { /* private window */ } },
};
let metric = memory.get('metric', false);
let watched = new Set(memory.get('watched', []));

export const flowUnit = () => metric ? 'm³/s' : 'ft³/s';
export const isMetric = () => metric;
export function flowText(cfs, bare = false) {
  if (cfs == null) return 'no reading';
  const v = metric ? cfs * 0.028316846592 : cfs;
  const digits = v >= 100 || v === 0 ? 0 : v >= 10 ? 1 : 2;
  const text = Number(v.toPrecision(3)).toLocaleString('en-US', { maximumFractionDigits: digits });
  return bare ? text : `${text} ${flowUnit()}`;
}
const rainText = mm => metric ? `${mm.toFixed(mm < 10 ? 1 : 0)} mm` : `${(mm / 25.4).toFixed(mm < 254 ? 2 : 1)} in`;
const tempText = c => metric ? `${Math.round(c)}°C` : `${Math.round(c * 1.8 + 32)}°F`;
const tempStep = c => `${c > 0 ? '+' : ''}${metric ? c : Math.round(c * 1.8)}°${metric ? 'C' : 'F'}`;
export const share = p => p == null ? 'not known' : `${Math.round(p * 100)}%`;  // something counted
export const percent = p => p == null ? 'not known' : p < 0.01 ? 'under 1%' : p === 1 ? '100%' : p > 0.99 ? 'over 99%' : `${Math.round(p * 100)}%`;
const fullName = r => `${r.river} ${r.place}`;

// ---- words for numbers ---------------------------------------------------------------------

const RANKS = [
  { upto: 0.10, name: 'Very low', colour: 'var(--verylow)', size: 7.5 }, { upto: 0.25, name: 'Low', colour: 'var(--low)', size: 6 },
  { upto: 0.75, name: 'Normal', colour: 'var(--flat)', size: 5 }, { upto: 0.90, name: 'High', colour: 'var(--high)', size: 6 },
  { upto: 1.01, name: 'Very high', colour: 'var(--veryhigh)', size: 7.5 }];
const rankOf = live => live.rank == null ? null : RANKS.find(r => live.rank < r.upto) ?? RANKS.at(-1);
const TRENDS = {
  up: { name: 'Water rising', shape: 'M0-7.5L7 5.5H-7Z', colour: 'var(--up)' },
  flat: { name: 'Water steady', shape: 'M-5.5-1.8H5.5V1.8H-5.5Z', colour: 'var(--flat)' },
  down: { name: 'Water decreasing', shape: 'M0 7.5L7-5.5H-7Z', colour: 'var(--down)' }};

export function story(middle, flow) {
  const peak = middle.indexOf(Math.max(...middle)), low = middle.indexOf(Math.min(...middle)), last = middle.at(-1);
  if (flow == null) return { kind: 'flat', peak, day: peak };
  // The biggest climb of the week, also when the river falls first: that is the news.
  let floor = Math.max(flow, 0.5), climb = 0, top = 0;
  middle.forEach((m, i) => { if (m > floor * 1.2 && m - floor > climb) [climb, top] = [m - floor, i]; floor = Math.max(Math.min(floor, m), 0.5); });
  if (climb > Math.max(flow, 0.5) * 0.2 && middle[top] > flow * 0.9) return { kind: 'up', peak, day: top, then: last < middle[top] * 0.85 };
  if (last < flow * 0.85) return { kind: 'down', peak, day: 6 };
  return { kind: 'flat', peak, day: peak, low };
}

function verdict(middle, flow, issued, now) {
  const s = story(middle, flow), day = i => i === 0 ? 'today' : i === 1 ? 'tomorrow' : dayName(addDays(issued, i + 1), 'long');
  // The forecast is a daily average: a river that already stands above it is not about to rise to it.
  if (s.kind === 'up' && s.day === 0 && now > middle[0]) return `Water has already risen to ${flowText(now)}. Expect an average of about ${flowText(middle[0])} today${s.then ? ', then decreasing' : ''}.`;
  if (s.kind === 'up') return `Water is rising to about ${flowText(middle[s.day])} ${s.day < 2 ? '' : 'by '}${day(s.day)}${s.then ? ', then decreasing' : ''}.`;
  if (s.kind === 'down') return `Water is decreasing to about ${flowText(middle[6])} by ${day(6)}.`;
  return `Water is steady all week, near ${flowText(middle[3])}.`;
}

const FLOOD = 0.1;  // from here on a river is marked as able to flood

function tagFor(live) {
  if (live.flood_chance >= FLOOD) return html('span', { class: 'tag alert' }, `Flood chance ${percent(live.flood_chance)}`);
  if (live.high_chance >= 0.2) return html('span', { class: 'tag high' }, `High-water chance ${percent(live.high_chance)}`);
  const rank = rankOf(live);
  if (!rank) return html('span', { class: 'tag' }, 'No recent reading');
  const side = live.rank >= 0.75 ? ' high' : live.rank < 0.25 ? ' low' : '';
  return html('span', { class: 'tag' + side }, `${rank.name} for the season`);
}

// ---- home ------------------------------------------------------------------------------------

async function homePage() {
  const [gauges, map, today] = await Promise.all([load('data/gauges.json'), load('data/map.json'), load('live/today.json')]);
  const rivers = withLive(gauges, today);
  lastMade ??= today.generated;
  notify(rivers);
  for (const r of rivers) r.story = story(r.live.middle, r.live.flow);
  const count = test => rivers.filter(test).length;
  const rising = count(r => r.story.kind === 'up'), high = count(r => r.live.rank >= 0.75), alarm = count(isAlarm);

  let mode = 'week';
  const holder = html('div'), key = html('div', { class: 'key' });
  const button = (value, text) => html('button', { type: 'button', onclick: () => { mode = value; paint(); }, 'data-mode': value }, text);
  const seg = html('div', { class: 'seg', role: 'group', 'aria-label': 'What the map shows' }, button('week', 'Next 7 days'), button('now', 'Right now'));
  const paint = () => {
    for (const b of seg.children) b.setAttribute('aria-pressed', b.dataset.mode === mode);
    holder.replaceChildren(drawMap(map, rivers, mode));
    const items = mode === 'now' ? RANKS.map(r => [r.name, svg('circle', { cx: 7, cy: 7, r: r.size, fill: r.colour })])
      : Object.values(TRENDS).map(t => [t.name, svg('path', { d: t.shape, transform: 'translate(7 7)', fill: t.colour })]);
    items.push(['Could flood', svg('circle', { cx: 7, cy: 7, r: 7, fill: 'none', stroke: 'var(--danger)', 'stroke-width': 2.2 })]);
    key.replaceChildren(...items.map(([name, mark]) => html('span', {}, svg('svg', { viewBox: '0 0 14 14' }, mark), name)));
  };
  paint();

  const starred = rivers.filter(r => watched.has(r.id));
  const worth = [...rivers].filter(r => !watched.has(r.id) && (isAlarm(r) || r.story.kind === 'up'))
    .sort((a, b) => urgency(b) - urgency(a)).slice(0, 6);
  main.replaceChildren(
    html('section', { class: 'hero' }, html('div', {},
      html('div', { class: 'head' },
        html('div', {}, html('h1', {}, 'What the rivers will do this week'),
          html('p', {}, 'Of ', html('strong', {}, `${rivers.length} rivers`), ', ', html('strong', {}, `${rising} have rising water`), ` and ${high} are running high for the season. `,
            alarm ? html('strong', {}, `${alarm} could flood.`) : 'None is likely to flood.')),
        finder(rivers)),
      html('div', { class: 'mapbar' }, seg, key), holder)),
    html('div', { class: 'wrap stack' }, freshness(today),
      starred.length ? html('section', {}, html('h2', {}, 'Your rivers'), html('div', { class: 'cards' }, starred.map(card))) : null,
      html('section', {}, html('h2', {}, 'Rivers to watch this week'),
        worth.length ? html('div', { class: 'cards' }, worth.map(card)) : html('p', { class: 'soft' }, 'No river has water rising much this week.')),
      floodTable(rivers), alertPanel(rivers), allRivers(rivers)));
}

const isAlarm = r => r.live.flood_chance >= FLOOD;
const urgency = r => r.live.flood_chance * 20 + r.live.high_chance * 5 + Math.min(3, Math.max(...r.live.middle) / Math.max(r.live.flow ?? 1e9, 0.5) - 1);

function drawMap(map, rivers, mode) {
  const root = svg('svg', { class: 'map', viewBox: `0 0 ${map.width} ${map.height}`, role: 'group', 'aria-label': 'Map of the rivers' });
  for (const s of map.states) root.append(svg('path', { class: 'state', d: s.path }));
  const weight = r => isAlarm(r) ? 2 : r.story.kind === 'flat' ? 0 : 1;
  for (const r of [...rivers].sort((a, b) => weight(a) - weight(b))) {
    const rank = rankOf(r.live), trend = TRENDS[r.story.kind];
    const mark = mode === 'now' ? svg('circle', { class: 'dot', r: rank?.size ?? 4, fill: rank?.colour ?? 'none', stroke: rank ? 'var(--rim)' : 'var(--flat)' })
      : svg('path', { class: 'dot', d: trend.shape, fill: trend.colour, stroke: 'var(--rim)', 'stroke-width': 0.8 });
    const link = svg('a', { href: `#/river/${r.id}`, transform: `translate(${r.x} ${r.y})`, 'aria-label': `${fullName(r)}: ${verdict(r.live.middle, r.live.flow, todayIssued, r.live.now?.flow)}` },
      isAlarm(r) ? svg('circle', { class: 'alarm', r: 12 }) : null, mark, svg('circle', { class: 'hit', r: 14 }));
    const tell = event => showTip(event, r.river, [[r.place, ''], ['Now', flowText(r.live.flow)], [verdict(r.live.middle, r.live.flow, todayIssued, r.live.now?.flow), '']]);
    link.addEventListener('pointermove', tell);
    link.addEventListener('focus', () => { const b = link.getBoundingClientRect(); tell({ clientX: b.right, clientY: b.top }); });
    link.addEventListener('pointerleave', hideTip);
    link.addEventListener('blur', hideTip);
    link.addEventListener('click', hideTip);
    root.append(link);
  }
  return root;
}
let todayIssued = '';

function finder(rivers) {
  const list = html('ul', { hidden: true, 'aria-label': 'Matching rivers' });
  const input = html('input', { id: 'find', type: 'search', placeholder: 'Find a river, town or state', autocomplete: 'off', 'aria-label': 'Find a river, town or state' });
  const show = () => {
    const words = input.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const found = words.length ? rivers.filter(r => words.every(w => `${fullName(r)} ${r.id}`.toLowerCase().includes(w))).slice(0, 8) : [];
    list.replaceChildren(...found.map(r => html('li', {}, html('a', { href: `#/river/${r.id}` }, html('strong', {}, r.river), ` ${r.place}`))),
      ...(words.length && !found.length ? [html('li', { class: 'small', style: 'padding:9px 12px' }, 'No match among the 120 rivers. ', html('a', { href: '#/world', style: 'display:inline;padding:0;text-decoration:underline' }, 'Try anywhere on Earth'))] : []));
    list.hidden = !words.length;
  };
  input.addEventListener('input', show);
  input.addEventListener('keydown', event => {
    if (event.key === 'Enter') list.querySelector('a')?.click();
    if (event.key === 'ArrowDown') { event.preventDefault(); list.querySelector('a')?.focus(); }
    if (event.key === 'Escape') { input.value = ''; show(); }
  });
  list.addEventListener('keydown', event => {
    const links = [...list.querySelectorAll('a')], at = links.indexOf(document.activeElement);
    if (event.key === 'ArrowDown') { event.preventDefault(); links[at + 1]?.focus(); }
    if (event.key === 'ArrowUp') { event.preventDefault(); (links[at - 1] ?? input).focus(); }
  });
  return html('div', { class: 'find' }, input, list);
}

const card = r => html('a', { class: 'card', href: `#/river/${r.id}` },
  html('div', {}, html('b', {}, r.river), html('div', { class: 'soft small' }, r.place)),
  spark(r.live.recent, r.live.low, r.live.middle, r.live.top),
  html('div', {}, verdict(r.live.middle, r.live.flow, todayIssued, r.live.now?.flow)), html('div', { class: 'row' }, tagFor(r.live)));

function allRivers(rivers) {
  const body = html('tbody'), states = [...new Set(rivers.map(r => r.state))].sort();
  const pick = html('select', { id: 'state', 'aria-label': 'State' }, html('option', { value: '' }, 'Every state'), states.map(s => html('option', {}, s)));
  const sort = html('select', { id: 'sort', 'aria-label': 'Sort by' }, [['rise', 'Biggest rise first'], ['chance', 'Flood chance first'], ['rank', 'Highest for the season first'], ['name', 'By name']].map(([v, t]) => html('option', { value: v }, t)));
  const orders = {
    rise: (a, b) => growth(b) - growth(a), chance: (a, b) => b.live.flood_chance - a.live.flood_chance,
    rank: (a, b) => (b.live.rank ?? -1) - (a.live.rank ?? -1), name: (a, b) => a.river.localeCompare(b.river) };
  const growth = r => r.live.flow == null ? -1 : Math.max(...r.live.middle) / Math.max(r.live.flow, 0.5);
  let all = false;
  const more = html('button', { class: 'btn', type: 'button', style: 'margin-top:14px', onclick: () => { all = !all; paint(); } });
  const paint = () => {
    const found = rivers.filter(r => !pick.value || r.state === pick.value).sort(orders[sort.value]);
    body.replaceChildren(...found.slice(0, all ? undefined : 12).map(r => {
      const peak = r.live.middle.indexOf(Math.max(...r.live.middle));
      return html('tr', {}, html('td', {}, html('a', { href: `#/river/${r.id}` }, r.river), html('div', { class: 'soft small' }, r.place)),
        html('td', { class: 'r num' }, flowText(r.live.flow, true)), html('td', { class: 'r num' }, flowText(r.live.middle[peak], true), html('div', { class: 'soft small' }, dayName(addDays(todayIssued, peak + 1)))),
        html('td', { class: 'r num hide-s' }, flowText(r.live.middle[6], true)), html('td', { class: 'r num' }, percent(r.live.flood_chance)), html('td', { class: 'hide-s' }, rankOf(r.live)?.name ?? 'Not known'));
    }));
    more.hidden = found.length <= 12;
    more.textContent = all ? 'Show fewer' : `Show all ${found.length}`;
  };
  pick.addEventListener('change', paint);
  sort.addEventListener('change', paint);
  paint();
  return html('section', {}, html('div', { class: 'row apart' }, html('h2', {}, 'All rivers'), html('div', { class: 'row' }, pick, sort)),
    html('div', { class: 'tablewrap' }, html('table', {}, html('thead', {}, html('tr', {}, html('th', {}, 'River'), html('th', { class: 'r' }, `Now, ${flowUnit()}`),
      html('th', { class: 'r' }, 'Will peak at'), html('th', { class: 'r hide-s' }, 'In 7 days'), html('th', { class: 'r' }, 'Flood chance'), html('th', { class: 'hide-s' }, 'For the season'))), body)), more);
}

// ---- flood risk, day by day ----------------------------------------------------------------------

function floodTable(rivers) {
  const risky = rivers.filter(r => r.live.flood_chance >= 0.02).sort((a, b) => b.live.flood_chance - a.live.flood_chance);
  if (!risky.length) return html('section', {}, html('h2', {}, 'Flood risk, day by day'), html('p', { class: 'soft', style: 'margin-top:8px' }, 'No river has more than a 2% chance of flooding this week.'));
  const cell = p => html('td', { class: 'num heat', style: `--p:${Math.round(Math.min(1, Math.sqrt(p)) * 60)}%` }, p < 0.01 ? html('span', { class: 'soft' }, '<1%') : percent(p));
  return html('section', {}, html('h2', {}, 'Flood risk, day by day'),
    html('p', { class: 'soft', style: 'margin-top:8px;max-width:75ch' }, `The ${Math.min(10, risky.length)} rivers most likely to flood this week. With real weather forecasts the model misses many floods, so a low number is not an all-clear.`),
    html('div', { class: 'tablewrap' }, html('table', {}, html('thead', {}, html('tr', {}, html('th', {}, 'River'), html('th', { class: 'r' }, 'This week'),
      risky[0].live.flood_days.map((_, i) => html('th', { class: 'c' }, i === 0 ? 'Today' : dayName(addDays(todayIssued, i + 1)))))),
      html('tbody', {}, risky.slice(0, 10).map(r => html('tr', {}, html('td', {}, html('a', { href: `#/river/${r.id}` }, r.river), html('div', { class: 'soft small' }, r.place)),
        html('td', { class: 'r num' }, html('strong', {}, percent(r.live.flood_chance))), r.live.flood_days.map(cell)))))));
}

// ---- flood alerts, for as long as the app is open --------------------------------------------------

const alerts = { on: false, cut: 0.2, all: false, ...memory.get('alerts', {}) };
const inScope = r => r.live.flood_chance >= alerts.cut && (alerts.all || watched.has(r.id));

function alertPanel(rivers) {
  const box = html('section', { class: 'panel alerts' });
  const change = values => { Object.assign(alerts, values); memory.set('alerts', alerts); memory.set('alerted', {}); paint(); notify(rivers); };
  const choose = (label, value, options, use) => html('label', {}, label, html('select', { onchange: event => use(event.target.value) }, options.map(([v, t]) => html('option', { value: String(v), selected: String(v) === String(value) || null }, t))));
  const paint = () => {
    const found = rivers.filter(inScope).sort((a, b) => b.live.flood_chance - a.live.flood_chance);
    const blocked = typeof Notification === 'undefined' || Notification.permission === 'denied';
    const flip = html('button', { class: 'btn', type: 'button', 'aria-pressed': String(alerts.on), onclick: async () => {
      if (!alerts.on && !blocked && Notification.permission === 'default') await Notification.requestPermission();
      change({ on: !alerts.on });
    } }, alerts.on ? 'Turn alerts off' : 'Turn alerts on');
    box.replaceChildren(html('div', { class: 'row apart' }, html('h2', {}, 'Flood alerts'), flip),
      ...(!alerts.on ? [html('p', { class: 'soft' }, 'Get a message on this computer when a river’s flood chance passes the mark you set. It checks for a new forecast by itself while this page is open.')] : [
        html('div', { class: 'row' }, choose('Watch ', alerts.all, [[false, 'your rivers'], [true, 'all 120 rivers']], v => change({ all: v === 'true' })),
          choose('Tell me from ', alerts.cut, [0.1, 0.2, 0.3, 0.5].map(v => [v, `${v * 100}%`]), v => change({ cut: +v }))),
        found.length ? html('ul', { role: 'status' }, found.map(r => html('li', {}, html('a', { href: `#/river/${r.id}` }, fullName(r)), ': ', html('strong', {}, percent(r.live.flood_chance)), ' this week')))
          : html('p', { role: 'status' }, !alerts.all && !watched.size ? 'You have no rivers yet. Open a river and press “Add to your rivers”.' : `None is at ${percent(alerts.cut)} or more.`),
        blocked ? html('p', { class: 'soft small' }, 'This browser does not allow messages from this page, so alerts show only here.') : null].filter(Boolean)));
  };
  paint();
  return box;
}

// One message for each river when it passes the mark, and another only if the chance grows by 20 points.
function notify(rivers) {
  if (!alerts.on || typeof Notification === 'undefined' || Notification.permission !== 'granted') return;
  const told = memory.get('alerted', {}), now = {};
  for (const r of rivers.filter(inScope)) {
    const p = r.live.flood_chance, before = told[r.id];
    if (before != null && p < before + 0.2) { now[r.id] = before; continue; }
    now[r.id] = p;
    const note = new Notification(`${r.river}: ${percent(p)} chance of flooding`, { body: `${r.place}. ${verdict(r.live.middle, r.live.flow, todayIssued, r.live.now?.flow)} Not an official warning.`, tag: r.id, icon: 'icon.svg' });
    note.onclick = () => { focus(); location.hash = `#/river/${r.id}`; };
  }
  memory.set('alerted', now);
}

const withLive = (gauges, today) => gauges.filter(g => today.rivers[g.id]).map(g => ({ ...g, live: today.rivers[g.id] }));

let lastMade = null;
async function lookForNews() {
  try {
    const today = await (await fetch('live/today.json', { cache: 'no-cache' })).json(), fresh = lastMade && today.generated !== lastMade;
    lastMade = today.generated;
    if (!fresh) return;
    cache.clear();
    todayIssued = today.issued;
    notify(withLive(await load('data/gauges.json'), today));
    if (['', '#/', '#'].includes(location.hash) && !document.querySelector('.find input')?.value) route();
  } catch { /* offline for a moment: look again next time */ }
}
setInterval(lookForNews, 3e5);

// ---- how fresh the forecast is; the local app can refresh it ------------------------------------

function freshness(today) {
  const made = new Date(today.generated), hours = (Date.now() - made) / 3.6e6;
  const when = made.toLocaleString([], { weekday: 'short', day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit' });
  const text = html('span', {}, `Forecast made ${when}, from river levels up to ${dayLabel(today.issued)}.`,
    hours > 36 ? html('strong', {}, ' This is out of date.') : null, today.missing.length ? ` Unavailable this time: ${today.missing.join(', ')}.` : null);
  const box = html('div', { class: 'stale' }, text);
  poll(box, text);
  return box;
}

async function poll(box, text) {
  let status;
  try {
    const reply = await fetch('api/status');
    if (!reply.ok) return;  // a plain web host: the forecast is refreshed on a schedule instead
    status = await reply.json();
  } catch { return; }
  const start = async () => { await fetch('api/refresh', { method: 'POST' }); poll(box, text); };
  if (!status.running) {
    box.replaceChildren(text, html('button', { class: 'btn', type: 'button', onclick: start }, 'Update now'),
      ...(status.error ? [html('strong', {}, `The last update failed: ${status.error}`)] : []));
    return;
  }
  const bar = html('progress', { max: 1, 'aria-label': 'Update progress' }), step = html('span');
  box.replaceChildren(text, bar, step);
  while (box.isConnected || status.running) {
    step.textContent = `${status.text}…`;
    if (status.share) bar.value = status.share; else bar.removeAttribute('value');
    await new Promise(done => setTimeout(done, 1200));
    try { status = await (await fetch('api/status')).json(); } catch { return; }
    if (!status.running) break;
  }
  if (!status.error) { cache.clear(); if (box.isConnected) route(); } else poll(box, text);
}

// ---- one river ---------------------------------------------------------------------------------

let forecaster;
async function riverPage(id) {
  const [profile, live, today, map, checked] = await Promise.all([load(`data/rivers/${id}.json`), load(`live/rivers/${id}.json`), load('live/today.json'), load('data/map.json'), load('data/overflow.json')]);
  forecaster ??= Forecaster.load().catch(error => { forecaster = null; throw error; });
  const river = new River(await forecaster, profile, live);
  const plain = river.ask(), column = k => plain.flow.map(row => row[k]), middle = column(MIDDLE), summary = today.rivers[id];
  const chances = river.chance(plain.z, profile.high), flood = river.flood(plain.z);
  const peak = middle.indexOf(Math.max(...middle));

  const star = html('button', { class: 'btn', type: 'button', onclick: () => {
    watched.has(id) ? watched.delete(id) : watched.add(id);
    memory.set('watched', [...watched]); label();
  } });
  const label = () => { star.textContent = watched.has(id) ? 'In your rivers' : 'Add to your rivers'; star.setAttribute('aria-pressed', watched.has(id)); };
  label();
  const copy = html('button', { class: 'btn', type: 'button', onclick: async () => {
    try { await navigator.clipboard.writeText(location.href); copy.textContent = 'Link copied'; } catch { copy.textContent = 'Could not copy'; }
    setTimeout(() => { copy.textContent = 'Copy link'; }, 1800);
  } }, 'Copy link');

  const now = live.now, facts = html('div', { class: 'facts' },
    fact(now ? flowText(now.flow) : flowText(summary.flow), now ? `Now, read ${new Date(now.time).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}` : summary.age ? `Last reading, ${summary.age + 1} days ago` : 'Yesterday’s average'),
    fact(flowText(middle[peak]), `Predicted peak, ${dayName(addDays(live.issued, peak + 1), 'long')}`),
    fact(percent(flood.week), 'Chance of flooding this week'));
  const [bx, by, bw, bh] = boxOf(profile);
  const locator = svg('svg', { class: 'locator', preserveAspectRatio: 'xMidYMid slice', viewBox: `${bx} ${by} ${bw} ${bh}`, role: 'img', 'aria-label': `The land that drains into this river: ${Math.round(profile.area_km2).toLocaleString('en-US')} square kilometres` },
    map.states.map(s => svg('path', { class: 'state', d: s.path })), svg('path', { class: 'basin', d: profile.outline }), svg('circle', { cx: profile.x, cy: profile.y, r: bw / 45, fill: 'var(--down)' }));

  main.replaceChildren(html('div', { class: 'wrap stack' },
    html('section', { class: 'river-head' }, html('div', {},
      html('p', { class: 'small' }, html('a', { href: '#/' }, 'All rivers')),
      html('h1', {}, profile.river), html('p', { class: 'soft', style: 'font-size:18px;margin:4px 0 20px' }, profile.place),
      html('p', { class: 'verdict' }, verdict(middle, summary.flow, live.issued, summary.now?.flow)), facts,
      live.flow_age > 2 ? html('p', { class: 'note', style: 'margin-top:18px' }, `The gauge has not reported flow for ${live.flow_age} days, often because of ice. The prediction runs on weather alone since then, so its range is wider.`) : null),
    html('div', { style: 'display:grid;gap:10px;justify-items:start' }, locator, html('div', { class: 'row noprint' }, star, copy, html('button', { class: 'btn', type: 'button', onclick: () => download(river, plain, chances, flood) }, 'Download')))),
    weekTable(river, plain, chances, flood),
    floodPanel(river, plain, flood, summary, checked),
    chartPanel(river, plain),
    html('div', { class: 'two' }, whatIf(river, plain, flood), html('div', { style: 'display:grid;gap:18px;align-content:start' }, sourcesPanel(river), aboutPanel(profile))),
    replayPanel(profile), trackPanel(profile)));
}

const fact = (value, label) => html('div', {}, html('b', { class: 'num' }, value), html('span', { class: 'soft small' }, label));

function boxOf(profile) {
  const xy = [...profile.outline.matchAll(/(-?[\d.]+),(-?[\d.]+)/g)].map(m => [+m[1], +m[2]]);
  const xs = xy.map(p => p[0]), ys = xy.map(p => p[1]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const width = Math.max(70, (Math.max(...xs) - Math.min(...xs)) * 2.6, (Math.max(...ys) - Math.min(...ys)) * 3.4);
  return [cx - width / 2, cy - width * 0.357, width, width * 0.714];
}

const sky = d => d.snow + d.liquid <= 0.2 ? 'Dry' : d.snow > d.liquid ? (d.snow > 1 ? 'Snow' : 'Light snow') : d.liquid > 15 ? 'Heavy rain' : d.liquid > 1 ? 'Rain' : 'Light rain';

function weekTable(river, plain, chances, flood) {
  const { live, coming } = river;
  return html('section', {}, html('h2', {}, 'The next seven days'), html('div', { class: 'tablewrap' }, html('table', {},
    html('thead', {}, html('tr', {}, html('th', {}, 'Day'), html('th', { class: 'r' }, `Predicted flow, ${flowUnit()}`), html('th', { class: 'r' }, '9 in 10 chance it is between'),
      html('th', { class: 'r' }, 'Flood chance'), html('th', { class: 'r hide-s' }, 'High-water chance'), html('th', { class: 'hide-s' }, 'Weather'))),
    html('tbody', {}, plain.flow.map((q, i) => {
      const date = addDays(live.issued, i + 1), [rain, hot, cold] = coming[i];
      return html('tr', {}, html('td', {}, html('strong', {}, i === 0 ? 'Today' : dayName(date)), html('span', { class: 'soft small', style: 'white-space:nowrap' }, ` ${dayLabel(date)}`)),
        html('td', { class: 'r num' }, html('strong', { style: 'font-size:18px' }, flowText(q[MIDDLE], true))), html('td', { class: 'r num' }, `${flowText(q[1], true)} to ${flowText(q[7], true)}`),
        html('td', { class: 'r num' }, percent(flood.days[i])), html('td', { class: 'r num hide-s' }, percent(chances[i])),
        html('td', { class: 'hide-s' }, `${sky(plain.days[i])}${rain > 0.2 ? `, ${rainText(rain)}` : ''}, ${tempText(cold)} to ${tempText(hot)}`));
    })))), html('p', { class: 'soft small', style: 'margin-top:10px' }, `High water means a day averaging ${flowText(river.profile.high)} or more, which this river reaches about once every two years.`));
}

// ---- flooding -----------------------------------------------------------------------------------

const ODDS = [[0.03, 'Very unlikely'], [0.1, 'Unlikely'], [0.3, 'Possible'], [0.6, 'A real chance'], [0.9, 'Likely'], [2, 'Very likely']];
const oddsName = p => ODDS.find(([upto]) => p < upto)[1];

function floodPanel(river, plain, flood, summary, checked) {
  const { profile, live } = river, { level, official } = profile.overflow, now = live.now?.flow ?? summary.flow;
  const over = now != null && now >= level, day = i => i === 0 ? 'Today' : dayName(addDays(live.issued, i + 1));
  const record = checked.periods.test.week, [, happened, cases] = record.reliability.reduce((best, row) => Math.abs(row[0] - flood.week) < Math.abs(best[0] - flood.week) ? row : best);
  const words = over ? 'The river is over its flood level now.' : `${oddsName(flood.week)}: a ${percent(flood.week)} chance that it floods this week.`;
  const share = now == null ? null : now / level;
  return html('section', { class: 'panel' }, html('h2', {}, 'Will it flood?'), html('p', { class: 'answer', style: 'min-height:0' }, words),
    html('div', { class: 'odds', role: 'list', 'aria-label': 'Flood chance by day' }, flood.days.map((p, i) => html('div', { role: 'listitem' }, html('b', { class: 'num' }, p < 0.01 ? '<1%' : p > 0.99 && p < 1 ? '>99%' : percent(p)),
      html('i', { 'aria-hidden': 'true' }, html('s', { style: `height:${Math.max(2, p * 100)}%` })), html('span', { class: 'soft small' }, day(i))))),
    html('p', { style: 'margin-top:14px' }, `${official ? 'The National Weather Service counts it as a flood' : 'It is likely to leave its banks'} at about ${flowText(level)}.`,
      share == null ? '' : over ? '' : ` The river is now at ${share < 0.01 ? 'under 1%' : `${Math.round(share * 100)}%`} of that.`),
    html('p', { class: 'soft small', style: 'margin-top:8px' }, official ? '' : 'There is no official flood level for this river. This one is an estimate: the peak it reaches about every second year. ',
      `The chance is for the highest moment of the day, not the day’s average. ${flood.week === 1 ? 'The gauge has already read that much, so that day is certain. ' : `Tested on ${record.cases.toLocaleString('en-US')} past weeks: when the chance was close to this one, a flood followed ${percent(happened)} of the time (${cases.toLocaleString('en-US')} weeks, with the weather known; real weather forecasts make it less sure). `}For official warnings see `,
      html('a', { href: 'https://water.noaa.gov/', rel: 'noopener', target: '_blank' }, 'water.noaa.gov'), '.'));
}

const LEVELS = { action: 'Action level', minor: 'Minor flood', moderate: 'Moderate flood', major: 'Major flood' };

function chartOptions(river, back) {
  const { live, profile } = river, from = LOOKBACK - back, first = addDays(live.first, from);
  const all = [...weatherFeatures(live.weather, live.first, profile.lat, live.pack, live.wet)].slice(from);
  const usual = all.map((_, i) => {
    const date = new Date(addDays(first, i) + 'T00:00:00Z'), day = (date - Date.UTC(date.getUTCFullYear(), 0, 1)) / 864e5;
    const place = Math.max(0, Math.min(52, (day - 3) / 7)), a = Math.floor(place), b = Math.min(52, a + 1), mix = k => profile.usual[a][k] + (profile.usual[b][k] - profile.usual[a][k]) * (place - a);
    return { low: mix(2), high: mix(4) };
  });
  const levels = Object.keys(profile.levels).length ? Object.entries(profile.levels).map(([k, flow]) => ({ name: LEVELS[k], flow })) : [{ name: 'Overflow level, estimated', flow: profile.overflow.level }];
  return { first, flow: live.flow.slice(from), rain: all.map(d => d.liquid + d.snow), snow: all.map(d => d.snow), at: back - 1, usual, levels,
    unit: flowUnit(), format: flowText, rainText, label: `River flow at ${fullName(profile)}: the last ${back} days and the next seven` };
}

const lastKnown = values => { const i = values.findLastIndex(v => v != null); return i === values.length - 1 ? values[i] : null; };

function chartPanel(river, plain) {
  const box = html('div', { class: 'chart' }), official = officialDaily(river.live);
  const paint = back => {
    const o = chartOptions(river, back), anchor = lastKnown(o.flow), at = k => plain.flow.map(row => row[k]);
    const lines = [{ name: 'Predicted', values: at(MIDDLE), from: back, anchor, colour: 'var(--blue)', width: 2.8 }];
    if (official) lines.unshift({ name: 'Official NWS forecast', values: official, from: back, colour: 'var(--orange)', width: 2 });
    hydrograph(box, { ...o, lines, bands: [
      { name: '9 in 10 range', low: at(1), high: at(7), from: back, anchor, colour: 'var(--blue)', opacity: 0.17 },
      { name: 'Even-odds range', low: at(3), high: at(5), from: back, anchor, colour: 'var(--blue)', opacity: 0.26 }] });
    for (const b of seg.children) b.setAttribute('aria-pressed', +b.value === back);
  };
  const seg = html('div', { class: 'seg', role: 'group', 'aria-label': 'History shown' }, [[14, '2 weeks'], [30, '30 days'], [120, '4 months']].map(([v, t]) => html('button', { type: 'button', value: v, onclick: () => paint(v) }, t)));
  queueMicrotask(() => paint(30));
  return html('section', { class: 'panel' }, html('div', { class: 'row apart' }, html('h2', {}, 'River flow and forecast'), seg), box,
    legend([['Measured', 'var(--flow)'], ['Predicted', 'var(--blue)'], ['Likely range', 'color-mix(in srgb,var(--blue) 40%,transparent)', true], ['Usual for the season', 'var(--usual)', true], ['Rain', 'var(--blue)', true], ['Snow', 'var(--gray)', true], ...(official ? [['Official NWS forecast', 'var(--orange)']] : [])]));
}

function officialDaily(live) {
  if (!live.official?.length) return null;
  const sums = Array.from({ length: HORIZON }, () => []);
  for (const { time, flow } of live.official) {
    const i = Math.round((Date.parse(isoDay(Date.parse(time) - 6 * 3.6e6)) - Date.parse(live.issued)) / 864e5) - 1;
    sums[i]?.push(flow);
  }
  const out = sums.map(v => v.length >= 2 ? v.reduce((a, b) => a + b) / v.length : null);
  return out.some(v => v != null) ? out : null;
}

// ---- what if ------------------------------------------------------------------------------------

function whatIf(river, plain, flood) {
  const { live, profile } = river, neutral = { rain: 100, warm: 0, storm: 0, day: 2 }, set = { ...neutral };
  const box = html('div', { class: 'chart' }), answer = html('p', { class: 'answer', role: 'status' });
  const day = i => i === 0 ? 'today' : i === 1 ? 'tomorrow' : dayName(addDays(live.issued, i + 1), 'long');
  const slider = (key, name, min, max, step, text) => {
    const out = html('output'), input = html('input', { type: 'range', min, max, step, id: `if-${key}`, oninput: () => { set[key] = +input.value; paint(); } });
    return { key, input, sync: () => { input.value = set[key]; out.textContent = text(set[key]); }, node: html('label', { for: `if-${key}` }, name, out, input) };
  };
  const sliders = [slider('rain', 'Forecast rain and snow', 0, 300, 10, v => v === 100 ? 'as forecast' : `${v}%`), slider('warm', 'Temperature', -10, 10, 1, v => v ? tempStep(v) : 'as forecast'),
    slider('storm', 'Add a storm', 0, 200, 5, v => v ? rainText(v) : 'none'), slider('day', 'Storm arrives', 0, 6, 1, v => day(v))];
  const presets = [['As forecast', neutral], ['No more rain', { ...neutral, rain: 0 }], ['Big storm', { ...neutral, storm: 75, day: 2 }], ['Sudden thaw', { ...neutral, warm: 8 }]];
  const buttons = presets.map(([name, values]) => html('button', { class: 'btn', type: 'button', onclick: () => { Object.assign(set, values); paint(); } }, name));
  const paint = () => {
    const weather = river.coming.map(([rain, hot, cold], i) => [rain * set.rain / 100 + (i === set.day ? set.storm : 0), hot + set.warm, cold + set.warm]);
    const changed = set.rain !== 100 || set.warm || set.storm, other = changed ? river.ask(weather) : plain;
    for (const s of sliders) s.sync();
    presets.forEach(([, v], i) => buttons[i].setAttribute('aria-pressed', ['rain', 'warm', 'storm'].every(k => v[k] === set[k]) && (!set.storm || v.day === set.day)));
    const o = chartOptions(river, 10), anchor = lastKnown(o.flow), at = (a, k) => a.flow.map(row => row[k]);
    const days = weatherFeatures(weather, river.firstAhead, profile.lat, river.today.pack, river.today.wet);
    days.forEach((d, i) => { o.rain[10 + i] = d.liquid + d.snow; o.snow[10 + i] = d.snow; });
    hydrograph(box, { ...o, usual: null, lines: [{ name: 'As forecast', values: at(plain, MIDDLE), from: 10, anchor, colour: 'var(--blue)' },
      ...(changed ? [{ name: 'With your changes', values: at(other, MIDDLE), from: 10, anchor, colour: 'var(--orange)', width: 3 }] : [])],
      bands: changed ? [{ name: 'Range with your changes', low: at(other, 1), high: at(other, 7), from: 10, anchor, colour: 'var(--orange)', opacity: 0.18 }] : [] });
    const top = a => Math.max(...at(a, MIDDLE)), when = a => at(a, MIDDLE).indexOf(top(a));
    const odds = river.flood(other.z).week;
    const same = flowText(top(other)) === flowText(top(plain)) && when(other) === when(plain);
    answer.textContent = changed
      ? `The river would ${same ? 'still ' : ''}peak near ${flowText(top(other))} ${when(other) < 2 ? '' : 'on '}${day(when(other))}${same ? '' : `, not ${flowText(top(plain))}`}. ${odds === 1 ? 'It is over its flood level already.' : `The chance of flooding would ${percent(odds) === percent(flood.week) ? `stay ${odds < 0.01 ? '' : 'at '}${percent(odds)}` : `be ${percent(odds)} instead of ${percent(flood.week)}`}.`}`
      : `As forecast, the river peaks near ${flowText(top(plain))} ${when(plain) < 2 ? '' : 'on '}${day(when(plain))}. Change the weather to see what it would do instead.`;
  };
  queueMicrotask(paint);
  return html('section', { class: 'panel' }, html('h2', {}, 'What if the weather changes?'), html('div', { class: 'row', style: 'margin-top:14px' }, buttons), answer, box,
    legend([['As forecast', 'var(--blue)'], ['With your changes', 'var(--orange)']]), html('div', { class: 'sliders' }, sliders.map(s => s.node)),
    html('p', { class: 'soft small', style: 'margin-top:12px' }, 'The model answers instantly in your browser. Treat extreme settings as a sketch: it has seen few of them.'));
}

function sourcesPanel(river) {
  const parts = river.sources(), most = Math.max(...parts.map(p => p.total), 1e-6);
  const kinds = [['river', 'Already in the river', 'var(--gray)'], ['melt', 'Melting snow', 'var(--sky)'], ['rain', 'New rain', 'var(--blue)']];
  const sum = k => parts.reduce((a, p) => a + p[k], 0), total = sum('total') || 1, melt = sum('melt') / total, rain = sum('rain') / total;
  const text = rain + melt < 0.08 ? 'This week the river is mostly draining what is already in the ground and the channel.'
    : `${rain >= melt ? 'New rain' : 'Melting snow'} brings ${share(Math.max(rain, melt))} of this week’s water${Math.min(rain, melt) > 0.05 ? `, ${rain >= melt ? 'melting snow' : 'new rain'} ${share(Math.min(rain, melt))}` : ''}.`;
  const pack = river.today.pack;
  return html('section', { class: 'panel' }, html('h2', {}, 'Where the water comes from'), html('p', { style: 'margin:12px 0 14px;font-size:18px' }, text), legend(kinds.map(([, n, c]) => [n, c, true])),
    html('div', { class: 'bars' }, parts.map((p, i) => {
      const date = addDays(river.live.issued, i + 1);
      const line = html('div', { class: 'line' }, html('span', {}, i ? dayName(date) : 'Today'), html('div', { class: 'track' }, kinds.map(([k, , c]) => p[k] / most > 0.004 ? html('i', { style: `width:${p[k] / most * 100}%;background:${c}` }) : null)), html('span', { class: 'r num' }, flowText(p.total, true)));
      line.addEventListener('pointermove', e => showTip(e, dayName(date, 'long'), kinds.map(([k, n, c]) => [n, flowText(p[k]), c])));
      line.addEventListener('pointerleave', hideTip);
      return line;
    })), html('p', { class: 'soft small', style: 'margin-top:16px' }, `Found by asking the model again without the rain, and without the snow. ${pack > 1 ? `About ${rainText(pack)} of water is stored as snow on this catchment, by our estimate.` : 'There is almost no snow on this catchment now.'}`));
}

// ---- past floods ---------------------------------------------------------------------------------

function replayPanel(profile) {
  const events = profile.replays;
  if (!events.length) return null;
  let event = events[0], step = 0, timer;
  const box = html('div', { class: 'chart' }), answer = html('p', { class: 'answer', role: 'status', style: 'min-height:3em' });
  const input = html('input', { type: 'range', min: 0, step: 1, id: 'replay', 'aria-label': 'Day the forecast was made', oninput: () => { stop(); step = +input.value; paint(); } });
  const play = html('button', { class: 'btn', type: 'button', onclick: () => {
    if (timer) return stop();
    if (step >= event.runs.length - 1) step = 0;
    play.textContent = 'Pause';
    timer = setInterval(() => { if (step >= event.runs.length - 1 || !box.isConnected) return stop(); step++; paint(); }, 650);
  } }, 'Play');
  const stop = () => { clearInterval(timer); timer = null; play.textContent = 'Play'; };
  const buttons = events.map(e => html('button', { class: 'btn', type: 'button', onclick: () => choose(e) }, new Date(e.peak_day + 'T00:00:00Z').toLocaleDateString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' })));
  const choose = e => { stop(); event = e; const peak = (Date.parse(e.peak_day) - Date.parse(e.first)) / 864e5; step = Math.max(0, e.runs.findIndex(r => r.at === peak - 3)); input.max = e.runs.length - 1; paint(); };
  const paint = () => {
    input.value = step;
    buttons.forEach((b, i) => b.setAttribute('aria-pressed', events[i] === event));
    const run = event.runs[step], peak = (Date.parse(event.peak_day) - Date.parse(event.first)) / 864e5, at = k => run.q.map(row => row[k]), ahead = peak - run.at;
    const flow = event.flow.map((v, i) => i <= run.at ? v : null), anchor = event.flow[run.at];
    hydrograph(box, { first: event.first, flow, after: event.flow, rain: event.rain, at: run.at, usual: null, unit: flowUnit(), format: flowText, rainText,
      levels: Object.entries(profile.levels).map(([k, f]) => ({ name: LEVELS[k], flow: f })), label: `Forecast made on ${addDays(event.first, run.at)} against what happened`,
      lines: [{ name: 'Predicted that day', values: at(2), from: run.at + 1, anchor, colour: 'var(--blue)', width: 2.8 }],
      bands: [{ name: '9 in 10 range', low: at(0), high: at(4), from: run.at + 1, anchor, colour: 'var(--blue)', opacity: 0.17 }, { low: at(1), high: at(3), from: run.at + 1, anchor, colour: 'var(--blue)', opacity: 0.26 }] });
    const q = run.q[ahead - 1];
    answer.textContent = q ? `${ahead} ${ahead === 1 ? 'day' : 'days'} before the peak, the model said ${flowText(q[2])} (range ${flowText(q[0], true)} to ${flowText(q[4], true)}). The river reached ${flowText(event.peak)}.`
      : ahead > 0 ? `${ahead} days before the peak: too early to see it in a seven-day forecast.` : ahead === 0 ? `The day of the peak: ${flowText(event.peak)}.` : `${-ahead} ${ahead === -1 ? 'day' : 'days'} after the peak.`;
  };
  queueMicrotask(() => choose(events[0]));
  return html('section', { class: 'panel' }, html('h2', {}, 'Replay a real flood'), html('p', { class: 'soft', style: 'margin:8px 0 14px;max-width:75ch' }, 'Step through this river’s biggest recent floods, day by day, and see what the model said before they came. It never trained on these years.'),
    html('div', { class: 'row' }, buttons), answer, box, html('div', { class: 'row', style: 'margin-top:12px;flex-wrap:nowrap' }, play, input),
    legend([['Known that day', 'var(--flow)'], ['Predicted that day', 'var(--blue)'], ['What happened', 'var(--gray)']]),
    html('p', { class: 'soft small', style: 'margin-top:10px' }, events.some(e => e.weather === 'forecast') ? 'Floods since October 2025 use the weather forecasts exactly as issued at the time. Earlier ones use the weather that was measured, so they show the river model at its best.' : 'These replays use the weather that was measured, so they show the river model at its best.'));
}

function trackPanel(profile) {
  const names = { forecaster: 'This model', regression: 'Regression', original_lstm: 'Original LSTM', original_ann: 'Original ANN', persistence: 'Tomorrow is like today' };
  const cell = v => v == null || Number.isNaN(v) ? 'n/a' : v < 0 ? 'below 0' : v.toFixed(2);
  const best = [0, 1, 2].map(i => Math.max(...Object.keys(names).map(k => profile.track[k][i])));
  return html('section', {}, html('h2', {}, 'Track record on this river'), html('p', { class: 'soft', style: 'margin-top:8px;max-width:75ch' }, 'Score on 2014 to 2024, years no method trained on. 1 is perfect; 0 is no better than always guessing the average flow.'),
    html('div', { class: 'tablewrap' }, html('table', { style: 'max-width:680px' }, html('thead', {}, html('tr', {}, html('th', {}, 'Method'), ['1 day ahead', '3 days', '7 days'].map(t => html('th', { class: 'r' }, t)))),
      html('tbody', {}, Object.entries(names).map(([k, name]) => html('tr', {}, html('td', {}, k === 'forecaster' ? html('strong', {}, name) : name), profile.track[k].map((v, i) => html('td', { class: 'r num' }, v === best[i] ? html('strong', {}, cell(v)) : cell(v)))))))));
}

function aboutPanel(p) {
  const area = metric ? `${Math.round(p.area_km2).toLocaleString('en-US')} km²` : `${Math.round(p.area_km2 / 2.58999).toLocaleString('en-US')} square miles`;
  const height = metric ? `${p.elevation_m} m` : `${Math.round(p.elevation_m * 3.28084).toLocaleString('en-US')} ft`;
  return html('section', { class: 'panel' }, html('h2', {}, 'About this river'), html('div', { class: 'facts' }, fact(area, 'drain into it here'), fact(height, 'average height'), fact(rainText(p.rain_mm_year), 'rain and snow a year'),
    fact(share(p.snow_share), 'of that falls as snow'), fact(share(p.forest), 'forest'), fact(flowText(p.record), `highest day since 1980, ${new Date(p.record_day + 'T00:00:00Z').toLocaleDateString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' })}`)),
    html('p', { style: 'margin-top:18px' }, html('a', { href: `https://waterdata.usgs.gov/monitoring-location/USGS-${p.id}/` }, `USGS gauge ${p.id}`), p.nws_id ? [' · ', html('a', { href: `https://water.noaa.gov/gauges/${p.nws_id.toLowerCase()}` }, 'Official NWS page')] : null));
}

function download(river, plain, chances, flood) {
  const rows = [['date', 'predicted_cfs', 'low_5pct_cfs', 'high_95pct_cfs', 'flood_chance', 'high_water_chance', 'rain_mm', 'tmax_c', 'tmin_c'],
    ...plain.flow.map((q, i) => [addDays(river.live.issued, i + 1), q[MIDDLE].toFixed(2), q[1].toFixed(2), q[7].toFixed(2), flood.days[i].toFixed(4), chances[i].toFixed(4), ...river.coming[i]])];
  const url = URL.createObjectURL(new Blob([rows.map(r => r.join(',')).join('\n') + '\n'], { type: 'text/csv' }));
  html('a', { href: url, download: `streamflow-${river.profile.id}-${river.live.issued}.csv` }).click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

// ---- moving between pages --------------------------------------------------------------------------

let visit = 0;
async function route() {
  const mine = ++visit, [, page = '', id] = location.hash.split('?')[0].split('/');
  const name = { '': 'home', river: 'home', world: 'world', accuracy: 'accuracy' }[page] ?? 'home';
  for (const a of document.querySelectorAll('.bar nav a')) a.dataset.page === name ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current');
  hideTip();
  try {
    if (page === 'world') await worldPage(main);
    else if (page === 'accuracy') await accuracyPage(main);
    else {
      todayIssued = (await load('live/today.json')).issued;
      if (mine !== visit) return;
      if (page === 'river' && /^\d{8,15}$/.test(id)) await riverPage(id); else await homePage();
    }
    document.title = `${main.querySelector('h1')?.textContent ?? 'Rivers'} · Streamflow`;
  } catch (error) {
    if (mine !== visit) return;
    console.error(error);
    const box = html('div', { class: 'stale' }), text = html('span', {}, 'There is no forecast to show yet.');
    main.replaceChildren(html('div', { class: 'wrap stack' }, html('h1', {}, page === 'river' ? 'This river has no forecast' : 'Nothing to show yet'), html('p', {}, page === 'river' ? html('a', { href: '#/' }, 'See all rivers') : 'The first update takes about two minutes.'), box));
    box.append(text);
    poll(box, text);
  }
}

const units = document.getElementById('units'), theme = document.getElementById('theme');
const dark = () => (document.documentElement.dataset.theme ?? (matchMedia('(prefers-color-scheme:dark)').matches ? 'dark' : 'light')) === 'dark';
const chrome = () => {
  units.textContent = metric ? 'Metric' : 'US units';
  units.setAttribute('aria-label', `Units: ${metric ? 'metric' : 'US'}. Press to change`);
  theme.textContent = dark() ? 'Light' : 'Dark';
  theme.setAttribute('aria-label', `Switch to ${dark() ? 'light' : 'dark'} colours`);
};
units.addEventListener('click', () => { metric = !metric; memory.set('metric', metric); chrome(); const y = scrollY; route().then(() => scrollTo(0, y)); });
theme.addEventListener('click', () => { const next = dark() ? 'light' : 'dark'; document.documentElement.dataset.theme = next; try { localStorage.theme = next; } catch { /* private window */ } chrome(); });
chrome();
addEventListener('hashchange', () => { scrollTo(0, 0); route().then(() => main.focus({ preventScroll: true })); });
route();
