// Small SVG charts, drawn at the width of their container.
import { addDays, dayOf } from './model.js';

const NS = 'http://www.w3.org/2000/svg';

export function svg(tag, attributes = {}, ...children) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attributes)) {
    if (k === 'style') node.style.cssText = v; else if (v != null) node.setAttribute(k, v);
  }
  node.append(...children.flat().filter(c => c != null));
  return node;
}

export function html(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attributes)) {
    if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else if (k === 'class') node.className = v;
    else if (k === 'style') node.style.cssText = v;
    else if (v === true) node.setAttribute(k, '');
    else if (v != null && v !== false) node.setAttribute(k, v);
  }
  node.append(...children.flat(3).filter(c => c != null && c !== false));
  return node;
}

// ---- tooltip ------------------------------------------------------------------------------

const tip = document.getElementById('tip');
export function showTip(event, title, rows = []) {
  tip.replaceChildren(html('b', {}, title), ...rows.map(([label, value, colour]) =>
    html('div', {}, html('span', {}, colour ? html('i', { style: `--c:${colour}` }) : null, label), html('strong', {}, value))));
  tip.hidden = false;
  const box = tip.getBoundingClientRect(), gap = 14;
  const x = event.clientX + gap + box.width > innerWidth ? event.clientX - box.width - gap : event.clientX + gap;
  const y = Math.min(innerHeight - box.height - 8, Math.max(8, event.clientY - box.height / 2));
  tip.style.left = Math.max(8, x) + 'px';
  tip.style.top = y + 'px';
}
export const hideTip = () => { tip.hidden = true; };

// ---- helpers ------------------------------------------------------------------------------

const watchers = new WeakMap();
// Draw now and again whenever the container changes width.
export function live(box, draw) {
  watchers.get(box)?.disconnect();
  let width = 0;
  const paint = () => {
    const w = box.clientWidth;
    if (w && w !== width) { width = w; draw(w); }
  };
  const observer = new ResizeObserver(paint);
  observer.observe(box);
  watchers.set(box, observer);
  paint();
}

export function ticks(top, count = 4) {
  if (!(top > 0)) return [0, 1];
  const rough = top / count, power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map(m => m * power).find(s => s >= rough);
  const out = [];
  for (let v = 0; v < top + step * 0.999; v += step) out.push(+v.toPrecision(12));
  return out;
}

const path = points => points.map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`).join('');

// A line that breaks where data is missing.
function lineWithGaps(points) {
  let out = '', pen = false;
  for (const [x, y] of points) {
    if (y == null || Number.isNaN(y)) { pen = false; continue; }
    out += `${pen ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`;
    pen = true;
  }
  return out;
}
const area = (upper, lower) => upper.length ? path(upper) + path([...lower].reverse()).replace('M', 'L') + 'Z' : '';
export const dayName = (text, style = 'short') => new Date(dayOf(text)).toLocaleDateString('en-US', { weekday: style, timeZone: 'UTC' });
export const dayLabel = text => new Date(dayOf(text)).toLocaleDateString('en-US', { day: 'numeric', month: 'short', timeZone: 'UTC' });

// ---- the hydrograph: rain on top, river below, one shared time axis --------------------------

/* options: {
     first: 'YYYY-MM-DD', flow: [number|null], rain: [mm], snow: [mm],
     at: index of the last observed day, bands: [{low, high, colour, opacity, from}], lines: [{values, from, colour, width, name}],
     usual: [{low, high}], levels: [{name, flow}], format(flow), rainText(mm), after: actual flow shown behind a replay } */
export function hydrograph(box, o) {
  live(box, width => {
    const wet = o.rain.length > 0, days = o.days ?? Math.max(o.flow.length, o.rain.length), narrow = width < 560;
    const right = 14, rainTop = wet ? 22 : 0, rainHeight = wet ? 52 : 0, top = wet ? rainTop + rainHeight + 34 : 30;
    const height = narrow ? 360 : 430, bottom = height - 28;
    const seen = [...o.flow, ...(o.after ?? []), ...o.bands.flatMap(b => b.high), ...o.lines.flatMap(l => l.values), ...(o.usual ?? []).map(u => u.high * (wet ? 0 : 1))].filter(v => v != null);
    const scale = ticks(Math.max(...seen, 1e-6) * 1.04, 4), most = scale.at(-1);
    const Y = v => bottom - (Math.min(v, most) / most) * (bottom - top);
    const left = Math.max(...scale.map(v => String(o.format(v, true)).length)) * 7.6 + 14;  // room for the longest label
    const step = (width - left - right) / days;
    const X = i => left + (i + 0.5) * step;
    const wettest = Math.max(...o.rain, 10);
    const root = svg('svg', { viewBox: `0 0 ${width} ${height}`, height, role: 'img', 'aria-label': o.label });

    if (wet) root.append(svg('text', { x: 0, y: 13, class: 'strong' }, 'Rain and snow'));
    o.rain.forEach((mm, i) => {
      if (!(mm > 0.1)) return;
      const w = Math.max(1.5, Math.min(step - 2, 18)), h = mm / wettest * rainHeight, s = (o.snow?.[i] ?? 0) / wettest * rainHeight;
      const faint = i > o.at ? 0.62 : 1;
      if (h - s > 0.3) root.append(svg('rect', { x: X(i) - w / 2, y: rainTop + rainHeight - (h - s), width: w, height: h - s, rx: Math.min(2, w / 3), style: `fill:var(--blue);opacity:${faint}` }));
      if (s > 0.3) root.append(svg('rect', { x: X(i) - w / 2, y: rainTop + rainHeight - h, width: w, height: s, rx: Math.min(2, w / 3), style: `fill:var(--gray);opacity:${faint}` }));
    });
    const peak = o.rain.indexOf(Math.max(...o.rain));
    if (o.rain[peak] > 1) root.append(svg('text', { x: Math.min(width - 60, Math.max(left + 90, X(peak))), y: rainTop - 9, 'text-anchor': 'middle' }, o.rainText(o.rain[peak])));
    if (wet) root.append(svg('line', { x1: left, x2: width - right, y1: rainTop + rainHeight, y2: rainTop + rainHeight, class: 'grid' }));

    root.append(svg('text', { x: 0, y: top - 13, class: 'strong' }, `River flow, ${o.unit}`));
    for (const v of scale) {
      root.append(svg('line', { x1: left, x2: width - right, y1: Y(v), y2: Y(v), class: 'grid' }),
        svg('text', { x: left - 8, y: Y(v) + 4, 'text-anchor': 'end' }, o.format(v, true)));
    }
    if (o.usual) root.append(svg('path', { d: area(o.usual.map((u, i) => [X(i), Y(u.high)]), o.usual.map((u, i) => [X(i), Y(u.low)])), style: 'fill:var(--usual)' }));

    const gap = Math.max(1, Math.ceil(days / Math.max(3, Math.floor((width - left) / 84))));
    for (let i = days - 1 - (days - 1 - o.at) % gap; i >= 0; i -= gap) {
      if (X(i) > left + 10 && X(i) < width - 22) root.append(svg('text', { x: X(i), y: height - 8, 'text-anchor': 'middle' }, dayLabel(addDays(o.first, i))));
    }
    const edge = left + (o.at + 1) * step;
    root.append(svg('line', { x1: edge, x2: edge, y1: Math.max(0, rainTop - 2), y2: bottom, style: 'stroke:var(--gray);stroke-width:1' }));
    if (width - edge > 70) root.append(svg('text', { x: edge + 7, y: top + 2, class: 'strong' }, 'Forecast'));

    const placed = [];
    for (const { name, flow } of o.levels ?? []) {
      if (flow > most) continue;
      root.append(svg('line', { x1: left, x2: width - right, y1: Y(flow), y2: Y(flow), style: 'stroke:var(--soft);stroke-width:1.5;stroke-dasharray:6 4' }));
      if (placed.every(y => Math.abs(y - Y(flow)) > 15)) {
        placed.push(Y(flow));
        root.append(svg('text', { x: left + 6, y: Y(flow) - 5, style: 'font-weight:600' }, `${name}, ${o.format(flow, true)}`));
      }
    }
    for (const b of o.bands) {
      const start = b.from > 0 && b.anchor != null ? [[X(b.from - 1), Y(b.anchor)]] : [];
      root.append(svg('path', { d: area([...start, ...b.high.map((v, i) => [X(b.from + i), Y(v)])], [...start, ...b.low.map((v, i) => [X(b.from + i), Y(v)])]), style: `fill:${b.colour};opacity:${b.opacity}` }));
    }
    if (o.after) root.append(svg('path', { d: lineWithGaps(o.after.map((v, i) => [X(i), v == null ? null : Y(v)])), style: 'fill:none;stroke:var(--gray);stroke-width:2;stroke-linejoin:round' }));
    root.append(svg('path', { d: lineWithGaps(o.flow.map((v, i) => [X(i), v == null ? null : Y(v)])), style: 'fill:none;stroke:var(--flow);stroke-width:2.2;stroke-linejoin:round' }));
    for (const l of o.lines) {
      const start = l.anchor != null ? [[X(l.from - 1), Y(l.anchor)]] : [];
      root.append(svg('path', { d: lineWithGaps([...start, ...l.values.map((v, i) => [X(l.from + i), v == null ? null : Y(v)])]), style: `fill:none;stroke:${l.colour};stroke-width:${l.width ?? 2.4};stroke-linejoin:round;stroke-linecap:round` }));
    }

    const cross = svg('line', { y1: rainTop, y2: bottom, style: 'stroke:var(--ink);stroke-width:1;opacity:0' });
    const cover = svg('rect', { x: left, y: 0, width: width - left - right, height: bottom, fill: 'transparent' });
    cover.addEventListener('pointermove', event => {
      const i = Math.min(days - 1, Math.max(0, Math.floor((event.clientX - root.getBoundingClientRect().left - left) / step)));
      cross.setAttribute('x1', X(i)); cross.setAttribute('x2', X(i)); cross.style.opacity = 0.5;
      const date = addDays(o.first, i), rows = [];
      if (o.flow[i] != null) rows.push(['Measured', o.format(o.flow[i]), 'var(--gray)']);
      else if (o.after?.[i] != null) rows.push(['What happened', o.format(o.after[i]), 'var(--gray)']);
      for (const l of o.lines) if (l.values[i - l.from] != null) rows.push([l.name, o.format(l.values[i - l.from]), l.colour]);
      for (const b of o.bands) if (b.name && b.low[i - b.from] != null) rows.push([b.name, `${o.format(b.low[i - b.from], true)} to ${o.format(b.high[i - b.from], true)}`]);
      if (o.rain[i] != null) rows.push([o.snow?.[i] > o.rain[i] / 2 ? 'Snow (as water)' : 'Rain', o.rainText(o.rain[i])]);
      showTip(event, `${dayName(date, 'long')}, ${dayLabel(date)}`, rows);
    });
    cover.addEventListener('pointerleave', () => { cross.style.opacity = 0; hideTip(); });
    root.append(cross, cover);
    box.replaceChildren(root);
  });
}

// ---- tiny forecast for cards ----------------------------------------------------------------

export function spark(recent, low, middle, high) {
  const width = 320, height = 74, all = [...recent.filter(v => v != null), ...high], most = Math.max(...all, 1e-6);
  const count = recent.length + middle.length, X = i => 2 + i * (width - 4) / (count - 1), Y = v => height - 4 - v / most * (height - 10);
  const from = recent.length, lastSeen = recent.findLastIndex(v => v != null);
  const anchor = lastSeen >= 0 ? [[X(lastSeen), Y(recent[lastSeen])]] : [];
  const up = [...anchor, ...high.map((v, i) => [X(from + i), Y(v)])], down = [...anchor, ...low.map((v, i) => [X(from + i), Y(v)])];
  return svg('svg', { viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: 'none', 'aria-hidden': 'true' },
    svg('path', { d: area(up, down), style: 'fill:var(--blue);opacity:.2' }),
    svg('path', { d: lineWithGaps(recent.map((v, i) => [X(i), v == null ? null : Y(v)])), 'vector-effect': 'non-scaling-stroke', style: 'fill:none;stroke:var(--flow);stroke-width:2' }),
    svg('path', { d: path([...anchor, ...middle.map((v, i) => [X(from + i), Y(v)])]), 'vector-effect': 'non-scaling-stroke', style: 'fill:none;stroke:var(--blue);stroke-width:2.4' }));
}

// ---- plain line chart with labels at the ends -------------------------------------------------

/* series: [{name, values, colour, strong}], x: labels, low/high: y range, format(v), diagonal */
export function lines(box, { x, series, low = 0, high = 1, count = 5, format, label, xTitle, diagonal, side = 150 }) {
  live(box, width => {
    const narrow = width < 520, left = 44, right = narrow ? 14 : side, top = 12, height = narrow ? 300 : 330, bottom = height - 44;
    const X = i => left + i * (width - left - right) / (x.length - 1), Y = v => bottom - (Math.max(low, Math.min(high, v)) - low) / (high - low) * (bottom - top);
    const root = svg('svg', { viewBox: `0 0 ${width} ${height}`, height, role: 'img', 'aria-label': label });
    for (let i = 0; i <= count; i++) {
      const v = low + (high - low) * i / count;
      root.append(svg('line', { x1: left, x2: width - right, y1: Y(v), y2: Y(v), class: 'grid' }), svg('text', { x: left - 8, y: Y(v) + 4, 'text-anchor': 'end' }, format(v)));
    }
    x.forEach((name, i) => root.append(svg('text', { x: X(i), y: bottom + 19, 'text-anchor': 'middle' }, name)));
    root.append(svg('text', { x: (left + width - right) / 2, y: height - 4, 'text-anchor': 'middle' }, xTitle));
    if (diagonal) root.append(svg('path', { d: path(diagonal.map((v, i) => [X(i), Y(v)])), style: 'fill:none;stroke:var(--gray);stroke-width:1.4' }));
    for (const s of [...series].sort((a, b) => !!a.strong - !!b.strong)) {
      root.append(svg('path', { d: lineWithGaps(s.values.map((v, i) => [X(i), v == null ? null : Y(v)])), style: `fill:none;stroke:${s.colour};stroke-width:${s.strong ? 3.2 : 2};stroke-linejoin:round` }));
      if (s.strong || s.dots) s.values.forEach((v, i) => root.append(svg('circle', { cx: X(i), cy: Y(v), r: 4.5, style: `fill:${s.colour};stroke:var(--panel);stroke-width:2` })));
    }
    if (!narrow) {
      const ends = series.map(s => ({ s, y: Y(s.values.at(-1)) })).sort((a, b) => a.y - b.y);
      for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 17);
      const over = ends.length ? ends.at(-1).y - bottom : 0;
      for (const e of ends) root.append(svg('text', { x: width - right + 12, y: e.y + 4 - Math.max(0, over), class: e.s.strong ? 'strong' : '' }, e.s.name));
    }
    const cover = svg('rect', { x: left - 12, y: 0, width: width - left - right + 24, height: bottom, fill: 'transparent' });
    cover.addEventListener('pointermove', event => {
      const i = Math.round((event.clientX - root.getBoundingClientRect().left - left) / ((width - left - right) / (x.length - 1)));
      if (x[i] == null) return;
      showTip(event, `${xTitle}: ${x[i]}`, series.map(s => [s.name, format(s.values[i], true), s.colour]));
    });
    cover.addEventListener('pointerleave', hideTip);
    root.append(cover);
    box.replaceChildren(root);
  });
}

export const legend = items => html('div', { class: 'legend' }, items.map(([name, colour, box]) =>
  html('span', {}, html('i', { class: box ? 'box' : '', style: `--c:${colour}` }), name)));
