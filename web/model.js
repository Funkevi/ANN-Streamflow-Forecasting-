// The forecaster in the browser. Same sums as streamflow/features.py and streamflow/infer.py;
// tests/test_app.py checks that the numbers match.

export const LOOKBACK = 120, HORIZON = 7, MIDDLE = 4;
export const QUANTILES = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99];
const SNOW_BELOW = -1, RAIN_ABOVE = 3, MELT_RATE = 3, WET_MEMORY = 200;

const DAY = 86400000;
export const dayOf = text => Date.parse(text + 'T00:00:00Z');
export const isoDay = ms => new Date(ms).toISOString().slice(0, 10);
export const addDays = (text, n) => isoDay(dayOf(text) + n * DAY);
const dayOfYear = ms => Math.round((ms - Date.UTC(new Date(ms).getUTCFullYear(), 0, 1)) / DAY) + 1;

function evaporation(tmax, tmin, latitude, day) {
  const phi = latitude * Math.PI / 180, angle = 2 * Math.PI * day / 365;
  const tilt = 0.409 * Math.sin(angle - 1.39), distance = 1 + 0.033 * Math.cos(angle);
  const sunset = Math.acos(Math.min(1, Math.max(-1, -Math.tan(phi) * Math.tan(tilt))));
  const radiation = 37.586 * distance *
    (sunset * Math.sin(phi) * Math.sin(tilt) + Math.cos(phi) * Math.cos(tilt) * Math.sin(sunset));
  return Math.max(0.0023 * 0.408 * radiation * ((tmax + tmin) / 2 + 17.8) * Math.sqrt(Math.max(tmax - tmin, 0)), 0);
}

// weather: [[rain mm, tmax C, tmin C], ...]. Returns one 9-number input per day, with the
// melt, snowpack and wetness of that day alongside.
export function weatherFeatures(weather, firstDay, latitude, pack, wet) {
  const keep = Math.exp(-1 / WET_MEMORY), start = dayOf(firstDay);
  return weather.map(([rain, tmax, tmin], i) => {
    const day = dayOfYear(start + i * DAY), t = (tmax + tmin) / 2;
    const share = Math.min(1, Math.max(0, (t - SNOW_BELOW) / (RAIN_ABOVE - SNOW_BELOW)));
    const liquid = rain * share, snow = rain * (1 - share);
    pack += snow;
    const melt = Math.min(pack, MELT_RATE * Math.max(t, 0));
    pack -= melt;
    wet = keep * wet + (1 - keep) * (liquid + melt);
    const season = 2 * Math.PI * day / 365.25;
    const x = [Math.log1p(liquid), liquid / 20, Math.log1p(melt), Math.log1p(pack) / 3, t / 12,
      evaporation(tmax, tmin, latitude, day) / 4, Math.log1p(wet), Math.sin(season), Math.cos(season)];
    return { x, liquid, snow, melt, pack, wet };
  });
}

export const toZ = (mm, [offset, mean, spread]) => (Math.log(mm + offset) - mean) / spread;
export const fromZ = (z, [offset, mean, spread]) => Math.max(Math.exp(z * spread + mean) - offset, 0);

const sigmoid = v => 1 / (1 + Math.exp(-v));

function linear({ values, shape: [rows, columns] }, x, bias) {
  const out = new Float64Array(rows);
  for (let r = 0, at = 0; r < rows; r++) {
    let sum = bias ? bias.values[r] : 0;
    for (let c = 0; c < columns; c++) sum += values[at++] * x[c];
    out[r] = sum;
  }
  return out;
}

function lstmStep(x, h, c, ih, hh, b) {
  const size = h.length, a = linear(ih, x, b), r = linear(hh, h);
  const h2 = new Float64Array(size), c2 = new Float64Array(size);
  for (let i = 0; i < size; i++) {
    const gate = k => a[k * size + i] + r[k * size + i];
    c2[i] = sigmoid(gate(1)) * c[i] + sigmoid(gate(0)) * Math.tanh(gate(2));
    h2[i] = sigmoid(gate(3)) * Math.tanh(c2[i]);
  }
  return [h2, c2];
}

export class Forecaster {
  constructor(index, buffer) {
    const all = new Float32Array(buffer);
    this.members = [];
    for (const [name, { at, shape }] of Object.entries(index)) {
      const part = { values: all.subarray(at, at + shape.reduce((a, b) => a * b, 1)), shape };
      if (name === 'stretch') { this.stretch = part.values; continue; }
      const [member, key] = name.split('/');
      (this.members[member] ??= {})[key] = part;
    }
  }

  static async load(base = 'model/') {
    const [index, blob] = await Promise.all([
      fetch(base + 'weights.json').then(r => r.json()), fetch(base + 'weights.bin').then(r => r.arrayBuffer())]);
    return new Forecaster(index, blob);
  }

  // Read the past once; decode() can then be run many times for different futures.
  encode(inputs, z, facts) {
    let anchor = 0;
    for (const v of z) if (v != null) anchor = v;
    const members = this.members.map(w => {
      const fixed = facts.map((v, i) => (v - w.facts_mean.values[i]) / w.facts_std.values[i]);
      const place = Array.from(linear(w.embed_w, fixed, w.embed_b), Math.tanh);
      let h = new Float64Array(w.enc_hh.shape[1]), c = new Float64Array(h.length);
      inputs.forEach((x, t) => {
        const seen = z[t] != null;
        [h, c] = lstmStep([...x, seen ? z[t] : 0, seen ? 1 : 0, ...place], h, c, w.enc_ih, w.enc_hh, w.enc_b);
      });
      return { place, h: linear(w.bh_w, h, w.bh_b).map(Math.tanh), c: linear(w.bc_w, c, w.bc_b) };
    });
    return { anchor, members };
  }

  // Returns [day][quantile] in standardised log flow.
  decode({ anchor, members }, future) {
    const total = future.map(() => new Float64Array(QUANTILES.length));
    members.forEach(({ place, h, c }, m) => {
      const w = this.members[m];
      future.forEach((x, t) => {
        [h, c] = lstmStep([...x, anchor, ...place], h, c, w.dec_ih, w.dec_hh, w.dec_b);
        const raw = linear(w.out_w, linear(w.mix_w, h, w.mix_b).map(v => Math.max(v, 0)), w.out_b);
        const gap = Array.from(raw, v => Math.log1p(Math.exp(-Math.abs(v))) + Math.max(v, 0));
        const middle = anchor + raw[MIDDLE];
        total[t][MIDDLE] += middle;
        for (let k = MIDDLE + 1, sum = 0; k < raw.length; k++) total[t][k] += middle + (sum += gap[k]);
        for (let k = MIDDLE - 1, sum = 0; k >= 0; k--) total[t][k] += middle - (sum += gap[k]);
      });
    });
    return total.map((row, t) => {
      const q = Array.from(row, v => v / members.length);
      return q.map((v, k) => q[MIDDLE] + (v - q[MIDDLE]) * this.stretch[t * q.length + k]).sort((a, b) => a - b);
    });
  }
}

// Probability of exceeding a level, from the nine quantiles.
export function chanceAbove(q, level) {
  const last = q.length - 1;
  if (level >= q[last]) return 0.01 * Math.exp(-(level - q[last]) / Math.max(q[last] - q[last - 1], 1e-6) * Math.log(5));
  if (level <= q[0]) return 1 - 0.01 * Math.exp(-(q[0] - level) / Math.max(q[1] - q[0], 1e-6) * Math.log(5));
  let k = 0;
  while (level > q[k + 1]) k++;
  return 1 - (QUANTILES[k] + (QUANTILES[k + 1] - QUANTILES[k]) * (level - q[k]) / (q[k + 1] - q[k]));
}

const logit = p => { p = Math.max(1e-6, Math.min(1 - 1e-6, p)); return Math.log(p / (1 - p)); };
const squash = x => 1 / (1 + Math.exp(-x));

// One river ready for questions: what happens under this weather instead?
export class River {
  constructor(model, profile, live) {
    Object.assign(this, { model, profile, live });
    const { scale, cfs, facts } = profile.model;
    const all = weatherFeatures(live.weather, live.first, profile.lat, live.pack, live.wet);
    this.today = all[LOOKBACK - 1];
    this.state = model.encode(all.slice(0, LOOKBACK).map(d => d.x),
      live.flow.map(v => v == null ? null : toZ(v / cfs, scale)), facts);
    this.coming = live.weather.slice(LOOKBACK);
    this.firstAhead = addDays(live.issued, 1);
  }

  // weather: seven [rain, tmax, tmin]. Returns flows in ft3/s by day and quantile.
  ask(weather = this.coming, pack = this.today.pack) {
    const { scale, cfs } = this.profile.model;
    const days = weatherFeatures(weather, this.firstAhead, this.profile.lat, pack, this.today.wet);
    const z = this.model.decode(this.state, days.map(d => d.x));
    return { z, days, flow: z.map(row => row.map(v => fromZ(v, scale) * cfs)) };
  }

  chance(z, level) {
    const { scale, cfs } = this.profile.model;
    return z.map(row => chanceAbove(row, toZ(level / cfs, scale)));
  }

  // Chance that the river passes its overflow level: each day's peak, and at any time in the week.
  // The same sums as flood_daily and flood_tuned in streamflow/infer.py.
  flood(z) {
    const { level, ratios, tuning } = this.profile.overflow;
    const each = ratios.map(ratio => this.chance(z, level / ratio));
    const raw = z.map((_, d) => each.reduce((sum, chances) => sum + chances[d], 0) / ratios.length);
    const days = raw.map(p => squash(tuning.day[0] + tuning.day[1] * logit(p)));
    const [a, b, c] = tuning.week, any = 1 - raw.reduce((dry, p) => dry * (1 - p), 1);
    if (this.live.flooded != null) days[this.live.flooded] = 1;  // the gauge already read it
    return { days, week: Math.max(squash(a + b * logit(Math.max(...raw)) + c * logit(any)), ...days) };
  }

  // Split each day's likely flow into the river as it stands, melting snow, and new rain.
  sources(weather = this.coming) {
    const dry = weather.map(([, a, b]) => [0, a, b]);
    const middle = answer => answer.flow.map(row => row[MIDDLE]);
    const base = middle(this.ask(dry, 0)), melted = middle(this.ask(dry)), full = middle(this.ask(weather));
    return full.map((total, i) => {
      const melt = Math.max(0, melted[i] - base[i]), rain = Math.max(0, total - Math.max(melted[i], base[i]));
      return { river: Math.max(0, total - melt - rain), melt, rain, total };
    });
  }
}
