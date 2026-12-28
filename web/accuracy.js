// How good the forecasts are, drawn from results/*.json without any numbers typed in by hand.
import { html, lines, legend } from './charts.js';
import { load, share } from './app.js';

const DAYS = ['1', '2', '3', '4', '5', '6', '7'];
const STYLE = {
  forecaster: ['This model', 'var(--blue)', true], regression: ['Regression', 'var(--orange)'], original_lstm: ['Original LSTM', 'var(--aqua)'],
  original_ann: ['Original ANN', 'var(--violet)'], persistence: ['Tomorrow is like today', 'var(--gray)'],
  perfect_weather: ['If weather forecasts were perfect', 'var(--violet)'], before_adapting: ['Before adapting', 'var(--orange)'] };
const score = (v, exact) => v == null ? 'n/a' : v.toFixed(exact ? 3 : 1);

function chart(title, text, options, note) {
  const box = html('div', { class: 'chart' });
  queueMicrotask(() => lines(box, options));
  return html('section', { class: 'panel' }, html('h2', {}, title), html('p', { class: 'soft', style: 'margin-top:8px;max-width:75ch' }, text), box,
    legend(options.series.map(s => [s.name, s.colour])), note ? html('p', { class: 'soft small', style: 'margin-top:12px' }, note) : null);
}

const series = (report, names, key) => names.filter(n => report.methods[n]).map(n => ({ name: STYLE[n][0], colour: STYLE[n][1], strong: STYLE[n][2], values: report.methods[n][key] }));

function floodSection(overflow) {
  const { test, archive } = overflow.periods, count = n => n.toLocaleString('en-US');
  const row = (name, p, s) => [name, count(s.cases), count(s.floods), share(s.mean_chance), share(s.happened), share(s.warnings_at['0.3'].caught), s.warnings_at['0.3'].false == null ? 'no warnings' : share(s.warnings_at['0.3'].false), s.skill.toFixed(2)];
  const rows = [row(`Weather known, ${test.first_day.slice(0, 4)} to ${test.last_day.slice(0, 4)}`, test, test.week), row(`Real weather forecasts, ${archive.first_day.slice(0, 4)} to ${archive.last_day.slice(0, 4)}`, archive, archive.week)];
  const bands = test.week.reliability;
  return html('section', {}, html('h2', {}, 'Can you trust the flood chance?'),
    html('p', { class: 'soft', style: 'margin-top:8px;max-width:75ch' }, `A flood is any moment in the next seven days at or above the river’s overflow level, checked against 15-minute gauge readings and yearly flood records. ${overflow.official_levels} rivers use the official level of the National Weather Service; for the other ${overflow.rivers - overflow.official_levels} it is estimated as the peak reached about every second year. Counted only when the river was not flooding yet.`),
    html('div', { class: 'tablewrap' }, html('table', { style: 'max-width:900px' }, html('thead', {}, html('tr', {}, ['Test', 'Weeks', 'With a flood', 'Average chance given', 'Floods that came', 'Caught at 30%', 'False alarms at 30%', 'Skill'].map((t, i) => html('th', { class: i ? 'r' : '' }, t)))),
      html('tbody', {}, rows.map(r => html('tr', {}, r.map((v, i) => html('td', { class: i ? 'r num' : '' }, v))))))),
    html('p', { class: 'soft small', style: 'margin-top:10px;max-width:75ch' }, 'Skill: 1 is perfect; 0 is no better than knowing how often each river floods.'),
    html('div', { class: 'tablewrap' }, html('table', { style: 'max-width:560px' }, html('thead', {}, html('tr', {}, ['When it said about', 'a flood followed', 'Weeks'].map((t, i) => html('th', { class: i ? 'r' : '' }, t)))),
      html('tbody', {}, bands.map(([said, was, n]) => html('tr', {}, html('td', { class: 'num' }, said < 0.01 ? 'under 1%' : share(said)), html('td', { class: 'r num' }, was < 0.01 ? 'under 1%' : share(was)), html('td', { class: 'r num' }, count(n))))))));
}

function recordSection(record) {
  const known = record?.days.map((d, i) => d && [i + 1, d]).filter(Boolean) ?? [], text = t => html('p', { class: 'soft', style: 'margin-top:8px;max-width:75ch' }, t);
  return html('section', {}, html('h2', {}, 'How its recent live forecasts did'),
    text('The first forecast made here each day is written down and never changed. Once the days have passed, it is compared with what the gauges measured.'),
    known.length ? html('div', { class: 'tablewrap' }, html('table', { style: 'max-width:560px' }, html('thead', {}, html('tr', {}, ['Days ahead', 'Forecasts checked', 'Typical error', 'Inside the 90% range'].map((t, i) => html('th', { class: i ? 'r' : '' }, t)))),
      html('tbody', {}, known.map(([day, d]) => html('tr', {}, [day, d.cases.toLocaleString('en-US'), share(d.error), share(d.inside)].map((v, i) => html('td', { class: i ? 'r num' : 'num' }, v)))))))
      : text(`${record?.kept ?? 0} ${record?.kept === 1 ? 'forecast is' : 'forecasts are'} written down so far. The first result appears when a full day has been measured.`),
    known.length ? html('p', { class: 'soft small', style: 'margin-top:10px' }, `Forecasts of ${record.first} to ${record.last}, against first readings that USGS may still correct.`) : null);
}

export async function accuracyPage(main) {
  const record = await load('live/record.json').catch(() => null);
  const [test, archive, unseen, overflow] = await Promise.all(['test', 'archive', 'unseen', 'overflow'].map(n => load(`data/${n}.json`)));
  const all = ['forecaster', 'regression', 'original_lstm', 'original_ann', 'persistence'], real = ['forecaster', 'perfect_weather', 'regression', 'original_lstm', 'persistence'], live = archive.methods.forecaster;
  const count = n => n.toLocaleString('en-US'), axis = (report, names) => { const high = Math.ceil(Math.max(...names.flatMap(n => report.methods[n].relative_error_median)) * 5) / 5; return { low: 0, high, count: Math.round(high * 5) }; };
  const figure = (value, text) => html('div', {}, html('b', {}, value), text);
  const alarmRow = name => DAYS.map((_, i) => test.events[`day${i + 1}`][name]);
  main.replaceChildren(html('div', { class: 'wrap stack' },
    html('section', {}, html('h1', {}, 'How good is it?'), html('p', { class: 'verdict', style: 'margin-top:14px' },
      `Three days ahead the typical error is ${share(live.relative_error_median[2])} of a river’s average flow, on weather forecasts as they were really issued. The first version’s LSTM was off by ${share(archive.methods.original_lstm.relative_error_median[2])}.`)),
    html('div', { class: 'big' }, figure(share(live.relative_error_median[0]), 'typical error one day ahead, as a share of the river’s average flow'), figure(share(live.relative_error_median[6]), 'typical error seven days ahead'),
      figure(share(test.rivers_best[2]), `of the ${test.rivers} rivers: this model scored best of all methods at three days, over ten years`), figure(share(archive.calibration.inside_90[2]), 'of days landed inside the 9-in-10 range, on real weather forecasts')),
    chart('The error, day by day', `Typical error as a share of each river’s average flow, median of ${test.rivers} rivers, ${test.first_day.slice(0, 4)} to ${test.last_day.slice(0, 4)}. Lower is better. ${count(test.forecasts)} forecasts from years no method was trained on. This model and the regression were given the weather that was then measured.`,
      { x: DAYS, xTitle: 'Days ahead', ...axis(test, all), format: v => share(v), series: series(test, all, 'relative_error_median'), label: 'Error by days ahead for five methods', side: 170 }),
    chart('The same, as a skill score', 'Nash-Sutcliffe efficiency, the usual score in hydrology. 1 is perfect; 0 is no better than always guessing the average flow. Big floods weigh heavily here. Scores below 0 are drawn at 0.',
      { x: DAYS, xTitle: 'Days ahead', low: 0, high: 1, count: 5, format: score, series: series(test, all, 'nse_median').map(s => ({ ...s, values: s.values.map(v => Math.max(0, v)) })), label: 'Skill by days ahead for five methods', side: 170 }),
    chart('With real weather forecasts', `Measured weather is not known in advance. This test used the weather forecasts exactly as they were issued, one to seven days ahead, for ${archive.rivers} rivers from ${archive.first_day} to ${archive.last_day}. This is what you can expect from the live app.`,
      { x: DAYS, xTitle: 'Days ahead', ...axis(archive, real), format: v => share(v), series: series(archive, real, 'relative_error_median'), label: 'Error with real weather forecasts', side: 250 },
      'The gap between “This model” and “If weather forecasts were perfect” is error that comes from the weather forecast, not from the river model. The archive stored rain five to seven days ahead at a third of its amount until 15 July 2026; that is corrected here.'),
    html('div', { class: 'two' },
      chart('Rivers it never saw', `The model was trained again without ${unseen.rivers} of the rivers and then asked to forecast them.`,
        { x: DAYS, xTitle: 'Days ahead', low: 0, high: 1, count: 5, format: score, side: 20, label: 'Skill on rivers left out of training',
          series: [{ name: 'Never trained on them', colour: 'var(--blue)', strong: true, values: unseen.methods.forecaster.nse_median }, { name: 'Trained on them', colour: 'var(--aqua)', values: unseen.methods.trained_on_them.nse_median }, { name: 'Tomorrow is like today', colour: 'var(--gray)', values: unseen.methods.persistence.nse_median.map(v => Math.max(0, v)) }] }),
      chart('Are the ranges honest?', 'If the model says 90%, it should be right 90% of the time. The closer to the gray line, the more honest.',
        { x: archive.calibration.levels.map(v => `${Math.round(v * 100)}%`), xTitle: 'What the model says', low: 0, high: 1, count: 5, format: v => share(v), side: 20, diagonal: archive.calibration.levels, label: 'Stated against actual frequency',
          series: [{ name: '1 day ahead', colour: 'var(--blue)', dots: true, values: archive.calibration.share_below[0] }, { name: '7 days ahead', colour: 'var(--orange)', dots: true, values: archive.calibration.share_below[6] }] })),
    recordSection(record),
    floodSection(overflow),
    html('section', {}, html('h2', {}, 'Does it warn of high water?'), html('p', { class: 'soft', style: 'margin-top:8px;max-width:75ch' }, 'High water is the level a river reaches about once every two years. Counted only when the river was still below it on the day of the forecast. The model warns when it sees at least a 30% chance. “False alarms” is the share of warnings that were not followed by high water that day. With measured weather; real weather forecasts make it harder.'),
      html('div', { class: 'tablewrap' }, html('table', { style: 'max-width:820px' }, html('thead', {}, html('tr', {}, ['Days ahead', 'Events', 'This model caught', 'false alarms', 'Regression caught', 'false alarms', 'Original LSTM caught', 'false alarms'].map((t, i) => html('th', { class: i ? 'r' : '' }, t)))),
        html('tbody', {}, DAYS.map((d, i) => html('tr', {}, html('td', {}, d), ...[count(alarmRow('forecaster_30')[i].events), ...['forecaster_30', 'regression', 'original_lstm'].flatMap(m => [share(alarmRow(m)[i].detected), share(alarmRow(m)[i].false_alarms)])].map(v => html('td', { class: 'r num' }, v)))))))),
    html('section', { class: 'prose' }, html('h2', {}, 'What it cannot do'), html('ul', {},
      html('li', {}, 'It predicts the average flow of each day. The flood chance allows for how far this river’s peaks usually rise above that average, but a flash flood can still outdo it.'),
      html('li', {}, 'Beyond about three days it is only as good as the weather forecast, and heavy rain is hard to place that far ahead.'),
      html('li', {}, 'Dry-country creeks that flow only after storms are the hardest to forecast.'),
      html('li', {}, 'It does not know about dam operations, ice jams or burned catchments.'),
      html('li', {}, 'It is a research project, not a warning service. Never use it to decide whether to leave a place.')))));
}
