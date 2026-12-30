// Take the README screenshots from the running app, so they always show the real thing.
//
//   python -m streamflow --no-open            (in one terminal)
//   node tools/screenshots.mjs                (in another; needs Node 22+ and Edge or Chrome)
//
// BROWSER=path and APP=url override the defaults.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const app = process.env.APP ?? 'http://localhost:8850/';
const out = resolve(process.argv[2] ?? 'docs/img');
const browser = [process.env.BROWSER, 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Google/Chrome/Application/chrome.exe', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome', '/usr/bin/chromium'].find(p => p && existsSync(p));
if (!browser) throw new Error('No Edge or Chrome found; set BROWSER to its path');
mkdirSync(out, { recursive: true });

const child = spawn(browser, ['--headless=new', '--remote-debugging-port=0', '--hide-scrollbars', '--no-first-run',
  `--user-data-dir=${mkdtempSync(join(tmpdir(), 'streamflow-shots-'))}`, 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const address = await new Promise((done, fail) => {
  let text = '';
  child.stderr.on('data', d => { text += d; const m = text.match(/ws:\/\/\S+/); if (m) done(new URL(m[0])); });
  child.on('exit', () => fail(new Error('the browser did not start')));
});
const target = await (await fetch(`http://${address.host}/json/new?about:blank`, { method: 'PUT' })).json();
const socket = new WebSocket(target.webSocketDebuggerUrl);
await new Promise(done => socket.addEventListener('open', done));
let last = 0;
const waiting = new Map();
socket.addEventListener('message', e => { const m = JSON.parse(e.data); waiting.get(m.id)?.(m); waiting.delete(m.id); });
const send = (method, params = {}) => new Promise((done, fail) => {
  waiting.set(++last, m => m.error ? fail(new Error(m.error.message)) : done(m.result));
  socket.send(JSON.stringify({ id: last, method, params }));
});
const run = async code => {
  const r = await send('Runtime.evaluate', { expression: `(async () => { ${code} })()`, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
  return r.result.value;
};
const pause = ms => new Promise(done => setTimeout(done, ms));

// name, route, theme, [width, height], what to do first (optionally returns the element to centre on)
const press = text => `[...document.querySelectorAll('button')].find(b => b.textContent.trim() === '${text}').click(); await new Promise(r => setTimeout(r, 900));`;
const at = title => `const box = [...document.querySelectorAll('h2')].find(h => h.textContent.startsWith('${title}')).closest('.two, .panel, section'); scrollTo(0, box.getBoundingClientRect().top + scrollY - 84);`;
const today = await (await fetch(new URL('live/today.json', app))).json();
const busiest = Object.entries(today.rivers).filter(([, r]) => r.flood_chance != null && r.age === 0).sort((a, b) => b[1].high_chance - a[1].high_chance)[0][0];
const river = process.env.RIVER ?? busiest;
const shots = [
  ['map', '#/', 'light', [1280, 1060], ''],
  ['flood_risk', '#/', 'light', [1280, 900], at('Flood risk')],
  ['river', `#/river/${river}`, 'light', [1280, 1000], ''],
  ['forecast_chart', `#/river/${river}`, 'light', [1280, 640], at('River flow and forecast')],
  ['what_if', `#/river/${river}`, 'dark', [1280, 1000], press('Big storm') + at('What if')],
  ['replay', `#/river/${process.env.REPLAY ?? river}`, 'light', [1280, 1000], at('Replay')],
  ['world', '#/world', 'light', [1280, 1000], "await new Promise(r => setTimeout(r, 2500));" + press('Brahmaputra at Guwahati') + "await new Promise(r => setTimeout(r, 6000));"],
  ['accuracy_page', '#/accuracy', 'dark', [1280, 1000], ''],
];
const only = (process.env.ONLY ?? '').split(',').filter(Boolean);
for (const [name, route, theme, [width, height], act] of shots) {
  if (only.length && !only.includes(name)) continue;
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: width < 500 ? 2 : 1.5, mobile: width < 500 });
  await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: theme }] });
  await send('Page.navigate', { url: `${app}?shot=${name}${route}` });
  await pause(2500);
  if (act) await run(act);
  await pause(500);
  const { data } = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(out, `${name}.png`), Buffer.from(data, 'base64'));
  console.log(name, await run('return document.title'));
}
await send('Browser.close').catch(() => {});
child.kill();
process.exit(0);
