// Both local pages speak the same realtime protocol. Each connection owns one
// native session. The server admits at most one connection to the GPU at a time.
import { createServer } from 'node:http';
import { stat } from 'node:fs/promises';
import { createReadStream, existsSync } from 'node:fs';
import { resolve, extname, sep, join } from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { attachBridge } from './bridge.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const bind = '127.0.0.1';
const { WebSocketServer } = await import('ws').catch(() => {
  console.error('Run npm --prefix miniCPM ci --omit=dev from the Basalt-SOTERIA checkout.');
  process.exit(1);
});
const web = join(root, 'miniCPM/web');
const files = new Map(['app.js','orb.js','mic.js','style.css'].map(name => ['/' + name, join(web, name)]));
files.set('/', join(web, 'index.html'));
for (const name of ['mark.svg','fonts/geist-latin-wght.woff2','fonts/geist-mono-latin-wght.woff2'])
  files.set('/' + name, join(root, 'serve/web', name));
const mime = { '.html':'text/html', '.css':'text/css', '.js':'text/javascript', '.png':'image/png',
  '.svg':'image/svg+xml', '.woff2':'font/woff2', '.wav':'audio/wav', '.mp3':'audio/mpeg',
  '.webp':'image/webp', '.wasm':'application/wasm', '.webmanifest':'application/manifest+json' };

export async function createConsole({app, availability, launch}) {
  const dist = app && join(app, 'dist');
  let cases, presets;
  if (app && existsSync(join(dist, 'index.html'))) {
    try {
      const { applicationHandler } = await import(pathToFileURL(join(app, 'server/application.ts')));
      const { settingsPresetsHandler } = await import(pathToFileURL(join(app, 'server/settings-presets.ts')));
      cases = applicationHandler({});
      presets = settingsPresetsHandler({});
    } catch (error) { console.warn('Optional OpenBMB demo unavailable:', error.message); }
  } else if (app) console.warn('Build the optional OpenBMB app in', app);
  const official = Boolean(cases && presets);

  const localOrigin = () => 'http://' + bind + ':' + server.address().port;
  const validHost = req => req.headers.host === bind + ':' + server.address().port;
  const server = createServer(async (req, res) => {
    const origin = localOrigin();
    if (!validHost(req) || (req.headers.origin && req.headers.origin !== origin)) return res.writeHead(403).end();
    res.setHeader('Content-Security-Policy', "default-src 'self'; connect-src 'self' ws://" + req.headers.host + "; script-src 'self' 'wasm-unsafe-eval'; img-src 'self' data: blob:; media-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'");
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    try {
      const path = decodeURIComponent(new URL(req.url, origin).pathname);
      if (req.method !== 'GET' && req.method !== 'HEAD') return res.writeHead(405).end();
      if (path === '/health') {
        const gpu = await availability();
        const state = bridge.state() || gpu.state;
        return res.writeHead(200, {'Content-Type':'application/json'}).end(JSON.stringify({...gpu, state, official}));
      }
      let target = files.get(path);
      if (official && !target) {
        if (path === '/api/experience-bootstrap') return res.writeHead(200, {'Content-Type':'application/json'}).end('{}');
        if (await cases(req, res) || await presets(req, res)) return;
        if (path === '/official') return res.writeHead(302, {Location:'/official/'}).end();
        if (path.startsWith('/official/')) {
          target = resolve(dist, path.slice('/official/'.length) || 'index.html');
          if (!target.startsWith(dist + sep)) return res.writeHead(404).end();
        }
      }
      if (!target || !(await stat(target)).isFile()) return res.writeHead(404).end();
      res.writeHead(200, {'Content-Type': mime[extname(target)] || 'application/octet-stream'});
      createReadStream(target).on('error', () => res.destroy()).pipe(res);
    } catch { res.writeHead(404).end(); }
  });

  const wss = new WebSocketServer({noServer:true, maxPayload: 3 * 1024 * 1024, perMessageDeflate:false});
  const bridge = attachBridge({availability, launch});
  server.on('upgrade', (req, socket, head) => {
    const origin = localOrigin();
    if (!URL.canParse(req.url, origin)) return socket.destroy();
    const u = new URL(req.url, origin);
    const mode = u.searchParams.get('mode');
    if (!validHost(req) || req.headers.origin !== origin || u.pathname !== '/v1/realtime' ||
        !['audio','omni'].includes(mode) || u.searchParams.get('model') !== 'MiniCPM-o-5.5') return socket.destroy();
    wss.handleUpgrade(req, socket, head, ws => bridge.connect(ws, mode));
  });

  return server;
}
