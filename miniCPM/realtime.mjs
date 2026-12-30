import { execFile, spawn } from 'node:child_process';
import { parseArgs, promisify } from 'node:util';
import { existsSync, readdirSync } from 'node:fs';
import { isIPv4 } from 'node:net';
import { hostname, networkInterfaces } from 'node:os';
import { resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createConsole } from './server.mjs';

const usage = 'basalt serve --minicpm [--model PACK] [--media-dir GGUF_DIR] [--demo OPENBMB_DIR] [--host ADDRESS] [--origin URL]';
let args;
try {
  args = parseArgs({options:{
    model:{type:'string'}, 'media-dir':{type:'string'}, demo:{type:'string'}, host:{type:'string', default:'127.0.0.1'},
    origin:{type:'string', multiple:true, default:[]}, help:{type:'boolean', short:'h'},
  }}).values;
  if (!isIPv4(args.host)) throw Error('--host takes an IPv4 address of this computer, or 0.0.0.0 for all of them');
  if (!args.origin.every(url => /^https?:/.test(url) && URL.canParse(url)))
    throw Error('--origin takes the address of a proxy in front, such as https://name:8445');
} catch (error) {
  console.error(error.message + '\n' + usage);
  process.exit(2);
}
if (args.help) {
  console.log(usage + '\nLocal SOTERIA voice and video console on http://127.0.0.1:9529/, or on ADDRESS\n' +
    'Omit --minicpm for normal serving. See miniCPM/README.md for setup.');
  process.exit(0);
}
const root = fileURLToPath(new URL('../', import.meta.url));
const sibling = resolve(root, '..');
const app = resolve(args.demo || join(root, 'miniCPM', 'MiniCPM-o-Demo'), 'app/playground');
const models = join(sibling, 'LLMs/MiniCPM-o-5_5');
const model = resolve(args.model || join(models, 'MiniCPM-o-5_5-NVFP4.basalt'));
const media = resolve(args['media-dir'] || join(models, 'GGUF'));
const engine = join(root, 'bin', process.platform === 'win32' ? 'basalt-minicpmo.exe' : 'basalt-minicpmo');
const port = 9529;
const hosts = args.host !== '0.0.0.0' ? [args.host]
  : [...Object.values(networkInterfaces()).flat().filter(a => a.family === 'IPv4').map(a => a.address), 'localhost', hostname().toLowerCase()];
const origins = args.origin.map(url => new URL(url).origin);

const run = promisify(execFile);
let lastCheck = 0, status;
function availability(force = false) {
  if (!force && status && Date.now() - lastCheck < 2500) return status;
  lastCheck = Date.now();
  if (![engine, model, media, join(root,'bin/minicpmo-reference.wav')].every(existsSync))
    return status = {state:'missing'};
  status = run('nvidia-smi', ['--query-gpu=memory.free,utilization.gpu,memory.total,name','--format=csv,noheader,nounits','-i','0'],
    {windowsHide:true, timeout:3500}).then(({stdout}) => {
    const fields = stdout.trim().split(',').map(s => s.trim());
    const [free, use, total] = fields.slice(0,3).map(Number);
    if (![free,use,total].every(Number.isFinite)) return {state:'unknown'};
    return {state:free >= 11800 && use < 25 ? 'ready' : 'busy', free, use, total, name:fields[3]};
  }).catch(() => ({state:'unknown'}));
  return status;
}

// Each folder in `voices` is one voice, made by tools/convert/minicpmo_voice.py.
const voiceDir = join(media, 'voices');
const voices = () => !existsSync(voiceDir) ? [] : readdirSync(voiceDir).filter(name =>
  ['reference.wav','prompt_cache.gguf'].every(file => existsSync(join(voiceDir, name, file))));
function launch(mode, voice) {
  return spawn(engine, ['--model',model,'--media-dir',media,'--duplex',mode, ...voice ? ['--voice',join(voiceDir,voice)] : []], {
    cwd:root, windowsHide:true, stdio:['pipe','pipe','pipe'],
  });
}
const server = await createConsole({app: args.demo || existsSync(app) ? app : undefined, availability, launch, voices, hosts, origins});
server.on('error', error => {
  console.error(error.code === 'EADDRINUSE' ? 'Port 9529 is already in use. Check http://' + hosts[0] + ':' + port : error.message);
  process.exitCode = 1;
});
server.listen(port, args.host, () => console.log('Basalt-SOTERIA | MiniCPM-o 5.5 NVFP4 | ' +
  [...hosts.map(host => 'http://' + host + ':' + port), ...origins].join('/ ') + '/ (model loads on Start)'));
