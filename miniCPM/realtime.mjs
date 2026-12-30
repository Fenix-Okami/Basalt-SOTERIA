import { execFile, spawn } from 'node:child_process';
import { parseArgs, promisify } from 'node:util';
import { existsSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createConsole } from './server.mjs';

const usage = 'basalt serve --minicpm [--model PACK] [--media-dir GGUF_DIR] [--demo OPENBMB_DIR]';
let args;
try {
  args = parseArgs({options:{
    model:{type:'string'}, 'media-dir':{type:'string'}, demo:{type:'string'}, help:{type:'boolean', short:'h'},
  }}).values;
} catch (error) {
  console.error(error.message + '\n' + usage);
  process.exit(2);
}
if (args.help) {
  console.log(usage + '\nLocal SOTERIA voice and video console on http://127.0.0.1:9529/\n' +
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
const bind = '127.0.0.1';
const port = 9529;
const origin = 'http://' + bind + ':' + port;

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

function launch(mode) {
  return spawn(engine, ['--model',model,'--media-dir',media,'--duplex',mode], {
    cwd:root, windowsHide:true, stdio:['pipe','pipe','pipe'],
  });
}
const server = await createConsole({app: args.demo || existsSync(app) ? app : undefined, availability, launch});
server.on('error', error => {
  console.error(error.code === 'EADDRINUSE' ? 'Port 9529 is already in use. Check ' + origin : error.message);
  process.exitCode = 1;
});
server.listen(port, bind, () => console.log('Basalt-SOTERIA | MiniCPM-o 5.5 NVFP4 | ' + origin + '/ (model loads on Start)'));
