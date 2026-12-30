import { EventEmitter, once } from 'node:events';
import { PassThrough } from 'node:stream';
import { createConsole } from '../server.mjs';

// In-memory pipes replace the executable on both sides of the binary framing.
// Tests never import the production launcher, probe a GPU or open a model.
class FakeEngine extends EventEmitter {
  stdin = new PassThrough();
  stdout = new PassThrough();
  stderr = new PassThrough();
  units = [];
  exitCode = null;

  constructor(mode, voice) {
    super();
    this.mode = mode;
    this.voice = voice;
    this.stdin.on('data', packet => {
      const seq = packet.readUInt32LE(0);
      if (this.prompt === undefined) {
        this.prompt = packet.subarray(4,4+seq).toString();
        this.reply(1,34);
      } else if (seq) {
        const unit = {seq,cut:packet.readUInt32LE(4),size:packet.readUInt32LE(8),
          audio:packet.subarray(12,64012),jpeg:packet.subarray(64012)};
        this.units.push(unit);
        this.emit('unit',unit);
        this.reply(6,seq,Buffer.from(new Uint32Array([128,unit.size ? 64 : 0,217]).buffer));
      }
    });
    this.stdin.once('end',() => {
      this.exitCode = 0;
      this.emit('exit',0);
      this.emit('close',0);
    });
  }

  reply(kind, seq, payload = Buffer.alloc(0)) {
    const data = Buffer.from(payload);
    const header = Buffer.alloc(12);
    header.writeUInt32LE(kind);
    header.writeUInt32LE(seq,4);
    header.writeUInt32LE(data.length,8);
    this.stdout.write(header.subarray(0,7));
    this.stdout.write(Buffer.concat([header.subarray(7),data]));
  }
}

export async function fixture(t, app, origins) {
  const test = {state:'ready',engines:[]};
  const server = await createConsole({
    app,
    origins,
    availability:async () => ({state:test.state, name:'Test GPU',total:16384,free:13000}),
    voices:() => ['Alto','Tenor'],
    launch(mode, voice) {
      const engine = new FakeEngine(mode,voice);
      test.engines.push(engine);
      return engine;
    },
  });
  server.listen(0,'127.0.0.1');
  await once(server,'listening');
  test.origin = 'http://127.0.0.1:' + server.address().port;
  test.url = test.origin.replace('http:', 'ws:') + '/v1/realtime?mode=audio&model=MiniCPM-o-5.5';
  t.after(() => { server.close(); server.closeAllConnections(); });
  return test;
}
