import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { get } from 'node:http';
import { WebSocket } from 'ws';
import { fixture } from './fixture.mjs';

async function open(t, fake, voice) {
  const ws = new WebSocket(fake.url,{origin:fake.origin});
  t.after(() => ws.terminate());
  const messages = [];
  ws.on('message', s => messages.push(JSON.parse(s)));
  const next = async type => {
    while (!messages.some(item => item.type === type))
      await once(ws, 'message', {signal:AbortSignal.timeout(3000)});
    return messages.splice(messages.findIndex(item => item.type === type),1)[0];
  };
  await once(ws,'open');
  const send = data => ws.send(JSON.stringify(data));
  send({type:'session.init',payload:{system_prompt:'Short replies.',voice}});
  return {ws, next, send};
}

test('loopback and origin checks, static file isolation and no automatic launch',async t => {
  const fake = await fixture(t);
  assert.equal((await fetch(fake.origin)).status,200);
  assert.equal((await fetch(fake.origin + '/health',{headers:{Origin:'https://invalid.example'}})).status,403);
  for (const path of ['/official/','/bridge.mjs','/package.json','/../server.mjs'])
    assert.equal((await fetch(fake.origin+path)).status,404);
  const ws = new WebSocket(fake.url,{origin:'https://invalid.example'});
  await once(ws,'error');
  assert.equal(fake.engines.length,0);
});

test('a proxy in front serves the page over HTTPS, any other host is refused',async t => {
  const origin = 'https://console.example:8445', host = 'console.example:8445';
  const fake = await fixture(t,undefined,[origin]);
  const page = async headers => {
    const [res] = await once(get(fake.origin,{headers}),'response');
    res.resume();
    return res;
  };
  assert.equal((await page({host:'invalid.example'})).statusCode,403);
  const res = await page({host});
  assert.equal(res.statusCode,200);
  assert.match(res.headers['content-security-policy'],/connect-src 'self' wss:\/\/console\.example:8445;/);
  const ws = new WebSocket(fake.url,{origin,headers:{host}});
  await once(ws,'open');
  ws.terminate();
  await once(new WebSocket(fake.url,{origin}),'error');
});

test('a session starts only with a voice of the list',async t => {
  const fake = await fixture(t);
  const refused = await open(t,fake,'../Alto');
  assert.match((await refused.next('error')).message,/not in the voices folder/);
  assert.equal(fake.engines.length,0);
  await (await open(t,fake,'Alto')).next('session.created');
  assert.equal(fake.engines[0].voice,'Alto');
});

test('busy GPU and second session refuse to launch, disconnect releases the session',async t => {
  const fake = await fixture(t);
  fake.state = 'busy';
  const blocked = await open(t,fake);
  assert.match((await blocked.next('error')).message,/GPU in use/);
  assert.equal(fake.engines.length,0);
  fake.state = 'ready';
  const first = await open(t,fake);
  await first.next('session.created');
  const next = await open(t,fake);
  assert.match((await next.next('error')).message,/already active/);
  assert.equal(fake.engines.length,1);
  const ended = once(fake.engines[0],'close');
  first.ws.close();
  await ended;
  assert.equal((await (await fetch(fake.origin+'/health')).json()).state,'ready');
});

test('a call only listens until someone speaks, even quietly',async t => {
  const fake = await fixture(t);
  const {send, next} = await open(t,fake);
  await next('session.created');
  const append = async (level, samples) => {
    const audio = Buffer.alloc(64000);
    for (let i=0; i<samples; ++i) audio.writeFloatLE(level,i*4);
    send({type:'input.append',input:{audio:audio.toString('base64')}});
    await next('response.metrics');
  };
  await append(0,0);
  await append(.004,16000);  // room noise
  await append(.5,1600);     // a click
  await append(.01,3200);    // quiet speech
  await append(0,0);
  assert.deepEqual(fake.engines[0].units.map(unit => unit.cut),[2,2,2,0,0]);
});

test('binary PCM round trip, speech interruption and malformed audio',async t => {
  const fake = await fixture(t);
  const {send, next} = await open(t,fake);
  await next('session.created');
  const child = fake.engines[0];
  assert.equal(child.prompt,'Short replies.');
  const audio = Buffer.alloc(64000);
  audio.set([10,13,10,0],112);
  const append = () => send({type:'input.append',input:{audio:audio.toString('base64')}});
  append();
  assert.equal((await next('response.unit.started')).speech,false);
  assert.deepEqual(child.units[0].audio,audio);
  child.reply(4,1,audio);
  const reply = await next('response.output.delta');
  assert.equal(reply.sample_rate,24000);
  assert.deepEqual(Buffer.from(reply.audio,'base64'),audio);
  for (let i=0; i<64000; i+=4) audio.writeFloatLE(.06,i);
  append();
  assert.equal((await next('response.unit.started')).interrupt,true);
  assert.equal(child.units[1].cut,1);
  child.reply(3,1,'discard this');
  child.reply(3,2,'new turn');
  assert.equal((await next('response.output.delta')).text,'new turn');
  audio.writeFloatLE(NaN);
  append();
  assert.match((await next('error')).message,/Invalid PCM/);
});
