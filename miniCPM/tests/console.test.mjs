import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { fixture } from './fixture.mjs';

const playground = fileURLToPath(new URL('../MiniCPM-o-Demo/app/playground/',import.meta.url));
const simulated = ['--disable-gpu','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','--mute-audio'];

async function pageFor(t,fake,path = '/') {
  const browser = await chromium.launch({channel:'chrome',headless:true,args:simulated});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport:{width:1360,height:850}});
  page.setDefaultTimeout(7000);
  const errors = [];
  page.on('pageerror',error => errors.push(error.message));
  t.after(() => assert.deepEqual(errors,[]));
  await page.addInitScript(() => {
    // Capture the fake camera for screen-share tests as well. Never open the real display picker.
    const devices = navigator.mediaDevices;
    const capture = devices.getUserMedia.bind(devices);
    window.tracks = [];
    devices.getUserMedia = async options => {
      const stream = await capture(options);
      window.tracks.push(...stream.getTracks());
      return stream;
    };
    devices.getDisplayMedia = () => devices.getUserMedia({video:true});
  });
  await page.goto(fake.origin + path);
  return page;
}

test('local device checks, small-screen layout and permission errors without inference', async t => {
  const fake = await fixture(t);
  fake.state = 'busy';
  const page = await pageFor(t,fake);
  await page.getByRole('heading',{name:'GPU in use'}).waitFor();
  assert(await page.isDisabled('#start'));
  assert.equal(await page.evaluate(() => window.tracks.length),0);
  await page.setViewportSize({width:390,height:844});
  assert(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  await page.click('#devices');
  await page.click('#check');
  await page.getByText('Speak to check your input level.').waitFor();
  await page.click('#checkVideo');
  await page.waitForFunction(() => document.getElementById('testVideo').videoWidth > 0);
  await page.keyboard.press('Escape');
  await page.waitForFunction(() => window.tracks.every(track => track.readyState === 'ended'));
  await page.click('[data-mode=screen]');
  await page.waitForFunction(() => document.getElementById('preview').videoWidth > 0);
  await page.click('[data-mode=audio]');
  await page.evaluate(() => {
    navigator.mediaDevices.getUserMedia = async () => { throw new DOMException('Denied','NotAllowedError'); };
  });
  await page.click('[data-mode=camera]');
  await page.getByText(/Access was denied/).waitFor();
  assert.equal(fake.engines.length,0);
});

test('simulated duplex camera, microphone, playback, interrupts, captions and text download', async t => {
  const fake = await fixture(t);
  const page = await pageFor(t,fake);
  await page.click('#settings');
  await page.fill('#prompt','Short answers.');
  await page.selectOption('#speaker','Tenor');
  await page.click('#done');
  await page.click('[data-mode=camera]');
  await page.waitForFunction(() => document.getElementById('preview').videoWidth > 0);
  await page.click('#start');
  await page.getByRole('button',{name:'End session'}).waitFor();
  assert.equal(fake.engines.length,1);
  const child = fake.engines[0];
  assert.equal(child.mode,'omni');
  assert.equal(child.prompt,'Short answers.');
  assert.equal(child.voice,'Tenor');
  const [unit] = await once(child,'unit',{signal:AbortSignal.timeout(5000)});
  assert.equal(unit.audio.length,64000);
  assert(unit.audio.some(byte => byte !== 0));
  assert.equal(unit.size,unit.jpeg.length);
  assert.equal(unit.jpeg.readUInt16BE(0),0xffd8);
  await page.click('#micToggle');
  child.reply(3,unit.seq,'A live ');
  child.reply(3,unit.seq,'reply.');
  child.reply(4,unit.seq,Buffer.alloc(24000*4*4));
  await page.getByText('A live reply.').waitFor();
  await page.getByRole('heading',{name:'Speaking'}).waitFor();
  const [muted] = await once(child,'unit',{signal:AbortSignal.timeout(5000)});
  assert(muted.audio.every(byte => !byte));
  child.reply(7,muted.seq);
  await page.getByRole('heading',{name:'Microphone muted'}).waitFor();
  await page.click('#micToggle');
  await page.click('#speakerToggle');
  await page.click('#expandStage');
  assert(await page.isHidden('aside'));
  await page.keyboard.press('Escape');
  const closed = once(child,'close',{signal:AbortSignal.timeout(4000)});
  await page.click('#start');
  await closed;
  assert(await page.evaluate(() => window.tracks.every(track => track.readyState === 'ended')));
  const saving = page.waitForEvent('download');
  await page.click('#save');
  const saved = await saving;
  assert.match(await readFile(await saved.path(),'utf8'),/MiniCPM-o\s+A live reply\./);
  await page.click('#clear');
  assert(await page.isVisible('#empty'));
  assert(await page.isDisabled('#save'));
  await page.click('#start');
  await page.getByRole('button',{name:'End session'}).waitFor();
  assert.equal(fake.engines[1].mode,'audio');
  const [voice] = await once(fake.engines[1],'unit',{signal:AbortSignal.timeout(5000)});
  assert.equal(voice.size,0);
  await page.click('#start');
});

test('the microphone context is never silent, and never heard', async t => {
  const page = await pageFor(t,await fixture(t));
  const levels = await page.evaluate(async () => {
    const context = new OfflineAudioContext(1,1280,16000);
    await context.audioWorklet.addModule('/mic.js');
    new AudioWorkletNode(context,'minicpm-mic',{outputChannelCount:[1]}).connect(context.destination);
    return [...(await context.startRendering()).getChannelData(0)];
  });
  assert(levels.every(level => level > 0 && level < 1e-5));
});

test('optional OpenBMB app connects to the local bridge', {
  skip: !existsSync(playground + 'dist/index.html'),
}, async t => {
  const fake = await fixture(t,playground);
  const page = await pageFor(t,fake,'/official/');
  await page.getByRole('button',{name:'Start conversation'}).click();
  try {
    await page.waitForFunction(() => window.tracks.length > 0);
    await t.waitFor(() => assert.ok(fake.engines[0]?.units.length > 0), {timeout:8000});
  } catch (error) {
    t.diagnostic((await page.locator('body').innerText()).slice(0,800));
    throw error;
  }
  assert.equal(fake.engines.length,1);
  assert.equal(fake.engines[0].units[0].audio.length,64000);
});
